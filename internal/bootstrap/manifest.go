package bootstrap

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"os"
	"time"
)

const ManifestVersion = 1
const manifestFetchTimeout = 30 * time.Second
const manifestMaxBytes = 1 << 20

// Manifest is the subset of the shared rune/runed manifest that runed
// reads. The full manifest may carry extra fields owned by rune install
// (runed, rune_mcp, runed_version, ...); we intentionally do NOT use
// DisallowUnknownFields so this stays forward-compatible.
//
// Example JSON:
//
//	{
//	  "version": 1,
//	  "platforms": {
//	    "darwin-arm64": {
//	      "llama_server": {
//	        "url":     "https://.../llama-bin-macos-arm64.tar.gz",
//	        "sha256":  "...",
//	        "size":    12345678,
//	        "extract": "tar.gz",
//	        "exec":    "build/bin/llama-server"
//	      }
//	    }
//	  },
//	  "models": {
//	    "qwen3-embedding-0.6b.q6_K": {
//	      "url":    "https://huggingface.co/.../qwen3-embedding-0.6b-q6_k.gguf",
//	      "sha256": "...",
//	      "size":   472000000
//	    }
//	  },
//	  "default_model": "qwen3-embedding-0.6b.q6_K"
//	}
type Manifest struct {
	Version      int                          `json:"version"`
	Platforms    map[string]PlatformArtifacts `json:"platforms"`
	Models       map[string]ArtifactSpec      `json:"models"`
	DefaultModel string                       `json:"default_model"`
}

type PlatformArtifacts struct {
	LlamaServer *LlamaServerSpec `json:"llama_server"`
}

// LlamaServerSpec describes how to fetch and unpack the llama-server
// release for a given platform. Extract="" means the URL points at a raw
// executable; Extract="tar.gz" means a gzipped tarball that Exec resolves
// inside.
type LlamaServerSpec struct {
	URL     string `json:"url"`
	SHA256  string `json:"sha256"`
	Size    int64  `json:"size,omitempty"`
	Extract string `json:"extract,omitempty"`
	Exec    string `json:"exec,omitempty"`
}

type ArtifactSpec struct {
	URL    string `json:"url"`
	SHA256 string `json:"sha256"`
	Size   int64  `json:"size,omitempty"`
}

var (
	ErrUnsupportedManifestVersion = errors.New("manifest: unsupported version")
	ErrNoArtifactForPlatform      = errors.New("manifest: no llama_server for this platform")
	ErrManifestURLMissing         = errors.New("manifest URL not set; set RUNED_MANIFEST or build with -ldflags '-X .../bootstrap.DefaultManifestURL=...'")
)

// DefaultManifestURL is the manifest URL used when RUNED_MANIFEST is unset.
// Empty in source so dev builds force the env var to be explicit; release
// builds inject the production URL via ldflags so end users don't need to
// know about RUNED_MANIFEST at all.
//
//	go build -ldflags "-X github.com/CryptoLabInc/runed/internal/bootstrap.DefaultManifestURL=https://your.host/manifest.json"
//
// or via the Makefile:
//
//	make build DEFAULT_MANIFEST_URL=https://your.host/manifest.json
var DefaultManifestURL = ""

// ResolveManifestURL returns the URL runed should fetch the manifest from.
// RUNED_MANIFEST env wins over the build-time DefaultManifestURL so
// operators can point at a staging manifest without rebuilding.
func ResolveManifestURL() string {
	if v := os.Getenv(EnvManifest); v != "" {
		return v
	}
	return DefaultManifestURL
}

// FetchManifest downloads the manifest and its detached signature
// (<url>.sig), verifies the signature against the built-in release keys,
// and only then parses it. The URL must be https (or http on loopback),
// whether it comes from RUNED_MANIFEST or the build-time default.
func FetchManifest(ctx context.Context) (*Manifest, error) {
	url := ResolveManifestURL()
	if url == "" {
		return nil, ErrManifestURLMissing
	}
	if err := checkManifestURL(url); err != nil {
		return nil, err
	}
	sigURL, err := signatureURL(url)
	if err != nil {
		return nil, fmt.Errorf("manifest: signature URL: %w", err)
	}

	// Only the network fetch is retried (reusing the download retry budget):
	// a transient GitHub CDN 504 at boot must not hard-fail the daemon, but a
	// deterministic parse/version/signature error is not worth re-fetching
	// for. ctx cancellation aborts immediately without burning the remaining
	// attempts.
	var lastErr error
	backoff := downloadRetryBackoff
	for attempt := 1; attempt <= maxDownloadAttempts; attempt++ {
		if attempt > 1 {
			slog.Warn("retrying manifest fetch",
				"attempt", attempt,
				"max", maxDownloadAttempts,
				"after", lastErr,
				"backoff", backoff.String())
			select {
			case <-time.After(backoff):
			case <-ctx.Done():
				return nil, fmt.Errorf("manifest fetch retry aborted: %w", ctx.Err())
			}
			backoff *= retryBackoffMultiplier
		}
		var body, sig []byte
		var signed bool
		body, lastErr = fetchManifestBody(ctx, url)
		if lastErr == nil {
			sig, signed, lastErr = fetchManifestSignature(ctx, sigURL)
		}
		if lastErr == nil {
			return acceptManifest(url, body, sig, signed)
		}
		if ctx.Err() != nil || errors.Is(lastErr, ErrInsecureManifestURL) {
			return nil, lastErr
		}
	}
	return nil, fmt.Errorf("manifest fetch failed after %d attempts: %w", maxDownloadAttempts, lastErr)
}

// acceptManifest enforces the signature policy before parsing: a present
// signature must verify; a missing one is accepted only with
// RUNED_ALLOW_UNSIGNED=1, and then with a warning.
func acceptManifest(url string, body, sig []byte, signed bool) (*Manifest, error) {
	if !signed {
		if os.Getenv(EnvAllowUnsigned) != "1" {
			return nil, fmt.Errorf("%w: %s.sig not found (set %s=1 only for local development)",
				ErrManifestUnsigned, url, EnvAllowUnsigned)
		}
		slog.Warn("manifest has no signature; accepting it because "+EnvAllowUnsigned+"=1",
			"url", url)
	} else if err := verifyReleaseSignature(body, sig); err != nil {
		return nil, fmt.Errorf("manifest %s: %w", url, err)
	}
	return parseManifest(body)
}

// fetchManifestBody performs a single manifest GET and returns the raw
// body. It is part of the retryable unit wrapped by FetchManifest.
func fetchManifestBody(ctx context.Context, url string) ([]byte, error) {
	body, status, err := manifestGET(ctx, url, manifestMaxBytes)
	if err != nil {
		return nil, err
	}
	if status != http.StatusOK {
		return nil, fmt.Errorf("manifest: GET %s: HTTP %d", url, status)
	}
	return body, nil
}

// fetchManifestSignature GETs the detached signature. signed=false means
// the server answered 404 (no signature published); any other non-200
// status is an error so a flaky or hostile server cannot make a signed
// release look unsigned.
func fetchManifestSignature(ctx context.Context, url string) (sig []byte, signed bool, err error) {
	body, status, err := manifestGET(ctx, url, signatureMaxBytes)
	if err != nil {
		return nil, false, err
	}
	switch status {
	case http.StatusOK:
		return body, true, nil
	case http.StatusNotFound:
		return nil, false, nil
	default:
		return nil, false, fmt.Errorf("manifest: GET %s: HTTP %d", url, status)
	}
}

func manifestGET(ctx context.Context, url string, maxBytes int64) ([]byte, int, error) {
	fctx, cancel := context.WithTimeout(ctx, manifestFetchTimeout)
	defer cancel()
	req, err := http.NewRequestWithContext(fctx, http.MethodGet, url, nil)
	if err != nil {
		return nil, 0, fmt.Errorf("manifest: build request: %w", err)
	}
	resp, err := manifestClient.Do(req)
	if err != nil {
		return nil, 0, fmt.Errorf("manifest: GET %s: %w", url, err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, resp.StatusCode, nil
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, maxBytes+1))
	if err != nil {
		return nil, 0, fmt.Errorf("manifest: read %s: %w", url, err)
	}
	if int64(len(body)) > maxBytes {
		return nil, 0, fmt.Errorf("manifest: %s exceeds %d bytes", url, maxBytes)
	}
	return body, resp.StatusCode, nil
}

func parseManifest(body []byte) (*Manifest, error) {
	var m Manifest
	// Unmarshal (not Decoder.Decode) so trailing bytes after the JSON
	// document are rejected — useful corruption / MITM signal for a
	// channel where the body should be exactly one manifest.
	if err := json.Unmarshal(body, &m); err != nil {
		return nil, fmt.Errorf("manifest: parse JSON: %w", err)
	}
	if m.Version != ManifestVersion {
		return nil, fmt.Errorf("%w: got %d, want %d",
			ErrUnsupportedManifestVersion, m.Version, ManifestVersion)
	}
	return &m, nil
}

func (m *Manifest) LlamaServerForCurrentPlatform() (*LlamaServerSpec, error) {
	tuple := PlatformTuple()
	p, ok := m.Platforms[tuple]
	if !ok || p.LlamaServer == nil {
		return nil, fmt.Errorf("%w: %s", ErrNoArtifactForPlatform, tuple)
	}
	if p.LlamaServer.URL == "" || p.LlamaServer.SHA256 == "" {
		return nil, fmt.Errorf("manifest: llama_server for %s missing url or sha256", tuple)
	}
	if p.LlamaServer.Exec == "" && p.LlamaServer.Extract != "" {
		return nil, fmt.Errorf("manifest: llama_server for %s: extract=%q requires exec",
			tuple, p.LlamaServer.Extract)
	}
	return p.LlamaServer, nil
}

func (m *Manifest) ModelSpec(variant string) (ArtifactSpec, error) {
	if variant == "" {
		return ArtifactSpec{}, errors.New("manifest: model variant not specified")
	}
	spec, ok := m.Models[variant]
	if !ok {
		return ArtifactSpec{}, fmt.Errorf("manifest: model variant %q not in manifest", variant)
	}
	if spec.URL == "" || spec.SHA256 == "" {
		return ArtifactSpec{}, fmt.Errorf("manifest: model %q missing url or sha256", variant)
	}
	return spec, nil
}

package bootstrap

import (
	"crypto/ecdsa"
	"crypto/elliptic"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

// fastRetry compresses the retry backoff so tests that exercise the retry
// path don't sleep for real seconds. It restores the original on cleanup.
func fastRetry(t *testing.T) {
	t.Helper()
	orig := downloadRetryBackoff
	downloadRetryBackoff = time.Millisecond
	t.Cleanup(func() { downloadRetryBackoff = orig })
}

const sampleManifest = `{
  "version": 1,
  "runed_version": "v9.9.9",
  "rune_mcp_version": "v9.9.9",
  "platforms": {
    "darwin-arm64": {
      "runed":    {"url": "ignored", "sha256": "ignored"},
      "rune_mcp": {"url": "ignored", "sha256": "ignored"},
      "llama_server": {
        "url": "https://example.com/llama.tar.gz",
        "sha256": "deadbeef",
        "size": 12345,
        "extract": "tar.gz",
        "exec": "build/bin/llama-server"
      }
    },
    "linux-amd64": {
      "llama_server": {
        "url": "https://example.com/llama-linux.tar.gz",
        "sha256": "cafebabe",
        "extract": "tar.gz",
        "exec": "build/bin/llama-server"
      }
    }
  },
  "models": {
    "qwen3-embedding-0.6b.q6_K": {
      "url": "https://example.com/q6k.gguf",
      "sha256": "abc123",
      "size": 472000000
    }
  },
  "default_model": "qwen3-embedding-0.6b.q6_K"
}`

func TestParseManifest_TolerantOfRuneFields(t *testing.T) {
	m, err := parseManifest([]byte(sampleManifest))
	if err != nil {
		t.Fatalf("parseManifest: %v", err)
	}
	if m.Version != 1 {
		t.Errorf("Version: got %d", m.Version)
	}
	if m.DefaultModel != "qwen3-embedding-0.6b.q6_K" {
		t.Errorf("DefaultModel: got %q", m.DefaultModel)
	}
	if got := len(m.Platforms); got != 2 {
		t.Errorf("Platforms count: got %d", got)
	}
	if got := len(m.Models); got != 1 {
		t.Errorf("Models count: got %d", got)
	}
}

func TestParseManifest_VersionMismatch(t *testing.T) {
	_, err := parseManifest([]byte(`{"version": 99}`))
	if !errors.Is(err, ErrUnsupportedManifestVersion) {
		t.Errorf("got %v, want ErrUnsupportedManifestVersion", err)
	}
}

func TestParseManifest_RejectsTrailingData(t *testing.T) {
	body := []byte(sampleManifest + `<garbage>`)
	if _, err := parseManifest(body); err == nil {
		t.Error("expected parse error for trailing data, got nil")
	}
}

func TestModelSpec(t *testing.T) {
	m, _ := parseManifest([]byte(sampleManifest))
	spec, err := m.ModelSpec("qwen3-embedding-0.6b.q6_K")
	if err != nil {
		t.Fatalf("ModelSpec: %v", err)
	}
	if spec.URL != "https://example.com/q6k.gguf" || spec.SHA256 != "abc123" {
		t.Errorf("ModelSpec content unexpected: %+v", spec)
	}

	if _, err := m.ModelSpec("nope"); err == nil {
		t.Error("expected error for unknown variant")
	}
	if _, err := m.ModelSpec(""); err == nil {
		t.Error("expected error for empty variant")
	}
}

func TestResolveManifestURL_EnvWins(t *testing.T) {
	t.Setenv(EnvManifest, "https://runed.example/manifest.json")
	prev := DefaultManifestURL
	DefaultManifestURL = "https://built-in.example/manifest.json"
	t.Cleanup(func() { DefaultManifestURL = prev })

	if got := ResolveManifestURL(); got != "https://runed.example/manifest.json" {
		t.Errorf("got %q, want env value", got)
	}
}

func TestResolveManifestURL_FallsBackToDefault(t *testing.T) {
	t.Setenv(EnvManifest, "")
	prev := DefaultManifestURL
	DefaultManifestURL = "https://built-in.example/manifest.json"
	t.Cleanup(func() { DefaultManifestURL = prev })

	if got := ResolveManifestURL(); got != "https://built-in.example/manifest.json" {
		t.Errorf("got %q, want default", got)
	}
}

func TestResolveManifestURL_BothUnset(t *testing.T) {
	t.Setenv(EnvManifest, "")
	prev := DefaultManifestURL
	DefaultManifestURL = ""
	t.Cleanup(func() { DefaultManifestURL = prev })

	if got := ResolveManifestURL(); got != "" {
		t.Errorf("got %q, want empty", got)
	}
}

// manifestServer serves body at /manifest.json and sig at
// /manifest.json.sig. A nil sig answers 404 for the signature.
func manifestServer(t *testing.T, body, sig []byte) *httptest.Server {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/manifest.json":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write(body)
		case "/manifest.json.sig":
			if sig == nil {
				http.NotFound(w, r)
				return
			}
			_, _ = w.Write(sig)
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(srv.Close)
	return srv
}

// signedSetup installs a throwaway release key and returns it.
func signedSetup(t *testing.T) *ecdsa.PrivateKey {
	t.Helper()
	k := genKey(t, elliptic.P384())
	useReleaseKeys(t, pubPEM(t, &k.PublicKey))
	t.Setenv(EnvAllowUnsigned, "")
	return k
}

func TestFetchManifest_Signed(t *testing.T) {
	k := signedSetup(t)
	body := []byte(sampleManifest)
	srv := manifestServer(t, body, signBody(t, k, body))
	t.Setenv(EnvManifest, srv.URL+"/manifest.json")

	m, err := FetchManifest(t.Context())
	if err != nil {
		t.Fatalf("FetchManifest: %v", err)
	}
	if m.DefaultModel != "qwen3-embedding-0.6b.q6_K" {
		t.Errorf("DefaultModel: got %q", m.DefaultModel)
	}
}

func TestFetchManifest_SignatureMissing(t *testing.T) {
	signedSetup(t)
	srv := manifestServer(t, []byte(sampleManifest), nil)
	url := srv.URL + "/manifest.json"
	t.Setenv(EnvManifest, url)

	_, err := FetchManifest(t.Context())
	if !errors.Is(err, ErrManifestUnsigned) {
		t.Fatalf("got %v, want ErrManifestUnsigned", err)
	}
	if !strings.Contains(err.Error(), url) {
		t.Errorf("error %q does not name the URL", err)
	}
}

func TestFetchManifest_SignatureMissingAllowed(t *testing.T) {
	signedSetup(t)
	t.Setenv(EnvAllowUnsigned, "1")
	srv := manifestServer(t, []byte(sampleManifest), nil)
	t.Setenv(EnvManifest, srv.URL+"/manifest.json")

	m, err := FetchManifest(t.Context())
	if err != nil {
		t.Fatalf("FetchManifest with %s=1: %v", EnvAllowUnsigned, err)
	}
	if m.Version != 1 {
		t.Errorf("Version = %d", m.Version)
	}
}

// Only "1" opts in; other values keep the default refusal.
func TestFetchManifest_SignatureMissingOtherEnvValue(t *testing.T) {
	signedSetup(t)
	t.Setenv(EnvAllowUnsigned, "true")
	srv := manifestServer(t, []byte(sampleManifest), nil)
	t.Setenv(EnvManifest, srv.URL+"/manifest.json")

	if _, err := FetchManifest(t.Context()); !errors.Is(err, ErrManifestUnsigned) {
		t.Fatalf("got %v, want ErrManifestUnsigned", err)
	}
}

func TestFetchManifest_WrongKey(t *testing.T) {
	signedSetup(t)
	t.Setenv(EnvAllowUnsigned, "1") // must not rescue a bad signature
	other := genKey(t, elliptic.P384())
	body := []byte(sampleManifest)
	srv := manifestServer(t, body, signBody(t, other, body))
	url := srv.URL + "/manifest.json"
	t.Setenv(EnvManifest, url)

	_, err := FetchManifest(t.Context())
	if !errors.Is(err, ErrSignatureMismatch) {
		t.Fatalf("got %v, want ErrSignatureMismatch", err)
	}
	if !strings.Contains(err.Error(), url) {
		t.Errorf("error %q does not name the URL", err)
	}
}

func TestFetchManifest_Tampered(t *testing.T) {
	k := signedSetup(t)
	t.Setenv(EnvAllowUnsigned, "1")
	body := []byte(sampleManifest)
	sig := signBody(t, k, body)
	tampered := []byte(strings.Replace(sampleManifest, "deadbeef", "deadbeee", 1))
	srv := manifestServer(t, tampered, sig)
	t.Setenv(EnvManifest, srv.URL+"/manifest.json")

	if _, err := FetchManifest(t.Context()); !errors.Is(err, ErrSignatureMismatch) {
		t.Fatalf("got %v, want ErrSignatureMismatch", err)
	}
}

func TestFetchManifest_ZeroKeys(t *testing.T) {
	k := genKey(t, elliptic.P384())
	useReleaseKeys(t, []byte("# no keys\n"))
	t.Setenv(EnvAllowUnsigned, "1")
	body := []byte(sampleManifest)
	srv := manifestServer(t, body, signBody(t, k, body))
	t.Setenv(EnvManifest, srv.URL+"/manifest.json")

	_, err := FetchManifest(t.Context())
	if !errors.Is(err, ErrNoReleaseKey) {
		t.Fatalf("got %v, want ErrNoReleaseKey", err)
	}
}

func TestFetchManifest_BadKeyType(t *testing.T) {
	p256 := genKey(t, elliptic.P256())
	useReleaseKeys(t, pubPEM(t, &p256.PublicKey))
	t.Setenv(EnvAllowUnsigned, "")
	body := []byte(sampleManifest)
	srv := manifestServer(t, body, []byte("sig"))
	t.Setenv(EnvManifest, srv.URL+"/manifest.json")

	if _, err := FetchManifest(t.Context()); err == nil {
		t.Fatal("expected error for a non-P-384 release key")
	}
}

// A signature fetch that fails for a reason other than 404 is an error,
// never treated as "unsigned".
func TestFetchManifest_SignatureFetchError(t *testing.T) {
	fastRetry(t)
	signedSetup(t)
	t.Setenv(EnvAllowUnsigned, "1")
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, ".sig") {
			http.Error(w, "boom", http.StatusInternalServerError)
			return
		}
		_, _ = w.Write([]byte(sampleManifest))
	}))
	defer srv.Close()
	t.Setenv(EnvManifest, srv.URL+"/manifest.json")

	_, err := FetchManifest(t.Context())
	if err == nil || !strings.Contains(err.Error(), "500") {
		t.Fatalf("expected HTTP 500 error, got %v", err)
	}
}

func TestFetchManifest_RemoteHTTPRejected(t *testing.T) {
	signedSetup(t)
	t.Setenv(EnvAllowUnsigned, "1")
	t.Setenv(EnvManifest, "http://example.com/manifest.json")

	if _, err := FetchManifest(t.Context()); !errors.Is(err, ErrInsecureManifestURL) {
		t.Fatalf("got %v, want ErrInsecureManifestURL", err)
	}
}

func TestFetchManifest_DefaultURLAlsoChecked(t *testing.T) {
	signedSetup(t)
	t.Setenv(EnvManifest, "")
	prev := DefaultManifestURL
	DefaultManifestURL = "http://example.com/manifest.json"
	t.Cleanup(func() { DefaultManifestURL = prev })

	if _, err := FetchManifest(t.Context()); !errors.Is(err, ErrInsecureManifestURL) {
		t.Fatalf("got %v, want ErrInsecureManifestURL", err)
	}
}

// A loopback server may not redirect the fetch to plain http elsewhere.
func TestFetchManifest_RedirectToRemoteHTTPRejected(t *testing.T) {
	signedSetup(t)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, "http://example.com/manifest.json", http.StatusFound)
	}))
	defer srv.Close()
	t.Setenv(EnvManifest, srv.URL+"/manifest.json")

	if _, err := FetchManifest(t.Context()); !errors.Is(err, ErrInsecureManifestURL) {
		t.Fatalf("got %v, want ErrInsecureManifestURL", err)
	}
}

func TestFetchManifest_HTTPError(t *testing.T) {
	fastRetry(t)
	signedSetup(t)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "boom", http.StatusInternalServerError)
	}))
	defer srv.Close()
	t.Setenv(EnvManifest, srv.URL)

	_, err := FetchManifest(t.Context())
	if err == nil || !strings.Contains(err.Error(), "500") {
		t.Errorf("expected HTTP 500 error, got %v", err)
	}
}

// TestFetchManifest_RetriesTransient verifies a transient 5xx (e.g. a
// GitHub CDN 504) is retried and the fetch ultimately succeeds.
func TestFetchManifest_RetriesTransient(t *testing.T) {
	fastRetry(t)
	k := signedSetup(t)
	body := []byte(sampleManifest)
	sig := signBody(t, k, body)
	var attempts int
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/manifest.json.sig" {
			_, _ = w.Write(sig)
			return
		}
		attempts++
		if attempts < 3 {
			http.Error(w, "gateway timeout", http.StatusGatewayTimeout)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write(body)
	}))
	defer srv.Close()
	t.Setenv(EnvManifest, srv.URL+"/manifest.json")

	m, err := FetchManifest(t.Context())
	if err != nil {
		t.Fatalf("FetchManifest after transient 504s: %v", err)
	}
	if m.Version != 1 {
		t.Errorf("Version = %d, want 1", m.Version)
	}
	if attempts != 3 {
		t.Errorf("attempts = %d, want 3 (two 504s then success)", attempts)
	}
}

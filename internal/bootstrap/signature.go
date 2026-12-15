package bootstrap

import (
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/sha512"
	"crypto/x509"
	"encoding/pem"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/url"
	"strings"

	runed "github.com/CryptoLabInc/runed"
)

// EnvAllowUnsigned, when set to "1", lets runed accept a manifest that has
// no signature file at all. It is meant for local development; a signature
// that is present but does not verify is always rejected.
const EnvAllowUnsigned = "RUNED_ALLOW_UNSIGNED"

// signatureMaxBytes bounds the .sig download. A DER ECDSA P-384 signature
// is at most ~104 bytes.
const signatureMaxBytes = 4096

var (
	ErrNoReleaseKey        = errors.New("no release signing key built in")
	ErrSignatureMismatch   = errors.New("signature mismatch")
	ErrManifestUnsigned    = errors.New("manifest signature missing")
	ErrInsecureManifestURL = errors.New("manifest URL must be https (plain http only on loopback)")
)

// releaseKeysPEM is the trusted key set. Tests replace it with throwaway keys.
var releaseKeysPEM = runed.ReleaseKeysPEM

// parseReleaseKeys loads every PEM "PUBLIC KEY" block in data. Text outside
// PEM blocks is ignored; any other block type, or a key that is not ECDSA
// P-384, is an error so a bad key file never silently weakens verification.
func parseReleaseKeys(data []byte) ([]*ecdsa.PublicKey, error) {
	var keys []*ecdsa.PublicKey
	rest := data
	for {
		var block *pem.Block
		block, rest = pem.Decode(rest)
		if block == nil {
			break
		}
		if block.Type != "PUBLIC KEY" {
			return nil, fmt.Errorf("release keys: unexpected PEM block %q", block.Type)
		}
		pub, err := x509.ParsePKIXPublicKey(block.Bytes)
		if err != nil {
			return nil, fmt.Errorf("release keys: parse public key: %w", err)
		}
		ec, ok := pub.(*ecdsa.PublicKey)
		if !ok {
			return nil, fmt.Errorf("release keys: %T is not an ECDSA key", pub)
		}
		if ec.Curve != elliptic.P384() {
			return nil, fmt.Errorf("release keys: curve %s is not P-384", ec.Curve.Params().Name)
		}
		keys = append(keys, ec)
	}
	if len(keys) == 0 {
		return nil, ErrNoReleaseKey
	}
	return keys, nil
}

// verifyReleaseSignature checks sig (DER ECDSA over SHA-384 of body, as
// written by `openssl dgst -sha384 -sign`) against each release key.
func verifyReleaseSignature(body, sig []byte) error {
	keys, err := parseReleaseKeys(releaseKeysPEM)
	if err != nil {
		return err
	}
	digest := sha512.Sum384(body)
	for _, k := range keys {
		if ecdsa.VerifyASN1(k, digest[:], sig) {
			return nil
		}
	}
	return ErrSignatureMismatch
}

// checkManifestURL accepts https, and plain http only for a loopback host
// (localhost, 127.0.0.0/8, ::1) used in tests and local development.
func checkManifestURL(raw string) error {
	u, err := url.Parse(raw)
	if err != nil {
		return fmt.Errorf("%w: %q: %v", ErrInsecureManifestURL, raw, err)
	}
	host := u.Hostname()
	if host == "" {
		return fmt.Errorf("%w: %q has no host", ErrInsecureManifestURL, raw)
	}
	switch strings.ToLower(u.Scheme) {
	case "https":
		return nil
	case "http":
		if isLoopbackHost(host) {
			return nil
		}
	}
	return fmt.Errorf("%w: %q", ErrInsecureManifestURL, raw)
}

func isLoopbackHost(host string) bool {
	if strings.EqualFold(host, "localhost") {
		return true
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}

// manifestClient follows redirects only while they stay within the same
// https / loopback-http rule as the configured URL.
var manifestClient = &http.Client{
	CheckRedirect: func(req *http.Request, via []*http.Request) error {
		if len(via) >= 10 {
			return errors.New("stopped after 10 redirects")
		}
		return checkManifestURL(req.URL.String())
	},
}

// signatureURL returns raw with ".sig" appended to its path.
func signatureURL(raw string) (string, error) {
	u, err := url.Parse(raw)
	if err != nil {
		return "", err
	}
	u.Path += ".sig"
	if u.RawPath != "" {
		u.RawPath += ".sig"
	}
	return u.String(), nil
}

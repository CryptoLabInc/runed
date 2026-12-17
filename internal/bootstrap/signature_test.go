package bootstrap

import (
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/rsa"
	"crypto/sha512"
	"crypto/x509"
	"encoding/pem"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	runed "github.com/CryptoLabInc/runed"
)

func genKey(t *testing.T, curve elliptic.Curve) *ecdsa.PrivateKey {
	t.Helper()
	k, err := ecdsa.GenerateKey(curve, rand.Reader)
	if err != nil {
		t.Fatalf("generate key: %v", err)
	}
	return k
}

func pubPEM(t *testing.T, pub any) []byte {
	t.Helper()
	der, err := x509.MarshalPKIXPublicKey(pub)
	if err != nil {
		t.Fatalf("marshal public key: %v", err)
	}
	return pem.EncodeToMemory(&pem.Block{Type: "PUBLIC KEY", Bytes: der})
}

func signBody(t *testing.T, k *ecdsa.PrivateKey, body []byte) []byte {
	t.Helper()
	d := sha512.Sum384(body)
	sig, err := ecdsa.SignASN1(rand.Reader, k, d[:])
	if err != nil {
		t.Fatalf("sign: %v", err)
	}
	return sig
}

// useReleaseKeys swaps the built-in key set for the given PEM bytes.
func useReleaseKeys(t *testing.T, pemBytes []byte) {
	t.Helper()
	orig := releaseKeysPEM
	releaseKeysPEM = pemBytes
	t.Cleanup(func() { releaseKeysPEM = orig })
}

func TestParseReleaseKeys_PrimaryAndBackup(t *testing.T) {
	a, b := genKey(t, elliptic.P384()), genKey(t, elliptic.P384())
	data := append([]byte("# comment line\nnot pem text\n"), pubPEM(t, &a.PublicKey)...)
	data = append(data, []byte("# backup\n")...)
	data = append(data, pubPEM(t, &b.PublicKey)...)
	keys, err := parseReleaseKeys(data)
	if err != nil {
		t.Fatalf("parseReleaseKeys: %v", err)
	}
	if len(keys) != 2 {
		t.Fatalf("got %d keys, want 2", len(keys))
	}
}

func TestParseReleaseKeys_ZeroKeys(t *testing.T) {
	_, err := parseReleaseKeys([]byte("# only comments\n# here\n"))
	if !errors.Is(err, ErrNoReleaseKey) {
		t.Fatalf("got %v, want ErrNoReleaseKey", err)
	}
	if !strings.Contains(err.Error(), "no release signing key built in") {
		t.Errorf("error %q does not say no key is built in", err)
	}
}

func TestParseReleaseKeys_RejectsP256(t *testing.T) {
	k := genKey(t, elliptic.P256())
	if _, err := parseReleaseKeys(pubPEM(t, &k.PublicKey)); err == nil {
		t.Fatal("expected error for P-256 key")
	}
}

func TestParseReleaseKeys_RejectsRSA(t *testing.T) {
	k, err := rsa.GenerateKey(rand.Reader, 2048)
	if err != nil {
		t.Fatalf("rsa key: %v", err)
	}
	if _, err := parseReleaseKeys(pubPEM(t, &k.PublicKey)); err == nil {
		t.Fatal("expected error for RSA key")
	}
}

func TestParseReleaseKeys_RejectsOtherPEMBlocks(t *testing.T) {
	k := genKey(t, elliptic.P384())
	der, err := x509.MarshalPKCS8PrivateKey(k)
	if err != nil {
		t.Fatalf("marshal private key: %v", err)
	}
	data := pem.EncodeToMemory(&pem.Block{Type: "PRIVATE KEY", Bytes: der})
	if _, err := parseReleaseKeys(data); err == nil {
		t.Fatal("expected error for a non-PUBLIC KEY block")
	}
}

// The embedded release-keys.pem must hold the primary and backup keys.
func TestEmbeddedReleaseKeysWellFormed(t *testing.T) {
	keys, err := parseReleaseKeys(runed.ReleaseKeysPEM)
	if err != nil {
		t.Fatalf("embedded release-keys.pem: %v", err)
	}
	if len(keys) != 2 {
		t.Fatalf("embedded release-keys.pem holds %d keys, want 2 (primary and backup)", len(keys))
	}
}

func TestVerifyReleaseSignature(t *testing.T) {
	primary, backup := genKey(t, elliptic.P384()), genKey(t, elliptic.P384())
	other := genKey(t, elliptic.P384())
	useReleaseKeys(t, append(pubPEM(t, &primary.PublicKey), pubPEM(t, &backup.PublicKey)...))
	body := []byte(sampleManifest)

	if err := verifyReleaseSignature(body, signBody(t, primary, body)); err != nil {
		t.Errorf("primary key: %v", err)
	}
	if err := verifyReleaseSignature(body, signBody(t, backup, body)); err != nil {
		t.Errorf("backup key: %v", err)
	}
	if err := verifyReleaseSignature(body, signBody(t, other, body)); !errors.Is(err, ErrSignatureMismatch) {
		t.Errorf("unknown key: got %v, want ErrSignatureMismatch", err)
	}
	tampered := append([]byte{}, body...)
	tampered[len(tampered)-2] ^= 0x01
	if err := verifyReleaseSignature(tampered, signBody(t, primary, body)); !errors.Is(err, ErrSignatureMismatch) {
		t.Errorf("tampered body: got %v, want ErrSignatureMismatch", err)
	}
	if err := verifyReleaseSignature(body, []byte("garbage")); !errors.Is(err, ErrSignatureMismatch) {
		t.Errorf("garbage signature: got %v, want ErrSignatureMismatch", err)
	}
}

func TestVerifyReleaseSignature_ZeroKeysFails(t *testing.T) {
	k := genKey(t, elliptic.P384())
	useReleaseKeys(t, []byte("# no keys yet\n"))
	body := []byte(sampleManifest)
	err := verifyReleaseSignature(body, signBody(t, k, body))
	if !errors.Is(err, ErrNoReleaseKey) {
		t.Fatalf("got %v, want ErrNoReleaseKey", err)
	}
}

// Signatures made with `openssl dgst -sha384 -sign` must verify, so the
// release workflow and this client agree on the format.
func TestVerifyReleaseSignature_OpenSSLInterop(t *testing.T) {
	openssl, err := exec.LookPath("openssl")
	if err != nil {
		t.Skip("openssl not available")
	}
	dir := t.TempDir()
	keyPath := filepath.Join(dir, "key.pem")
	pubPath := filepath.Join(dir, "pub.pem")
	bodyPath := filepath.Join(dir, "manifest.json")
	sigPath := bodyPath + ".sig"
	if err := os.WriteFile(bodyPath, []byte(sampleManifest), 0o600); err != nil {
		t.Fatal(err)
	}
	run := func(args ...string) {
		t.Helper()
		if out, err := exec.Command(openssl, args...).CombinedOutput(); err != nil {
			t.Fatalf("openssl %v: %v\n%s", args, err, out)
		}
	}
	run("ecparam", "-name", "secp384r1", "-genkey", "-noout", "-out", keyPath)
	run("ec", "-in", keyPath, "-pubout", "-out", pubPath)
	run("dgst", "-sha384", "-sign", keyPath, "-out", sigPath, bodyPath)

	pub, err := os.ReadFile(pubPath)
	if err != nil {
		t.Fatal(err)
	}
	sig, err := os.ReadFile(sigPath)
	if err != nil {
		t.Fatal(err)
	}
	useReleaseKeys(t, pub)
	if err := verifyReleaseSignature([]byte(sampleManifest), sig); err != nil {
		t.Fatalf("openssl signature did not verify: %v", err)
	}

	// And the reverse: a Go signature verifies with openssl.
	gk := genKey(t, elliptic.P384())
	goPub := filepath.Join(dir, "go-pub.pem")
	goSig := filepath.Join(dir, "go.sig")
	if err := os.WriteFile(goPub, pubPEM(t, &gk.PublicKey), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(goSig, signBody(t, gk, []byte(sampleManifest)), 0o600); err != nil {
		t.Fatal(err)
	}
	run("dgst", "-sha384", "-verify", goPub, "-signature", goSig, bodyPath)
}

func TestCheckManifestURL(t *testing.T) {
	ok := []string{
		"https://github.com/CryptoLabInc/runed/releases/download/v1.0.0/manifest.json",
		"http://127.0.0.1:8000/manifest.json",
		"http://127.1.2.3/manifest.json",
		"http://localhost:8000/manifest.json",
		"http://LOCALHOST/manifest.json",
		"http://[::1]:8000/manifest.json",
	}
	for _, u := range ok {
		if err := checkManifestURL(u); err != nil {
			t.Errorf("%s: unexpected error %v", u, err)
		}
	}
	bad := []string{
		"http://example.com/manifest.json",
		"http://10.0.0.1/manifest.json",
		"http://localhost.example.com/manifest.json",
		"http://0.0.0.0/manifest.json",
		"file:///tmp/manifest.json",
		"ftp://example.com/manifest.json",
		"https:///manifest.json",
		"manifest.json",
	}
	for _, u := range bad {
		if err := checkManifestURL(u); !errors.Is(err, ErrInsecureManifestURL) {
			t.Errorf("%s: got %v, want ErrInsecureManifestURL", u, err)
		}
	}
}

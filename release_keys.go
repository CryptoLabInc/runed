package runed

import _ "embed"

// ReleaseKeysPEM is the repository's release-keys.pem: the PEM-encoded
// ECDSA P-384 public keys that release manifests must be signed with.
// It is compiled in (not injected via ldflags) so a rebuild cannot drop it.
//
//go:embed release-keys.pem
var ReleaseKeysPEM []byte

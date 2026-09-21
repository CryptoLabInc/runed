package backend

import (
	"slices"
	"strings"
	"testing"
)

func flagValue(args []string, flag string) (string, bool) {
	i := slices.Index(args, flag)
	if i < 0 || i+1 >= len(args) {
		return "", false
	}
	return args[i+1], true
}

// TestArgs pins the llama-server command line: production flags stay, and
// the two laptop knobs (Threads, LowMemory) map to -t and the micro-batch
// sizes exactly as measured in rune-bench/bench/runed-laptop-energy-2026-09-21.
func TestArgs(t *testing.T) {
	base := Config{BinaryPath: "/x/llama-server", ModelPath: "/m.gguf", Host: "127.0.0.1", CtxSize: 2048}

	t.Run("defaults", func(t *testing.T) {
		args := NewLlamaBackend(base).args()
		if _, ok := flagValue(args, "-t"); ok {
			t.Fatalf("Threads=0 must not emit -t: %v", args)
		}
		for _, f := range []string{"--batch-size", "--ubatch-size"} {
			if v, _ := flagValue(args, f); v != "256" {
				t.Fatalf("%s = %q want 256", f, v)
			}
		}
		for _, want := range []string{"--embeddings", "--pooling", "--cache-ram", "--no-repack", "--parallel"} {
			if !slices.Contains(args, want) {
				t.Fatalf("missing %s in %s", want, strings.Join(args, " "))
			}
		}
	})

	t.Run("threads", func(t *testing.T) {
		c := base
		c.Threads = 4
		if v, _ := flagValue(NewLlamaBackend(c).args(), "-t"); v != "4" {
			t.Fatalf("-t = %q want 4", v)
		}
	})

	t.Run("low memory", func(t *testing.T) {
		c := base
		c.LowMemory = true
		args := NewLlamaBackend(c).args()
		for _, f := range []string{"--batch-size", "--ubatch-size"} {
			if v, _ := flagValue(args, f); v != "16" {
				t.Fatalf("%s = %q want 16 (below BLAS threshold)", f, v)
			}
		}
	})
}

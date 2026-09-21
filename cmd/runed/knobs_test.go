package main

import (
	"io"
	"log/slog"
	"os"
	"runtime"
	"testing"
)

func quietLogger() *slog.Logger { return slog.New(slog.NewTextHandler(io.Discard, nil)) }

func TestParseThreads(t *testing.T) {
	want := runtime.NumCPU()
	if want > 4 {
		want = 4
	}
	cases := []struct {
		env  string
		want int
	}{
		{"", want},    // unset → capped default
		{"0", 0},      // explicit 0 → llama-server default
		{"6", 6},      // explicit
		{"abc", want}, // invalid → default
		{"-1", want},  // negative → default
	}
	for _, c := range cases {
		t.Setenv("RUNED_THREADS", c.env)
		if c.env == "" {
			os.Unsetenv("RUNED_THREADS")
		}
		if got := parseThreads(quietLogger()); got != c.want {
			t.Errorf("RUNED_THREADS=%q: got %d want %d", c.env, got, c.want)
		}
	}
}

func TestParseLowMemory(t *testing.T) {
	for env, want := range map[string]bool{"": false, "0": false, "false": false, "1": true, "true": true, "TRUE": true, "maybe": false} {
		t.Setenv("RUNED_LOW_MEMORY", env)
		if env == "" {
			os.Unsetenv("RUNED_LOW_MEMORY")
		}
		if got := parseLowMemory(quietLogger()); got != want {
			t.Errorf("RUNED_LOW_MEMORY=%q: got %v want %v", env, got, want)
		}
	}
}

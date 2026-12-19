package embed

import (
	"context"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"
)

// openTestModel loads the 270m bundle from the shared folder, or skips: unit
// tests never download anything.
func openTestModel(t *testing.T) *Model {
	t.Helper()
	dir, err := SharedModelsDir()
	if err != nil {
		t.Skip(err)
	}
	if _, err := os.Stat(filepath.Join(dir, Bundles[0].FileName)); err != nil {
		t.Skip("270m bundle not in the shared models folder")
	}
	m, err := Open(context.Background(), Options{Threads: 2})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { m.Close() })
	return m
}

func dot(a, b []float32) float64 {
	var s float64
	for i := range a {
		s += float64(a[i]) * float64(b[i])
	}
	return s
}

func TestModelEmbedsUnitVectorsDeterministically(t *testing.T) {
	m := openTestModel(t)
	ctx := context.Background()
	doc := DocumentText("liustack/sqlite", "A pure Go SQLite driver with a vector search extension.", true)
	start := time.Now()
	a, err := m.Embed(ctx, doc)
	if err != nil {
		t.Fatal(err)
	}
	cold := time.Since(start)
	start = time.Now()
	b, err := m.Embed(ctx, doc) // second run reads every token from the memo
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("cold %v, memoised %v, %d tokens", cold, time.Since(start), m.CountTokens(doc))
	if len(a) != Dims {
		t.Fatalf("got %d dims", len(a))
	}
	if n := math.Sqrt(dot(a, a)); math.Abs(n-1) > 1e-4 {
		t.Fatalf("norm %v", n)
	}
	for i := range a {
		if a[i] != b[i] {
			t.Fatalf("memoised embed differs at %d: %v vs %v", i, a[i], b[i])
		}
	}
	related, _ := m.Embed(ctx, QueryText("sqlite vector search in go"))
	unrelated, _ := m.Embed(ctx, QueryText("chocolate cake recipe"))
	if dot(a, related) <= dot(a, unrelated) {
		t.Fatalf("related %v <= unrelated %v", dot(a, related), dot(a, unrelated))
	}
}

package vcache

import (
	"math"
	"path/filepath"
	"testing"
)

func TestCacheRoundTripAndTruncate(t *testing.T) {
	path := filepath.Join(t.TempDir(), "v.db")
	c, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	a := Key{Text: "hello", Bundle: "270m", SeqLen: 0, Variant: "doc"}
	b := a
	b.Variant = "query" // same text, other variant: a different entry
	if err := c.PutMany([]Key{a}, [][]float32{{0.6, 0.8, 0}}); err != nil {
		t.Fatal(err)
	}
	c.Close()

	c, err = Open(path) // survives a reopen
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	got, err := c.GetMany([]Key{a, b})
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 || got[0][1] != float32(0.8) {
		t.Fatalf("got %v", got)
	}
	tr := Truncate([]float32{3, 4, 12}, 2)
	if len(tr) != 2 || math.Abs(float64(tr[0])-0.6) > 1e-6 || math.Abs(float64(tr[1])-0.8) > 1e-6 {
		t.Fatalf("truncate %v", tr)
	}
}

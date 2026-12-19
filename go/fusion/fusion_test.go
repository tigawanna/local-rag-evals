package fusion

import (
	"slices"
	"testing"

	"github.com/tigawanna/local-rag-evals/go/index"
)

func hits(ids ...string) []index.Hit {
	out := make([]index.Hit, len(ids))
	for i, id := range ids {
		out[i] = index.Hit{DocID: id, Distance: 0.1 * float64(i+1)}
	}
	return out
}

func TestFuse(t *testing.T) {
	kw := hits("a", "b", "c")
	sem := hits("c", "d", "a") // distances 0.1, 0.2, 0.3
	cases := []struct {
		name string
		opts Options
		want []string
	}{
		{"semantic", Options{Method: SemanticOnly}, []string{"c", "d", "a"}},
		{"keyword", Options{Method: KeywordOnly}, []string{"a", "b", "c"}},
		{"replace", Options{Method: Replace}, []string{"c", "d", "a"}},
		{"replace falls back when the cut empties semantic", Options{Method: Replace, MaxDistance: 0.05}, []string{"a", "b", "c"}},
		// a: 1/61+1/63, c: 1/61+1/63 — tie, semantic order first (c).
		{"rrf", Options{Method: RRF}, []string{"c", "a", "d", "b"}},
		// Cut keeps only c (0.1): c = 1/61 + 1/63 beats a = 1/61.
		{"rrf with cut", Options{Method: RRF, MaxDistance: 0.15}, []string{"c", "a", "b"}},
		{"weighted towards keyword", Options{Method: WeightedRRF, KeywordWeight: 2, SemanticWeight: 1}, []string{"a", "c", "b", "d"}},
		{"limit", Options{Method: RRF, Limit: 2}, []string{"c", "a"}},
	}
	for _, c := range cases {
		if got := Fuse(kw, sem, c.opts); !slices.Equal(got, c.want) {
			t.Errorf("%s: got %v want %v", c.name, got, c.want)
		}
	}
}

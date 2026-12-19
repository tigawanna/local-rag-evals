package metrics

import (
	"math"
	"testing"
	"time"
)

func near(a, b float64) bool { return math.Abs(a-b) < 1e-9 }

func TestScore(t *testing.T) {
	s := Score([]string{"x", "a", "y", "b"}, []string{"a", "b"})
	if !near(s.Recall1, 0) || !near(s.Recall5, 1) || !near(s.MRR10, 0.5) {
		t.Fatalf("%+v", s)
	}
	// DCG = 1/log2(3) + 1/log2(5); ideal = 1 + 1/log2(3).
	want := (1/math.Log2(3) + 1/math.Log2(5)) / (1 + 1/math.Log2(3))
	if !near(s.NDCG10, want) {
		t.Fatalf("ndcg %v want %v", s.NDCG10, want)
	}
	if p := Score([]string{"a"}, []string{"a"}); !near(p.NDCG10, 1) || !near(p.Recall1, 1) {
		t.Fatalf("perfect: %+v", p)
	}
	m := Mean([]Scores{{MRR10: 1}, {MRR10: 0}})
	if !near(m.MRR10, 0.5) {
		t.Fatal(m)
	}
	ds := []time.Duration{5, 1, 4, 2, 3}
	if Percentile(ds, 50) != 3 || Percentile(ds, 95) != 5 {
		t.Fatal(Percentile(ds, 50), Percentile(ds, 95))
	}
}

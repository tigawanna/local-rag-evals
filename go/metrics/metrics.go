// Package metrics scores ranked result lists against relevance labels and
// summarises timings.
package metrics

import (
	"math"
	"slices"
	"time"
)

// Scores are the per-query quality numbers, averaged by Mean.
type Scores struct {
	Recall1, Recall5, Recall10 float64
	MRR10, NDCG10              float64
}

// Score rates one ranked list. Relevance is binary (BEIR's SciFact qrels
// are all 1), so nDCG uses gain 1 per relevant doc. Recall@k is the share
// of relevant docs found in the top k.
func Score(ranked []string, relevant []string) Scores {
	rel := make(map[string]bool, len(relevant))
	for _, id := range relevant {
		rel[id] = true
	}
	var s Scores
	if len(rel) == 0 {
		return s
	}
	found := 0
	var dcg float64
	for i := 0; i < len(ranked) && i < 10; i++ {
		if !rel[ranked[i]] {
			continue
		}
		found++
		if s.MRR10 == 0 {
			s.MRR10 = 1 / float64(i+1)
		}
		dcg += 1 / math.Log2(float64(i+2))
		if i < 1 {
			s.Recall1 += 1
		}
		if i < 5 {
			s.Recall5 += 1
		}
		s.Recall10 += 1
	}
	n := float64(len(rel))
	s.Recall1 /= n
	s.Recall5 /= n
	s.Recall10 /= n
	var ideal float64
	for i := 0; i < len(rel) && i < 10; i++ {
		ideal += 1 / math.Log2(float64(i+2))
	}
	s.NDCG10 = dcg / ideal
	_ = found
	return s
}

// Mean averages scores (zero value for none).
func Mean(all []Scores) Scores {
	var m Scores
	if len(all) == 0 {
		return m
	}
	for _, s := range all {
		m.Recall1 += s.Recall1
		m.Recall5 += s.Recall5
		m.Recall10 += s.Recall10
		m.MRR10 += s.MRR10
		m.NDCG10 += s.NDCG10
	}
	n := float64(len(all))
	m.Recall1 /= n
	m.Recall5 /= n
	m.Recall10 /= n
	m.MRR10 /= n
	m.NDCG10 /= n
	return m
}

// Percentile returns the p-th percentile (0–100) by nearest rank.
func Percentile(durations []time.Duration, p float64) time.Duration {
	if len(durations) == 0 {
		return 0
	}
	sorted := slices.Clone(durations)
	slices.Sort(sorted)
	rank := int(math.Ceil(p/100*float64(len(sorted)))) - 1
	return sorted[max(0, min(rank, len(sorted)-1))]
}

// PercentileFloat is Percentile for plain numbers (e.g. distances).
func PercentileFloat(values []float64, p float64) float64 {
	if len(values) == 0 {
		return math.NaN()
	}
	sorted := slices.Clone(values)
	slices.Sort(sorted)
	rank := int(math.Ceil(p/100*float64(len(sorted)))) - 1
	return sorted[max(0, min(rank, len(sorted)-1))]
}

// Package fusion merges a keyword hit list and a semantic hit list into the
// one ranked list a search box shows.
package fusion

import (
	"sort"

	"github.com/tigawanna/local-rag-evals/go/index"
)

// Method names a way to combine the two lists.
type Method string

const (
	// SemanticOnly ignores the keyword list.
	SemanticOnly Method = "semantic"
	// KeywordOnly ignores the semantic list.
	KeywordOnly Method = "keyword"
	// Replace is Tangerine today: show the keyword hits first, then replace
	// them wholesale by the semantic hits once there are any.
	Replace Method = "replace"
	// RRF is reciprocal rank fusion with K=60 (CraVfted's hybrid-rank.ts):
	// each list adds 1/(K+rank) per hit, so a doc both lists like rises.
	RRF Method = "rrf"
	// WeightedRRF is RRF with a weight per list.
	WeightedRRF Method = "wrrf"
)

// K is the usual RRF constant: it damps the gap between rank 1 and rank 2.
const K = 60

// Options tune Fuse.
type Options struct {
	Method Method
	// SemanticWeight and KeywordWeight scale each list in WeightedRRF.
	SemanticWeight, KeywordWeight float64
	// MaxDistance drops semantic hits farther than this cosine distance
	// before fusing (0 = no cut-off). With Replace, an empty semantic list
	// after the cut falls back to keyword hits, as the app does when no
	// model is ready.
	MaxDistance float64
	// Limit caps the fused list (0 = no cap).
	Limit int
}

// Cut applies the distance cut-off to a semantic list.
func Cut(semantic []index.Hit, maxDistance float64) []index.Hit {
	if maxDistance <= 0 {
		return semantic
	}
	out := semantic[:0:0] // a new empty slice; never alias the caller's
	for _, h := range semantic {
		if h.Distance <= maxDistance {
			out = append(out, h)
		}
	}
	return out
}

// Fuse combines the lists into doc ids, best first.
func Fuse(keyword, semantic []index.Hit, opts Options) []string {
	semantic = Cut(semantic, opts.MaxDistance)
	var out []string
	switch opts.Method {
	case SemanticOnly:
		out = ids(semantic)
	case KeywordOnly:
		out = ids(keyword)
	case Replace:
		if len(semantic) > 0 {
			out = ids(semantic)
		} else {
			out = ids(keyword)
		}
	case RRF:
		out = rrf(keyword, semantic, 1, 1)
	case WeightedRRF:
		out = rrf(keyword, semantic, opts.KeywordWeight, opts.SemanticWeight)
	default:
		panic("fusion: unknown method " + string(opts.Method))
	}
	if opts.Limit > 0 && len(out) > opts.Limit {
		out = out[:opts.Limit]
	}
	return out
}

func ids(hits []index.Hit) []string {
	out := make([]string, len(hits))
	for i, h := range hits {
		out[i] = h.DocID
	}
	return out
}

// rrf mirrors hybrid-rank.ts: semantic hits are added first, so on a tie
// the semantic order wins (a stable sort keeps insertion order).
func rrf(keyword, semantic []index.Hit, wk, ws float64) []string {
	score := map[string]float64{}
	var order []string
	add := func(hits []index.Hit, w float64) {
		seen := map[string]bool{}
		for rank, h := range hits {
			if seen[h.DocID] {
				continue
			}
			seen[h.DocID] = true
			if _, ok := score[h.DocID]; !ok {
				order = append(order, h.DocID)
			}
			score[h.DocID] += w / float64(K+rank+1)
		}
	}
	add(semantic, ws)
	add(keyword, wk)
	sort.SliceStable(order, func(i, j int) bool { return score[order[i]] > score[order[j]] })
	return order
}

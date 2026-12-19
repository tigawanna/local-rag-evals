package main

import (
	"fmt"

	"github.com/tigawanna/local-rag-evals/go/fusion"
	"github.com/tigawanna/local-rag-evals/go/pipeline"
)

// Config is one row of the comparison table: a document representation, a
// vector width, a keyword retriever and a way to fuse the two.
type Config struct {
	Group   string
	Name    string
	Rep     pipeline.Rep
	Dims    int    // 0: no semantic side
	Keyword string // keywordNone, keywordBM25, keywordILIKE, keywordILIKEAll
	Fusion  fusion.Options
}

const (
	keywordNone     = "none"
	keywordBM25     = "bm25"
	keywordBM25All  = "bm25-all"  // every word must match, bm25 order
	keywordILIKE    = "ilike"     // CraVfted: 8 hits per collection
	keywordILIKEAll = "ilike-all" // same predicate, no cap
)

// Depth of each list before fusion. Semantic keeps 100 so a cut-off has
// something to cut; the app UIs show far fewer.
const (
	semanticDepth = 100
	keywordDepth  = 100
	// sharedMaxDistance is SPEC.md's cut-off (cosine distance at 256d).
	sharedMaxDistance = 0.45
)

// The baseline every one-knob sweep varies from: Tangerine's representation
// (prompt, chunks, 512), full width, semantic only.
var baseRep = pipeline.Rep{Bundle: "270m", SeqLen: 512, DocPrompt: true, Chunking: pipeline.ChunkOn}

func semantic(group, name string, rep pipeline.Rep, dims int) Config {
	return Config{Group: group, Name: name, Rep: rep, Dims: dims, Keyword: keywordNone, Fusion: fusion.Options{Method: fusion.SemanticOnly}}
}

// sweepGroups lists every group in report order.
var sweepGroups = []string{"apps", "dims", "prompt", "chunking", "seqlen", "keyword", "fusion", "cutoff"}

// buildConfigs returns the configs of the chosen groups. Each group changes
// one knob from the baseline, so a row's difference from its neighbours is
// that knob alone; "apps" pins what each app ships today.
func buildConfigs(groups []string) []Config {
	var out []Config
	for _, g := range groups {
		switch g {
		case "apps":
			out = append(out,
				Config{Group: g, Name: "CraVfted today (256d, raw, no chunks, ILIKE, RRF)",
					Rep: pipeline.Rep{Bundle: "270m", SeqLen: 512, DocPrompt: false, Chunking: pipeline.ChunkOff}, Dims: 256,
					Keyword: keywordILIKE, Fusion: fusion.Options{Method: fusion.RRF}},
				Config{Group: g, Name: "Tangerine today (768d, prompt, chunks, bm25, replace)",
					Rep: baseRep, Dims: 768, Keyword: keywordBM25, Fusion: fusion.Options{Method: fusion.Replace}},
				// The shared target both apps move to (SPEC.md). Keep in step with it.
				Config{Group: g, Name: "Shared spec (256d, prompt, chunks, bm25 all-words, RRF, cut 0.45)",
					Rep: baseRep, Dims: 256, Keyword: keywordBM25All, Fusion: fusion.Options{Method: fusion.RRF, MaxDistance: sharedMaxDistance}},
			)
		case "dims":
			for _, d := range []int{768, 512, 256, 128} {
				out = append(out, semantic(g, fmt.Sprintf("%dd", d), baseRep, d))
			}
		case "prompt":
			raw := baseRep
			raw.DocPrompt = false
			out = append(out,
				semantic(g, "doc prompt on (title: X | text: Y)", baseRep, 768),
				semantic(g, "doc prompt off (title\\ntext)", raw, 768),
				// What the cache holds when only the two apps' representations
				// are embedded (raw = CraVfted's no-chunk text). Where no doc
				// is longer than the window, chunks change nothing, so these
				// isolate the prompt.
				semantic(g, "prompt + chunks, 768d", baseRep, 768),
				semantic(g, "raw, no chunks, 768d", pipeline.Rep{Bundle: "270m", SeqLen: 512, Chunking: pipeline.ChunkOff}, 768),
				semantic(g, "prompt + chunks, 256d", baseRep, 256),
				semantic(g, "raw, no chunks, 256d", pipeline.Rep{Bundle: "270m", SeqLen: 512, Chunking: pipeline.ChunkOff}, 256))
		case "chunking":
			for _, c := range []string{pipeline.ChunkOff, pipeline.ChunkOn, pipeline.ChunkTitle} {
				rep := baseRep
				rep.Chunking = c
				out = append(out, semantic(g, map[string]string{
					pipeline.ChunkOff: "off (cut at 512)", pipeline.ChunkOn: "on (title on first chunk)", pipeline.ChunkTitle: "on, title on every chunk",
				}[c], rep, 768))
			}
		case "seqlen":
			for _, c := range []string{pipeline.ChunkOff, pipeline.ChunkOn} {
				for _, n := range []int{512, 1024} {
					rep := baseRep
					rep.Chunking, rep.SeqLen = c, n
					out = append(out, semantic(g, fmt.Sprintf("%d tokens, chunking %s", n, c), rep, 768))
				}
			}
		case "keyword":
			for _, k := range []string{keywordILIKE, keywordILIKEAll, keywordBM25, keywordBM25All} {
				out = append(out, Config{Group: g, Name: map[string]string{
					keywordILIKE: "ILIKE, 8 per collection, id order (CraVfted)", keywordILIKEAll: "ILIKE, uncapped, id order", keywordBM25: "FTS5 bm25 (Tangerine)", keywordBM25All: "FTS5 bm25, every word must match",
				}[k], Rep: baseRep, Keyword: k, Fusion: fusion.Options{Method: fusion.KeywordOnly}})
			}
		case "fusion":
			out = append(out,
				semantic(g, "semantic only", baseRep, 768),
				Config{Group: g, Name: "bm25 only", Rep: baseRep, Keyword: keywordBM25, Fusion: fusion.Options{Method: fusion.KeywordOnly}},
				Config{Group: g, Name: "replace (Tangerine)", Rep: baseRep, Dims: 768, Keyword: keywordBM25, Fusion: fusion.Options{Method: fusion.Replace}},
				Config{Group: g, Name: "RRF K=60 + bm25", Rep: baseRep, Dims: 768, Keyword: keywordBM25, Fusion: fusion.Options{Method: fusion.RRF}},
				Config{Group: g, Name: "RRF K=60 + bm25 all-words", Rep: baseRep, Dims: 768, Keyword: keywordBM25All, Fusion: fusion.Options{Method: fusion.RRF}},
				Config{Group: g, Name: "RRF K=60 + ILIKE (CraVfted)", Rep: baseRep, Dims: 768, Keyword: keywordILIKE, Fusion: fusion.Options{Method: fusion.RRF}},
				Config{Group: g, Name: "weighted RRF sem 2 : bm25 1", Rep: baseRep, Dims: 768, Keyword: keywordBM25, Fusion: fusion.Options{Method: fusion.WeightedRRF, SemanticWeight: 2, KeywordWeight: 1}},
				Config{Group: g, Name: "weighted RRF sem 1 : bm25 2", Rep: baseRep, Dims: 768, Keyword: keywordBM25, Fusion: fusion.Options{Method: fusion.WeightedRRF, SemanticWeight: 1, KeywordWeight: 2}},
			)
		case "cutoff":
			for _, t := range []float64{0, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7} {
				name := "no cut-off"
				if t > 0 {
					name = fmt.Sprintf("distance ≤ %.2f (similarity ≥ %.2f)", t, 1-t)
				}
				out = append(out, Config{Group: g, Name: "RRF + bm25, " + name, Rep: baseRep, Dims: 768, Keyword: keywordBM25,
					Fusion: fusion.Options{Method: fusion.RRF, MaxDistance: t}})
			}
			// The shared spec's search: 256d vectors sit further apart than
			// 768d ones, so its threshold is swept separately.
			for _, t := range []float64{0, 0.35, 0.4, 0.45, 0.5, 0.55} {
				name := "no cut-off"
				if t > 0 {
					name = fmt.Sprintf("distance ≤ %.2f", t)
				}
				out = append(out, Config{Group: g, Name: "256d RRF + bm25 all-words, " + name, Rep: baseRep, Dims: 256, Keyword: keywordBM25All,
					Fusion: fusion.Options{Method: fusion.RRF, MaxDistance: t}})
			}
		case "scale":
			// Used by the scale runs: the few rows worth watching as the
			// corpus grows.
			out = append(out,
				semantic(g, "semantic 768d", baseRep, 768),
				semantic(g, "semantic 256d", baseRep, 256),
				Config{Group: g, Name: "ILIKE (CraVfted)", Rep: baseRep, Keyword: keywordILIKE, Fusion: fusion.Options{Method: fusion.KeywordOnly}},
				Config{Group: g, Name: "bm25", Rep: baseRep, Keyword: keywordBM25, Fusion: fusion.Options{Method: fusion.KeywordOnly}},
				Config{Group: g, Name: "RRF + bm25, 768d", Rep: baseRep, Dims: 768, Keyword: keywordBM25, Fusion: fusion.Options{Method: fusion.RRF}},
				Config{Group: g, Name: "RRF + ILIKE, 256d", Rep: baseRep, Dims: 256, Keyword: keywordILIKE, Fusion: fusion.Options{Method: fusion.RRF}},
			)
		default:
			panic("unknown sweep group " + g)
		}
	}
	return out
}

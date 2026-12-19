package main

import (
	"context"
	"fmt"
	"io"
	"math"
	"path/filepath"

	"github.com/tigawanna/local-rag-evals/go/corpus"
	"github.com/tigawanna/local-rag-evals/go/embed"
	"github.com/tigawanna/local-rag-evals/go/pipeline"
)

// checkBundles embeds a sample of docs and queries with 270m and each other
// bundle and reports how far their vectors are apart. The apps assume the
// text towers are byte-identical (one store key for all three); if this
// prints cosine 1.000000 the bundle axis can be dropped from every sweep.
func checkBundles(ctx context.Context, v *pipeline.Vectors, dataDir, corpusName string, bundles []string, out io.Writer) error {
	ds, err := corpus.Load(filepath.Join(dataDir, corpusName))
	if err != nil {
		return err
	}
	tok, err := v.Tokenizer("270m")
	if err != nil {
		return err
	}
	var texts, queries []string
	step := max(1, len(ds.Docs)/48)
	for i := 0; i < len(ds.Docs) && len(texts) < 48; i += step {
		texts = append(texts, pipeline.DocTexts(tok, baseRep, ds.Docs[i].Title, ds.Docs[i].Text)[0])
	}
	for i := 0; i < len(ds.Queries) && i < 16; i++ {
		queries = append(queries, embed.QueryText(ds.Queries[i].Text))
	}
	ref, err := v.Get(ctx, "270m", 512, texts, "doc", "270m sample")
	if err != nil {
		return err
	}
	refQ, err := v.Get(ctx, "270m", 512, queries, "query", "270m queries")
	if err != nil {
		return err
	}
	fmt.Fprintf(out, "\n## Bundle check (%s: %d docs + %d queries vs 270m)\n\n| bundle | min cosine | mean cosine | max |Δ| per dim |\n|---|---|---|---|\n", corpusName, len(texts), len(queries))
	for _, b := range bundles {
		if b == "270m" {
			continue
		}
		got, err := v.Get(ctx, b, 512, texts, "doc", b+" sample")
		if err != nil {
			fmt.Fprintf(out, "| %s | unavailable: %v | | |\n", b, err)
			continue
		}
		gotQ, err := v.Get(ctx, b, 512, queries, "query", b+" queries")
		if err != nil {
			return err
		}
		minCos, sum, maxDiff := 2.0, 0.0, 0.0
		pairs := append(append([][2][]float32{}, zip(ref, got)...), zip(refQ, gotQ)...)
		for _, p := range pairs {
			var dot float64
			for i := range p[0] {
				dot += float64(p[0][i]) * float64(p[1][i])
				maxDiff = math.Max(maxDiff, math.Abs(float64(p[0][i]-p[1][i])))
			}
			minCos = math.Min(minCos, dot)
			sum += dot
		}
		fmt.Fprintf(out, "| %s | %.6f | %.6f | %.2g |\n", b, minCos, sum/float64(len(pairs)), maxDiff)
	}
	return nil
}

func zip(a, b [][]float32) [][2][]float32 {
	out := make([][2][]float32, len(a))
	for i := range a {
		out[i] = [2][]float32{a[i], b[i]}
	}
	return out
}

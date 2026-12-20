package main

import (
	"context"
	"fmt"
	"io"
	"math"
	"path/filepath"

	"github.com/tigawanna/local-rag-evals/go/corpus"
	"github.com/tigawanna/local-rag-evals/go/index"
	"github.com/tigawanna/local-rag-evals/go/pipeline"
)

// checkBundles embeds a sample of docs and queries with 270m and each other
// bundle and reports how far their vectors are apart. The apps assume the
// text towers are byte-identical (one store key for all three); if this
// prints cosine 1.000000 the bundle axis can be dropped from every sweep.
func checkBundles(ctx context.Context, v *pipeline.Vectors, st *fileStore, indexDir, dataDir, corpusName string, bundles []string, out io.Writer) error {
	ds, err := corpus.Load(filepath.Join(dataDir, corpusName))
	if err != nil {
		return err
	}
	// The sample is a small dataset of its own, so its vectors live in their
	// own variant files: <corpus>-bundle-sample/<bundle>-...-768d.db.
	sample := &corpus.Dataset{Name: corpusName + "-bundle-sample"}
	step := max(1, len(ds.Docs)/48)
	for i := 0; i < len(ds.Docs) && len(sample.Docs) < 48; i += step {
		sample.Docs = append(sample.Docs, ds.Docs[i])
	}
	sample.Queries = ds.Queries[:min(16, len(ds.Queries))]
	dir := filepath.Join(indexDir, sanitize(sample.Name))
	vectorsOf := func(bundle string) ([][]float32, [][]float32, error) {
		rep := pipeline.Rep{Bundle: bundle, SeqLen: 512, DocPrompt: true, Chunking: pipeline.ChunkOff}
		d, files, err := prepareRep(ctx, v, st, sample, rep, []int{index.FullDims}, dir)
		for _, f := range files {
			f.Keep()
		}
		if err != nil {
			return nil, nil, err
		}
		docs := make([][]float32, len(d.docVecs))
		for i, chunks := range d.docVecs {
			docs[i] = chunks[0]
		}
		return docs, d.queryVecs, nil
	}
	ref, refQ, err := vectorsOf("270m")
	if err != nil {
		return err
	}
	texts, queries := ref, refQ
	fmt.Fprintf(out, "\n## Bundle check (%s: %d docs + %d queries vs 270m)\n\n| bundle | min cosine | mean cosine | max |Δ| per dim |\n|---|---|---|---|\n", corpusName, len(texts), len(queries))
	for _, b := range bundles {
		if b == "270m" {
			continue
		}
		got, gotQ, err := vectorsOf(b)
		if err != nil {
			fmt.Fprintf(out, "| %s | unavailable: %v | | |\n", b, err)
			continue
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

package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/tigawanna/local-rag-evals/go/corpus"
	"github.com/tigawanna/local-rag-evals/go/embed"
	"github.com/tigawanna/local-rag-evals/go/fusion"
	"github.com/tigawanna/local-rag-evals/go/index"
	"github.com/tigawanna/local-rag-evals/go/metrics"
	"github.com/tigawanna/local-rag-evals/go/pipeline"
	"github.com/tigawanna/local-rag-evals/go/vcache"
)

type evalOptions struct {
	probe     bool
	embedOnly bool
	// indexDir holds one SQLite file per variant:
	// <indexDir>/<dataset>/<rep>-<dims>d.db, or keyword.db for keyword-only
	// rows. The files are also where the vectors are kept (package index).
	indexDir string
	store    *fileStore
}

// repData is everything embedded for one representation of a dataset.
type repData struct {
	docVecs   [][][]float32 // doc → chunk → 768-d vector
	queryVecs [][]float32
	texts     int     // chunk texts across all docs
	avgTokens float64 // per text
	cutDocs   int     // texts longer than the window (their tail is lost)
}

// result is one evaluated config.
type result struct {
	cfg       Config
	scores    metrics.Scores
	byKind    map[string]metrics.Scores
	latencies []time.Duration
	indexMB   float64
	// Cut-off diagnostics (semantic side only).
	keptSemantic float64 // mean semantic hits left after the cut
	lostRelevant float64 // share of relevant docs in the uncut semantic top 10 that the cut removed
}

func evaluate(ctx context.Context, v *pipeline.Vectors, ds *corpus.Dataset, configs []Config, opts evalOptions, out io.Writer) error {
	// 1. Embed (or read from the variant files) every representation the
	// semantic configs use, writing one file per (representation, dims).
	idxDir := filepath.Join(opts.indexDir, sanitize(ds.Name))
	var reps []pipeline.Rep
	dimsOf := map[pipeline.Rep][]int{}
	for _, c := range configs {
		if c.Dims == 0 {
			continue
		}
		if !slices.Contains(reps, c.Rep) {
			reps = append(reps, c.Rep)
		}
		if !slices.Contains(dimsOf[c.Rep], c.Dims) {
			dimsOf[c.Rep] = append(dimsOf[c.Rep], c.Dims)
		}
	}
	indexes := map[string]*index.Index{}
	defer func() {
		for _, idx := range indexes {
			idx.Keep()
		}
	}()
	data := map[pipeline.Rep]*repData{}
	var skipped []string
	for _, rep := range slices.Clone(reps) {
		d, files, err := prepareRep(ctx, v, opts.store, ds, rep, dimsOf[rep], idxDir)
		for dims, idx := range files {
			indexes[fmt.Sprintf("%s|%d", rep.Name(), dims)] = idx
		}
		if errors.Is(err, pipeline.ErrNotCached) {
			// -cached-only: drop this representation and every config using
			// it. Its files stay, with whatever vectors they have.
			skipped = append(skipped, err.Error())
			reps = slices.DeleteFunc(reps, func(r pipeline.Rep) bool { return r == rep })
			configs = slices.DeleteFunc(configs, func(c Config) bool { return c.Rep == rep && c.Dims > 0 })
			continue
		}
		if err != nil {
			return err
		}
		data[rep] = d
	}
	if len(configs) == 0 {
		return fmt.Errorf("%s: nothing embedded yet", ds.Name)
	}
	if opts.embedOnly {
		fmt.Fprintf(os.Stderr, "%s: variant files filled for %d representations\n", ds.Name, len(reps))
		return nil
	}

	// 2. Header: corpus, representations, embedding cost.
	kinds := ds.KindCounts()
	fmt.Fprintf(out, "\n## %s\n\n%d docs, %d queries (", ds.Name, len(ds.Docs), len(ds.Queries))
	first := true
	for _, k := range corpus.Kinds {
		if kinds[k] > 0 {
			if !first {
				fmt.Fprint(out, ", ")
			}
			fmt.Fprintf(out, "%d %s", kinds[k], k)
			first = false
		}
	}
	fmt.Fprint(out, ")\n\n| representation | texts | avg tokens/text | texts cut at window |\n|---|---|---|---|\n")
	for _, rep := range reps {
		d := data[rep]
		fmt.Fprintf(out, "| %s | %d | %.0f | %d |\n", rep.Name(), d.texts, d.avgTokens, d.cutDocs)
	}
	for _, s := range skipped {
		fmt.Fprintf(out, "\nSkipped (not embedded yet): %s\n", s)
	}
	if v.Embedded > 0 {
		fmt.Fprintf(out, "\nEmbedded this run: %d texts in %s (%.2f texts/s, %.0f tokens/s, %d workers × %d threads).\n",
			v.Embedded, v.EmbedDuration.Round(time.Second), float64(v.Embedded)/v.EmbedDuration.Seconds(),
			float64(v.EmbeddedTok)/v.EmbedDuration.Seconds(), v.Workers, v.Threads)
	}
	if opts.probe {
		if line, err := probeEmbedding(ctx, v, ds, reps[0]); err == nil {
			fmt.Fprintln(out, "\n"+line)
		} else {
			fmt.Fprintln(out, "\nprobe skipped:", err)
		}
	}

	// 3. Run every config.
	var results []result
	for _, c := range configs {
		key := fmt.Sprintf("%s|%d", c.Rep.Name(), c.Dims)
		if c.Dims == 0 {
			key = "keyword-only"
		}
		idx, ok := indexes[key]
		if !ok {
			// Only keyword-only rows get here: semantic files were made above.
			var err error
			idx, err = index.OpenOrCreate(ctx, filepath.Join(idxDir, "keyword.db"), index.Meta{Dataset: ds.Name}, ds.Docs, nil, queryRows(ds, nil))
			if err != nil {
				return err
			}
			indexes[key] = idx
		}
		r, err := runConfig(ctx, idx, ds, c, data[c.Rep])
		if err != nil {
			return fmt.Errorf("%s: %w", c.Name, err)
		}
		results = append(results, r)
	}
	writeReport(out, ds, results)
	if _, ok := data[baseRep]; ok && slices.ContainsFunc(configs, func(c Config) bool { return c.Group == "cutoff" }) {
		writeDistanceProfile(ctx, out, indexes[fmt.Sprintf("%s|768", baseRep.Name())], ds, data[baseRep])
	}
	return nil
}

// queryRows pairs each labelled query with the text embedded for it
// (inputs nil: a keyword-only file, nothing embedded).
func queryRows(ds *corpus.Dataset, inputs []vcache.Key) []index.QueryRow {
	rows := make([]index.QueryRow, len(ds.Queries))
	for i, q := range ds.Queries {
		rows[i] = index.QueryRow{Query: q}
		if inputs != nil {
			rows[i].Input, rows[i].Cut = inputs[i].Text, inputs[i].SeqLen
		}
	}
	return rows
}

// prepareRep builds the doc texts for rep, opens (or creates) its variant
// file for each width in dims, and fills them: first with every vector the
// store already knows, then by embedding the rest, batch by batch. It
// returns the files even when it fails with ErrNotCached, so the caller
// keeps them.
func prepareRep(ctx context.Context, v *pipeline.Vectors, st *fileStore, ds *corpus.Dataset, rep pipeline.Rep, dims []int, dir string) (*repData, map[int]*index.Index, error) {
	tok, err := v.Tokenizer(rep.Bundle)
	if err != nil {
		return nil, nil, err
	}
	var (
		texts   []string
		owner   []int // texts[i] belongs to ds.Docs[owner[i]]
		chunks  []index.ChunkRow
		tokens  int
		cutDocs int
	)
	for i, doc := range ds.Docs {
		for c, t := range pipeline.DocTexts(tok, rep, doc.Title, doc.Text) {
			n := tok.Count(t)
			tokens += min(n, rep.SeqLen)
			cut := 0
			if n > rep.SeqLen {
				cutDocs++
				cut = rep.SeqLen
			}
			texts = append(texts, t)
			owner = append(owner, i)
			chunks = append(chunks, index.ChunkRow{Doc: i, Chunk: c, Text: t, Cut: cut})
		}
	}
	queries := make([]string, len(ds.Queries))
	queryKeys := make([]vcache.Key, len(ds.Queries))
	for i, q := range ds.Queries {
		queries[i] = embed.QueryText(q.Text)
		if queryKeys[i], err = v.Key(rep.Bundle, rep.SeqLen, queries[i], "query"); err != nil {
			return nil, nil, err
		}
	}

	if err := st.load(ds.Name); err != nil {
		return nil, nil, err
	}
	files := map[int]*index.Index{}
	for _, d := range dims {
		m := index.Meta{Dataset: ds.Name, Rep: rep.Name(), Bundle: rep.Bundle, Dims: d}
		idx, err := index.OpenOrCreate(ctx, filepath.Join(dir, fmt.Sprintf("%s-%dd.db", sanitize(rep.Name()), d)), m, ds.Docs, chunks, queryRows(ds, queryKeys))
		if err != nil {
			return nil, files, err
		}
		files[d] = idx
		st.targets = append(st.targets, idx)
	}
	defer func() { st.targets = nil }()
	if err := st.fill(); err != nil {
		return nil, files, err
	}

	vecs, err := v.Get(ctx, rep.Bundle, rep.SeqLen, texts, "doc", ds.Name+" "+rep.Name())
	if err != nil {
		return nil, files, err
	}
	d := &repData{docVecs: make([][][]float32, len(ds.Docs)), texts: len(texts), cutDocs: cutDocs}
	if len(texts) > 0 {
		d.avgTokens = float64(tokens) / float64(len(texts))
	}
	for i, vec := range vecs {
		d.docVecs[owner[i]] = append(d.docVecs[owner[i]], vec)
	}
	if d.queryVecs, err = v.Get(ctx, rep.Bundle, rep.SeqLen, queries, "query", ds.Name+" queries"); err != nil {
		return nil, files, err
	}
	// Vectors found in the old cache reach the files here.
	if err := st.fill(); err != nil {
		return nil, files, err
	}
	for _, idx := range files {
		if n, err := idx.Missing(ctx); err != nil || n > 0 {
			return nil, files, fmt.Errorf("%s: %d rows still without a vector (%v)", idx.Path(), n, err)
		}
	}
	return d, files, nil
}

// runConfig answers every query under one config and scores it.
func runConfig(ctx context.Context, idx *index.Index, ds *corpus.Dataset, c Config, d *repData) (result, error) {
	r := result{cfg: c, byKind: map[string]metrics.Scores{}}
	perKind := map[string][]metrics.Scores{}
	var all []metrics.Scores
	var kept, lost, lostDen float64
	fuseOpts := c.Fusion
	fuseOpts.Limit = 10
	for qi, q := range ds.Queries {
		var qvec []float32
		if c.Dims > 0 {
			qvec = vcache.Truncate(d.queryVecs[qi], c.Dims)
		}
		start := time.Now()
		var sem, kw []index.Hit
		var err error
		if c.Dims > 0 {
			if sem, err = idx.Semantic(ctx, qvec, semanticDepth); err != nil {
				return r, err
			}
		}
		switch c.Keyword {
		case keywordBM25:
			kw, err = idx.BM25(ctx, q.Text, keywordDepth)
		case keywordBM25All:
			kw, err = idx.BM25All(ctx, q.Text, keywordDepth)
		case keywordILIKE:
			kw, err = idx.ILIKE(ctx, q.Text, index.ILIKEPerCollection)
		case keywordILIKEAll:
			kw, err = idx.ILIKE(ctx, q.Text, 0)
		}
		if err != nil {
			return r, err
		}
		ranked := fusion.Fuse(kw, sem, fuseOpts)
		r.latencies = append(r.latencies, time.Since(start))

		s := metrics.Score(ranked, q.Relevant)
		all = append(all, s)
		perKind[q.Kind] = append(perKind[q.Kind], s)

		if c.Fusion.MaxDistance > 0 {
			cutList := fusion.Cut(sem, c.Fusion.MaxDistance)
			kept += float64(len(cutList))
			for _, h := range sem[:min(10, len(sem))] {
				if slices.Contains(q.Relevant, h.DocID) {
					lostDen++
					if h.Distance > c.Fusion.MaxDistance {
						lost++
					}
				}
			}
		}
	}
	r.scores = metrics.Mean(all)
	for k, s := range perKind {
		r.byKind[k] = metrics.Mean(s)
	}
	if c.Fusion.MaxDistance > 0 {
		r.keptSemantic = kept / float64(len(ds.Queries))
		if lostDen > 0 {
			r.lostRelevant = lost / lostDen
		}
	}
	r.indexMB = float64(idx.SearchBytes(ctx)) / (1 << 20)
	return r, nil
}

// probeEmbedding times fresh embeds (no cache): doc throughput with the
// whole pool, then single query latency, which is what a search box waits
// for before the semantic half can answer.
func probeEmbedding(ctx context.Context, v *pipeline.Vectors, ds *corpus.Dataset, rep pipeline.Rep) (string, error) {
	tok, err := v.Tokenizer(rep.Bundle)
	if err != nil {
		return "", err
	}
	pool, err := v.Pool(ctx, rep.Bundle, rep.SeqLen)
	if err != nil {
		return "", err
	}
	var docs []string
	tokens := 0
	step := max(1, len(ds.Docs)/32)
	for i := 0; i < len(ds.Docs) && len(docs) < 32; i += step {
		t := pipeline.DocTexts(tok, rep, ds.Docs[i].Title, ds.Docs[i].Text)[0]
		docs = append(docs, t)
		tokens += min(tok.Count(t), rep.SeqLen)
	}
	// Warm each model once so compile/first-run cost is not counted.
	if _, err := pool.EmbedAll(ctx, docs[:min(len(docs), v.Workers)], nil); err != nil {
		return "", err
	}
	start := time.Now()
	if _, err := pool.EmbedAll(ctx, docs, nil); err != nil {
		return "", err
	}
	docTime := time.Since(start)
	var qlat []time.Duration
	for i := 0; i < len(ds.Queries) && i < 24; i++ {
		t0 := time.Now()
		if _, err := pool.Embed(ctx, embed.QueryText(ds.Queries[i*len(ds.Queries)/24].Text)); err != nil {
			return "", err
		}
		qlat = append(qlat, time.Since(t0))
	}
	return fmt.Sprintf("Embed probe (%s, fresh, %d workers × %d threads): docs %.2f/s (%.0f tokens/s, avg %d tokens); query embed p50 %s, p95 %s.",
		rep.Name(), v.Workers, v.Threads, float64(len(docs))/docTime.Seconds(), float64(tokens)/docTime.Seconds(), tokens/len(docs),
		metrics.Percentile(qlat, 50).Round(time.Millisecond), metrics.Percentile(qlat, 95).Round(time.Millisecond)), nil
}

func writeReport(out io.Writer, ds *corpus.Dataset, results []result) {
	kinds := ds.KindCounts()
	var kindCols []string
	if len(kinds) > 1 {
		for _, k := range corpus.Kinds {
			if kinds[k] > 0 {
				kindCols = append(kindCols, k)
			}
		}
	}
	group := ""
	for _, r := range results {
		if r.cfg.Group != group {
			group = r.cfg.Group
			fmt.Fprintf(out, "\n### %s\n\n| config | R@1 | R@5 | R@10 | MRR@10 | nDCG@10 |", group)
			for _, k := range kindCols {
				fmt.Fprintf(out, " nDCG %s |", k)
			}
			fmt.Fprint(out, " p50 ms | p95 ms | index MB |")
			if group == "cutoff" {
				fmt.Fprint(out, " sem hits kept | rel. lost |")
			}
			fmt.Fprint(out, "\n|---|---|---|---|---|---|")
			fmt.Fprint(out, strings.Repeat("---|", len(kindCols)+3))
			if group == "cutoff" {
				fmt.Fprint(out, "---|---|")
			}
			fmt.Fprintln(out)
		}
		s := r.scores
		// A "|" inside a cell would end it early in markdown.
		name := strings.ReplaceAll(r.cfg.Name, "|", `\|`)
		fmt.Fprintf(out, "| %s | %.3f | %.3f | %.3f | %.3f | **%.3f** |", name, s.Recall1, s.Recall5, s.Recall10, s.MRR10, s.NDCG10)
		for _, k := range kindCols {
			fmt.Fprintf(out, " %.3f |", r.byKind[k].NDCG10)
		}
		fmt.Fprintf(out, " %.1f | %.1f | %.1f |", ms(metrics.Percentile(r.latencies, 50)), ms(metrics.Percentile(r.latencies, 95)), r.indexMB)
		if group == "cutoff" {
			if r.cfg.Fusion.MaxDistance > 0 {
				fmt.Fprintf(out, " %.1f | %.1f%% |", r.keptSemantic, 100*r.lostRelevant)
			} else {
				fmt.Fprintf(out, " %d | 0%% |", semanticDepth)
			}
		}
		fmt.Fprintln(out)
	}
}

// writeDistanceProfile shows where relevant and non-relevant docs sit in
// cosine distance, which is what a cut-off threshold has to separate.
func writeDistanceProfile(ctx context.Context, out io.Writer, idx *index.Index, ds *corpus.Dataset, d *repData) {
	if idx == nil || d == nil {
		return
	}
	var rel, top1Irrel, irrel []float64
	for qi, q := range ds.Queries {
		hits, err := idx.Semantic(ctx, d.queryVecs[qi], 10)
		if err != nil {
			return
		}
		for i, h := range hits {
			if slices.Contains(q.Relevant, h.DocID) {
				rel = append(rel, h.Distance)
			} else {
				irrel = append(irrel, h.Distance)
				if i == 0 {
					top1Irrel = append(top1Irrel, h.Distance)
				}
			}
		}
	}
	p := func(v []float64, x float64) string {
		f := metrics.PercentileFloat(v, x)
		if math.IsNaN(f) {
			return "–"
		}
		return fmt.Sprintf("%.3f", f)
	}
	fmt.Fprintf(out, "\nCosine distance in the semantic top 10 (768d, baseline representation):\n\n")
	fmt.Fprintf(out, "| | n | p5 | p50 | p95 |\n|---|---|---|---|---|\n")
	fmt.Fprintf(out, "| relevant hits | %d | %s | %s | %s |\n", len(rel), p(rel, 5), p(rel, 50), p(rel, 95))
	fmt.Fprintf(out, "| non-relevant hits | %d | %s | %s | %s |\n", len(irrel), p(irrel, 5), p(irrel, 50), p(irrel, 95))
	fmt.Fprintf(out, "| non-relevant rank-1 hits | %d | %s | %s | %s |\n", len(top1Irrel), p(top1Irrel, 5), p(top1Irrel, 50), p(top1Irrel, 95))
}

func ms(d time.Duration) float64 { return float64(d.Microseconds()) / 1000 }

func sanitize(s string) string {
	return strings.Map(func(r rune) rune {
		if r == '/' || r == '@' || r == ' ' {
			return '-'
		}
		return r
	}, s)
}

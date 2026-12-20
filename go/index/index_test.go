package index

import (
	"context"
	"path/filepath"
	"testing"

	"github.com/liustack/sqlite"

	"github.com/tigawanna/local-rag-evals/go/corpus"
	"github.com/tigawanna/local-rag-evals/go/vcache"
)

func TestRetrievers(t *testing.T) {
	ctx := context.Background()
	docs := []corpus.Doc{
		{ID: "go", Collection: "job", Title: "Go engineer", Text: "Build APIs in Golang and SQLite"},
		{ID: "chef", Collection: "job", Title: "Pastry chef", Text: "Bake bread and cakes"},
		{ID: "res", Collection: "resume", Title: "Jane Doe", Text: "Senior Go developer, SQLite fan"},
	}
	vectors := []DocVectors{
		{{1, 0, 0}},
		{{0, 1, 0}, {0, 0.6, 0.8}}, // two chunks: the second is closer to z
		{{0.8, 0.6, 0}},
	}
	idx, err := Build(ctx, filepath.Join(t.TempDir(), "i.db"), docs, vectors)
	if err != nil {
		t.Fatal(err)
	}
	defer idx.Close()

	hits, err := idx.Semantic(ctx, []float32{0, 0, 1}, 2)
	if err != nil {
		t.Fatal(err)
	}
	if len(hits) != 2 || hits[0].DocID != "chef" || hits[0].Distance > 0.21 {
		t.Fatalf("semantic best chunk: %+v", hits)
	}

	bm, err := idx.BM25(ctx, "golang sqlite", 10)
	if err != nil {
		t.Fatal(err)
	}
	if len(bm) != 2 || bm[0].DocID != "go" {
		t.Fatalf("bm25: %+v", bm)
	}

	il, err := idx.ILIKE(ctx, "SQLite go", ILIKEPerCollection)
	if err != nil {
		t.Fatal(err)
	}
	if len(il) != 2 {
		t.Fatalf("ilike wants both Go docs, got %+v", il)
	}
	if il, _ := idx.ILIKE(ctx, "sqlite bread", 0); len(il) != 0 {
		t.Fatalf("ilike ANDs terms, got %+v", il)
	}
	if n := idx.SearchBytes(ctx); n <= 0 {
		t.Fatalf("search bytes %d", n)
	}
}

func TestFTSQueryQuotesWords(t *testing.T) {
	if got := FTSQuery(`C++ AND "rust"`); got != `"C"* OR "AND"* OR "rust"*` {
		t.Fatal(got)
	}
}

func unit768(axis int) []float32 {
	v := make([]float32, FullDims)
	v[axis] = 1
	return v
}

// TestVariantFileLifecycle: a file starts with texts and no vectors, is
// filled from full vectors, reopens unchanged when built from the same
// corpus, is rebuilt when the corpus changes, and is a plain SQLite file
// any runner can read.
func TestVariantFileLifecycle(t *testing.T) {
	ctx := context.Background()
	path := filepath.Join(t.TempDir(), "synthetic", "rep-256d.db")
	docs := []corpus.Doc{
		{ID: "a", Collection: "job", Title: "Go engineer", Text: "SQLite"},
		{ID: "b", Collection: "job", Title: "Chef", Text: "Bread"},
	}
	chunks := []ChunkRow{{Doc: 0, Chunk: 0, Text: "title: Go engineer | text: SQLite"}, {Doc: 1, Chunk: 0, Text: "title: Chef | text: Bread"}}
	queries := []QueryRow{{Query: corpus.Query{ID: "q1", Text: "go", Relevant: []string{"a"}, Kind: corpus.KindKeyword}, Input: "task: search result | query: go"}}
	m := Meta{Dataset: "synthetic", Rep: "270m/512/prompt/chunk-on", Bundle: "270m", Dims: 256}

	idx, err := OpenOrCreate(ctx, path, m, docs, chunks, queries)
	if err != nil {
		t.Fatal(err)
	}
	if n, _ := idx.Missing(ctx); n != 3 {
		t.Fatalf("new file: %d rows missing, want 3", n)
	}
	full := map[string][]float32{
		chunks[0].Text:   unit768(0),
		queries[0].Input: unit768(0),
	}
	lookup := func(k vcache.Key) []float32 { return full[k.Text] }
	if n, err := idx.Fill(ctx, lookup); err != nil || n != 2 {
		t.Fatalf("fill: %d, %v", n, err)
	}
	if n, _ := idx.Missing(ctx); n != 1 {
		t.Fatalf("after partial fill: %d missing, want 1", n)
	}
	if hits, err := idx.Semantic(ctx, vcache.Truncate(unit768(0), 256), 5); err != nil || len(hits) != 1 || hits[0].DocID != "a" {
		t.Fatalf("semantic skips rows without vectors: %+v, %v", hits, err)
	}
	idx.Keep()

	// Same corpus: the file and its vectors are kept.
	idx, err = OpenOrCreate(ctx, path, m, docs, chunks, queries)
	if err != nil {
		t.Fatal(err)
	}
	got := map[string]int{}
	idx.Vectors(ctx, func(k vcache.Key, v []float32) {
		if len(v) != FullDims || k.Bundle != "270m" {
			t.Errorf("vector %+v has %d dims", k, len(v))
		}
		got[k.Variant]++
	})
	if got["doc"] != 1 || got["query"] != 1 {
		t.Fatalf("reopened vectors: %v", got)
	}
	full[chunks[1].Text] = unit768(1)
	idx.Fill(ctx, lookup)
	if n, _ := idx.Missing(ctx); n != 0 {
		t.Fatalf("%d missing after full fill", n)
	}
	idx.Keep()

	// Read it as any other runner would: plain SQL.
	db, err := sqlite.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	var input, relevant, dims string
	var emb, emb768 []byte
	if err := db.QueryRow(`SELECT input, relevant, embedding, embedding_768 FROM queries`).Scan(&input, &relevant, &emb, &emb768); err != nil {
		t.Fatal(err)
	}
	if input != queries[0].Input || relevant != `["a"]` || len(emb) != 256*4 || len(emb768) != FullDims*4 {
		t.Fatalf("query row: %q %s %d %d", input, relevant, len(emb), len(emb768))
	}
	if err := db.QueryRow(`SELECT value FROM meta WHERE key = 'dims'`).Scan(&dims); err != nil || dims != "256" {
		t.Fatalf("meta dims %q, %v", dims, err)
	}
	db.Close()

	// Changed corpus: rebuilt, vectors gone.
	docs[1].Text = "Cakes"
	idx, err = OpenOrCreate(ctx, path, m, docs, chunks, queries)
	if err != nil {
		t.Fatal(err)
	}
	defer idx.Keep()
	if n, _ := idx.Missing(ctx); n != 3 {
		t.Fatalf("rebuilt file: %d missing, want 3", n)
	}

	// A keyword-only file has no chunks and needs no vectors.
	kw, err := OpenOrCreate(ctx, filepath.Join(t.TempDir(), "keyword.db"), Meta{Dataset: "synthetic"}, docs, nil, queries)
	if err != nil {
		t.Fatal(err)
	}
	defer kw.Close()
	if n, _ := kw.Missing(ctx); n != 0 {
		t.Fatalf("keyword file missing %d", n)
	}
}

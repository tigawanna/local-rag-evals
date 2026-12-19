package index

import (
	"context"
	"path/filepath"
	"testing"

	"github.com/tigawanna/local-rag-evals/go/corpus"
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
	if idx.VectorBytes <= 0 || idx.FTSBytes <= 0 {
		t.Fatalf("sizes %d %d", idx.VectorBytes, idx.FTSBytes)
	}
}

func TestFTSQueryQuotesWords(t *testing.T) {
	if got := FTSQuery(`C++ AND "rust"`); got != `"C"* OR "AND"* OR "rust"*` {
		t.Fatal(got)
	}
}

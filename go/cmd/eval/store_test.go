package main

import (
	"context"
	"path/filepath"
	"testing"

	"github.com/tigawanna/local-rag-evals/go/corpus"
	"github.com/tigawanna/local-rag-evals/go/index"
	"github.com/tigawanna/local-rag-evals/go/vcache"
)

// TestFileStoreCarriesVectorsOver: vectors come from the old cache the first
// time, land in the variant file, and a second store (a later run, old cache
// deleted) finds them in the files alone.
func TestFileStoreCarriesVectorsOver(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	root := filepath.Join(dir, "index")
	legacyPath := filepath.Join(dir, "vectors.db")

	key := vcache.Key{Text: "title: A | text: x", Bundle: "270m", Variant: "doc"}
	qkey := vcache.Key{Text: "task: search result | query: a", Bundle: "270m", Variant: "query"}
	vec := make([]float32, index.FullDims)
	vec[3] = 1
	legacy, err := vcache.Open(legacyPath)
	if err != nil {
		t.Fatal(err)
	}
	legacy.PutMany([]vcache.Key{key, qkey}, [][]float32{vec, vec})
	legacy.Close()

	ds := &corpus.Dataset{Name: "synthetic", Docs: []corpus.Doc{{ID: "a", Title: "A", Text: "x"}},
		Queries: []corpus.Query{{ID: "q", Text: "a", Relevant: []string{"a"}, Kind: corpus.KindKeyword}}}
	build := func(st *fileStore) *index.Index {
		idx, err := index.OpenOrCreate(ctx, filepath.Join(root, "synthetic", "r-256d.db"),
			index.Meta{Dataset: "synthetic", Rep: "r", Bundle: "270m", Dims: 256}, ds.Docs,
			[]index.ChunkRow{{Doc: 0, Text: key.Text}}, queryRows(ds, []vcache.Key{qkey}))
		if err != nil {
			t.Fatal(err)
		}
		return idx
	}

	st, err := newFileStore(ctx, root, legacyPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := st.load("synthetic"); err != nil {
		t.Fatal(err)
	}
	idx := build(st)
	st.targets = []*index.Index{idx}
	found, err := st.GetMany([]vcache.Key{key, qkey})
	if err != nil || len(found) != 2 {
		t.Fatalf("legacy lookup: %d found, %v", len(found), err)
	}
	if err := st.fill(); err != nil {
		t.Fatal(err)
	}
	if n, _ := idx.Missing(ctx); n != 0 {
		t.Fatalf("%d rows missing after fill", n)
	}
	idx.Keep()
	st.Close()

	// Later run, no old cache: the vectors come from the file.
	st2, err := newFileStore(ctx, root, filepath.Join(dir, "deleted.db"))
	if err != nil {
		t.Fatal(err)
	}
	defer st2.Close()
	if err := st2.load("synthetic@1000"); err != nil { // a scale run reuses its base set's files
		t.Fatal(err)
	}
	found, _ = st2.GetMany([]vcache.Key{key, qkey})
	if len(found) != 2 || found[0][3] != 1 {
		t.Fatalf("vectors from files: %v", found)
	}
}

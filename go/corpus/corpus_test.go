package corpus

import (
	"path/filepath"
	"testing"
)

func TestRoundTripAndPad(t *testing.T) {
	dir := t.TempDir()
	docs := []Doc{{ID: "a", Collection: "job", Title: "Go dev", Text: "Nairobi"}, {ID: "b", Title: "Chef", Text: "kitchen"}}
	queries := []Query{{ID: "q1", Text: "golang", Relevant: []string{"a"}, Kind: KindKeyword}}
	if err := WriteJSONL(filepath.Join(dir, "docs.jsonl"), docs); err != nil {
		t.Fatal(err)
	}
	if err := WriteJSONL(filepath.Join(dir, "queries.jsonl"), queries); err != nil {
		t.Fatal(err)
	}
	ds, err := Load(dir)
	if err != nil {
		t.Fatal(err)
	}
	if err := ds.Validate(); err != nil {
		t.Fatal(err)
	}
	if len(ds.Docs) != 2 || ds.Docs[0].Title != "Go dev" || ds.Queries[0].Relevant[0] != "a" {
		t.Fatalf("round trip lost data: %+v", ds)
	}
	padded, err := ds.Pad([]Doc{{ID: "x"}, {ID: "y"}, {ID: "z"}}, 4)
	if err != nil {
		t.Fatal(err)
	}
	if len(padded.Docs) != 4 || padded.Docs[3].ID != "y" || len(padded.Queries) != 1 {
		t.Fatalf("pad: %+v", padded.Docs)
	}
	if _, err := ds.Pad(nil, 10); err == nil {
		t.Fatal("want an error when distractors run out")
	}
	ds.Queries[0].Relevant = []string{"missing"}
	if ds.Validate() == nil {
		t.Fatal("want a validation error for a missing relevant doc")
	}
}

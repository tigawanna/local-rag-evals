// Package corpus reads and writes the eval data as JSONL, a format a later
// TypeScript/WASM runner can read unchanged:
//
//	docs.jsonl     {"id","collection","title","text"}          one per line
//	queries.jsonl  {"id","text","relevant":[doc ids],"kind"}   one per line
//
// A dataset is a folder holding both files. Distractor docs (unlabelled
// padding for scale runs) live in their own docs file and are appended.
package corpus

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
)

// Doc is one searchable row.
type Doc struct {
	ID         string `json:"id"`
	Collection string `json:"collection"`
	Title      string `json:"title"`
	Text       string `json:"text"`
}

// Query kinds: how the query relates to the text of its relevant docs.
const (
	KindExactName  = "exact-name" // the doc's name or title, as typed
	KindKeyword    = "keyword"    // a few distinctive words that appear in the doc
	KindParaphrase = "paraphrase" // the same meaning in other words
	KindVague      = "vague"      // a loose description of what you want
)

// Kinds lists the kinds in report order.
var Kinds = []string{KindExactName, KindKeyword, KindParaphrase, KindVague}

// Query is one labelled search.
type Query struct {
	ID       string   `json:"id"`
	Text     string   `json:"text"`
	Relevant []string `json:"relevant"`
	Kind     string   `json:"kind"`
}

// Dataset is a corpus plus its labelled queries.
type Dataset struct {
	Name    string
	Docs    []Doc
	Queries []Query
}

// Load reads dir/docs.jsonl and dir/queries.jsonl.
func Load(dir string) (*Dataset, error) {
	docs, err := ReadJSONL[Doc](filepath.Join(dir, "docs.jsonl"))
	if err != nil {
		return nil, err
	}
	queries, err := ReadJSONL[Query](filepath.Join(dir, "queries.jsonl"))
	if err != nil {
		return nil, err
	}
	return &Dataset{Name: filepath.Base(dir), Docs: docs, Queries: queries}, nil
}

// Pad returns a copy of d whose corpus is topped up to size docs with
// distractors (taken in order). Labelled queries stay the same, so any change
// in quality comes from the extra noise alone.
func (d *Dataset) Pad(distractors []Doc, size int) (*Dataset, error) {
	if size <= len(d.Docs) {
		return d, nil
	}
	need := size - len(d.Docs)
	if need > len(distractors) {
		return nil, fmt.Errorf("corpus: need %d distractors, have %d", need, len(distractors))
	}
	docs := make([]Doc, 0, size)
	docs = append(docs, d.Docs...)
	docs = append(docs, distractors[:need]...)
	return &Dataset{Name: fmt.Sprintf("%s@%d", d.Name, size), Docs: docs, Queries: d.Queries}, nil
}

// Validate checks every relevant id exists and ids are unique.
func (d *Dataset) Validate() error {
	seen := make(map[string]bool, len(d.Docs))
	for _, doc := range d.Docs {
		if seen[doc.ID] {
			return fmt.Errorf("corpus %s: duplicate doc id %q", d.Name, doc.ID)
		}
		seen[doc.ID] = true
	}
	for _, q := range d.Queries {
		if len(q.Relevant) == 0 {
			return fmt.Errorf("corpus %s: query %s has no relevant docs", d.Name, q.ID)
		}
		for _, id := range q.Relevant {
			if !seen[id] {
				return fmt.Errorf("corpus %s: query %s points at missing doc %q", d.Name, q.ID, id)
			}
		}
	}
	return nil
}

// KindCounts is how many queries of each kind the dataset has.
func (d *Dataset) KindCounts() map[string]int {
	out := map[string]int{}
	for _, q := range d.Queries {
		out[q.Kind]++
	}
	return out
}

// ReadJSONL decodes one T per line. A generic function: [T any] lets the
// caller pick the row type, ReadJSONL[Doc](path).
func ReadJSONL[T any](path string) ([]T, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	return DecodeJSONL[T](f)
}

// DecodeJSONL is ReadJSONL over any reader.
func DecodeJSONL[T any](r io.Reader) ([]T, error) {
	var out []T
	scanner := bufio.NewScanner(r)
	scanner.Buffer(make([]byte, 1<<20), 64<<20) // READMEs can be long lines
	line := 0
	for scanner.Scan() {
		line++
		if len(scanner.Bytes()) == 0 {
			continue
		}
		var v T
		if err := json.Unmarshal(scanner.Bytes(), &v); err != nil {
			return nil, fmt.Errorf("line %d: %w", line, err)
		}
		out = append(out, v)
	}
	return out, scanner.Err()
}

// WriteJSONL writes rows one JSON object per line, via a temp file + rename
// so a crashed generator never leaves half a file.
func WriteJSONL[T any](path string, rows []T) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(filepath.Dir(path), filepath.Base(path)+".*.tmp")
	if err != nil {
		return err
	}
	w := bufio.NewWriter(tmp)
	enc := json.NewEncoder(w)
	enc.SetEscapeHTML(false)
	for _, row := range rows {
		if err := enc.Encode(row); err != nil {
			tmp.Close()
			os.Remove(tmp.Name())
			return err
		}
	}
	if err := w.Flush(); err != nil {
		tmp.Close()
		os.Remove(tmp.Name())
		return err
	}
	if err := tmp.Close(); err != nil {
		os.Remove(tmp.Name())
		return err
	}
	// CreateTemp makes 0600 files; data files are meant to be shared.
	if err := os.Chmod(tmp.Name(), 0o644); err != nil {
		return err
	}
	return os.Rename(tmp.Name(), path)
}

// SortedKeys returns a map's keys in order (reports want stable output).
func SortedKeys[V any](m map[string]V) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return keys
}

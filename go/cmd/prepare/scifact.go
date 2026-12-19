package main

import (
	"archive/zip"
	"bufio"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"

	"github.com/tigawanna/local-rag-evals/go/corpus"
)

// sciFactURL is BEIR's own mirror of the dataset (5,183 abstracts, 300 test
// claims). MTEB's SciFact retrieval task scores the same test split.
const sciFactURL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"

func prepareSciFact(dataDir string) error {
	rawDir := filepath.Join(dataDir, "raw", "scifact")
	zipPath := filepath.Join(rawDir, "scifact.zip")
	if err := download(sciFactURL, zipPath); err != nil {
		return err
	}
	zr, err := zip.OpenReader(zipPath)
	if err != nil {
		return err
	}
	defer zr.Close()
	files := map[string]*zip.File{}
	for _, f := range zr.File {
		files[f.Name] = f
	}

	type beirDoc struct {
		ID    string `json:"_id"`
		Title string `json:"title"`
		Text  string `json:"text"`
	}
	type beirQuery struct {
		ID   string `json:"_id"`
		Text string `json:"text"`
	}
	rawDocs, err := readZipJSONL[beirDoc](files["scifact/corpus.jsonl"])
	if err != nil {
		return fmt.Errorf("corpus: %w", err)
	}
	rawQueries, err := readZipJSONL[beirQuery](files["scifact/queries.jsonl"])
	if err != nil {
		return fmt.Errorf("queries: %w", err)
	}
	qrels, err := readQrels(files["scifact/qrels/test.tsv"])
	if err != nil {
		return fmt.Errorf("qrels: %w", err)
	}

	docs := make([]corpus.Doc, 0, len(rawDocs))
	for _, d := range rawDocs {
		docs = append(docs, corpus.Doc{ID: d.ID, Collection: "abstract", Title: d.Title, Text: d.Text})
	}
	var queries []corpus.Query
	for _, q := range rawQueries {
		rel := qrels[q.ID]
		if len(rel) == 0 {
			continue // train/dev claim
		}
		// SciFact claims restate a finding in their own words.
		queries = append(queries, corpus.Query{ID: q.ID, Text: q.Text, Relevant: rel, Kind: corpus.KindParaphrase})
	}
	out := filepath.Join(dataDir, "scifact")
	if err := corpus.WriteJSONL(filepath.Join(out, "docs.jsonl"), docs); err != nil {
		return err
	}
	if err := corpus.WriteJSONL(filepath.Join(out, "queries.jsonl"), queries); err != nil {
		return err
	}
	fmt.Printf("scifact: %d docs, %d test queries\n", len(docs), len(queries))
	return nil
}

func readZipJSONL[T any](f *zip.File) ([]T, error) {
	if f == nil {
		return nil, fmt.Errorf("missing from archive")
	}
	r, err := f.Open()
	if err != nil {
		return nil, err
	}
	defer r.Close()
	return corpus.DecodeJSONL[T](r)
}

// readQrels reads BEIR's "query-id<TAB>corpus-id<TAB>score" file (with a
// header line); score > 0 means relevant.
func readQrels(f *zip.File) (map[string][]string, error) {
	if f == nil {
		return nil, fmt.Errorf("missing from archive")
	}
	r, err := f.Open()
	if err != nil {
		return nil, err
	}
	defer r.Close()
	out := map[string][]string{}
	s := bufio.NewScanner(r)
	first := true
	for s.Scan() {
		if first {
			first = false
			continue
		}
		parts := strings.Split(s.Text(), "\t")
		if len(parts) != 3 || parts[2] == "0" {
			continue
		}
		out[parts[0]] = append(out[parts[0]], parts[1])
	}
	return out, s.Err()
}

// download fetches url to path unless it is already there.
func download(url, path string) error {
	if info, err := os.Stat(path); err == nil && info.Size() > 0 {
		return nil
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	resp, err := http.Get(url)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("GET %s: %s", url, resp.Status)
	}
	tmp, err := os.CreateTemp(filepath.Dir(path), filepath.Base(path)+".*.part")
	if err != nil {
		return err
	}
	if _, err := io.Copy(tmp, resp.Body); err != nil {
		tmp.Close()
		os.Remove(tmp.Name())
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	return os.Rename(tmp.Name(), path)
}

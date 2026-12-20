// Package index is the eval's storage and search side: one SQLite file per
// variant (dataset × document representation × vector width), kept on disk
// and shared by every runner. A file holds everything needed to embed,
// search and score that variant:
//
//   - docs, and docs_fts over them (FTS5);
//   - chunks: the exact text embedded for each piece of a doc, the length it
//     was cut at, the model's full 768-d vector (embedding_768) and the
//     vector at the file's width (embedding, what search reads);
//   - queries: the labelled queries, the text embedded for each (query
//     prompt applied) and their two vectors;
//   - meta: dataset, rep, bundle, dims, fingerprint.
//
// Vectors start NULL and are filled as they are embedded (by Go, or any
// runner that can embed), so an interrupted run resumes, and a vector is
// computed once: other widths of the same representation are prefixes of
// embedding_768.
//
// The three retrievers are the ones the apps use or might use:
//
//   - Semantic: brute-force vec_distance_cosine over every chunk vector,
//     best chunk per doc, top-k in a CTE, query vector bound as a blob.
//     This is Tangerine's SearchRepos query.
//   - BM25: an FTS5 table over title and text ranked by bm25(), each query
//     word a quoted prefix term joined with OR. Tangerine's SearchReposText.
//   - ILIKE: CraVfted's keyword search. Every whitespace-separated term must
//     appear (case-insensitive substring) in some field, at most 8 hits per
//     collection, in id order: no relevance ranking at all.
package index

import (
	"context"
	"crypto/sha256"
	"database/sql"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"hash/fnv"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"unicode"

	"github.com/liustack/sqlite"
	"github.com/liustack/sqlite/ext/vec"

	"github.com/tigawanna/local-rag-evals/go/corpus"
	"github.com/tigawanna/local-rag-evals/go/vcache"
)

// FullDims is the width of the model output stored in embedding_768.
const FullDims = 768

// Hit is one ranked result. Distance is cosine distance (0 identical, 2
// opposite) for semantic hits and 0 for keyword hits.
type Hit struct {
	DocID    string
	Distance float64
}

// Meta names what a file holds. Dims 0 is a keyword-only file (no chunks,
// no vectors).
type Meta struct {
	Dataset string
	Rep     string // document representation, pipeline.Rep.Name()
	Bundle  string // model bundle that embeds it, e.g. "270m"
	Dims    int
	// Fingerprint is a hash of the docs, chunk texts and queries: a file
	// whose fingerprint differs from the corpus it is opened for is rebuilt.
	Fingerprint string
}

// ChunkRow is one embedded piece of a doc.
type ChunkRow struct {
	Doc   int    // index into the docs slice
	Chunk int    // position within the doc
	Text  string // exact model input
	Cut   int    // sequence length the text was cut at; 0 if it fit whole
}

// QueryRow is a labelled query and the text embedded for it.
type QueryRow struct {
	corpus.Query
	Input string // exact model input (query prompt applied); "" in keyword-only files
	Cut   int
}

// Index is one open variant file.
type Index struct {
	db   *sql.DB
	path string
	meta Meta
}

// DocVectors are the chunk vectors of one doc (already at the run's dims).
type DocVectors [][]float32

var schema = []string{
	`PRAGMA synchronous=NORMAL`,
	// ord is a hash of the id: CraVfted orders keyword hits by id, which
	// is unrelated to relevance; insertion order here is not (labelled
	// docs come before distractors), so ordering by it would flatter ILIKE.
	`CREATE TABLE docs (rowid INTEGER PRIMARY KEY, id TEXT NOT NULL, collection TEXT NOT NULL, title TEXT NOT NULL, text TEXT NOT NULL, ord INTEGER NOT NULL)`,
	`CREATE TABLE chunks (rowid INTEGER PRIMARY KEY, doc INTEGER NOT NULL, chunk INTEGER NOT NULL, text TEXT NOT NULL, cut INTEGER NOT NULL, embedding BLOB, embedding_768 BLOB)`,
	`CREATE TABLE queries (rowid INTEGER PRIMARY KEY, id TEXT NOT NULL, text TEXT NOT NULL, kind TEXT NOT NULL, relevant TEXT NOT NULL, input TEXT NOT NULL, cut INTEGER NOT NULL, embedding BLOB, embedding_768 BLOB)`,
	`CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)`,
}

var ftsSchema = []string{
	`CREATE VIRTUAL TABLE docs_fts USING fts5(title, text, content='docs', content_rowid='rowid', tokenize='unicode61 remove_diacritics 2')`,
	`INSERT INTO docs_fts(docs_fts) VALUES ('rebuild')`,
}

// Fingerprint hashes everything a variant file is built from except its
// vectors.
func Fingerprint(m Meta, docs []corpus.Doc, chunks []ChunkRow, queries []QueryRow) string {
	h := sha256.New()
	enc := json.NewEncoder(h)
	enc.Encode([]any{m.Dataset, m.Rep, m.Bundle, m.Dims})
	enc.Encode(docs)
	enc.Encode(chunks)
	enc.Encode(queries)
	return hex.EncodeToString(h.Sum(nil)[:16])
}

// OpenOrCreate opens the variant file at path if it was built from exactly
// these docs, chunks and queries (keeping every vector already in it), and
// otherwise writes a fresh one with no vectors.
func OpenOrCreate(ctx context.Context, path string, m Meta, docs []corpus.Doc, chunks []ChunkRow, queries []QueryRow) (*Index, error) {
	m.Fingerprint = Fingerprint(m, docs, chunks, queries)
	if idx, err := Open(ctx, path); err == nil {
		if idx.meta == m {
			return idx, nil
		}
		idx.Keep()
	}
	return Create(ctx, path, m, docs, chunks, queries)
}

// Create writes a fresh variant file at path (replacing any file there):
// docs, FTS, chunk and query rows, meta. Vectors are NULL until Fill.
func Create(ctx context.Context, path string, m Meta, docs []corpus.Doc, chunks []ChunkRow, queries []QueryRow) (*Index, error) {
	if m.Fingerprint == "" {
		m.Fingerprint = Fingerprint(m, docs, chunks, queries)
	}
	for _, suffix := range []string{"", "-journal", "-wal", "-shm"} {
		os.Remove(path + suffix)
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return nil, err
	}
	db, err := sqlite.Open(path, vec.Option())
	if err != nil {
		return nil, err
	}
	db.SetMaxOpenConns(1)
	idx := &Index{db: db, path: path, meta: m}
	if err := idx.create(ctx, docs, chunks, queries); err != nil {
		db.Close()
		os.Remove(path)
		return nil, err
	}
	return idx, nil
}

func (idx *Index) create(ctx context.Context, docs []corpus.Doc, chunks []ChunkRow, queries []QueryRow) error {
	for _, s := range schema {
		if _, err := idx.db.ExecContext(ctx, s); err != nil {
			return fmt.Errorf("index: %s: %w", s, err)
		}
	}
	tx, err := idx.db.BeginTx(ctx, nil)
	if err != nil {
		return err
	}
	defer tx.Rollback()
	for i, d := range docs {
		h := fnv.New64a()
		h.Write([]byte(d.ID))
		// int64(...>>1): SQLite integers are signed, keep it positive.
		if _, err := tx.ExecContext(ctx, `INSERT INTO docs(rowid, id, collection, title, text, ord) VALUES (?, ?, ?, ?, ?, ?)`,
			i+1, d.ID, d.Collection, d.Title, d.Text, int64(h.Sum64()>>1)); err != nil {
			return err
		}
	}
	for _, c := range chunks {
		if _, err := tx.ExecContext(ctx, `INSERT INTO chunks(doc, chunk, text, cut) VALUES (?, ?, ?, ?)`, c.Doc+1, c.Chunk, c.Text, c.Cut); err != nil {
			return err
		}
	}
	for i, q := range queries {
		relevant, _ := json.Marshal(q.Relevant)
		if _, err := tx.ExecContext(ctx, `INSERT INTO queries(rowid, id, text, kind, relevant, input, cut) VALUES (?, ?, ?, ?, ?, ?, ?)`,
			i+1, q.ID, q.Text, q.Kind, string(relevant), q.Input, q.Cut); err != nil {
			return err
		}
	}
	m := idx.meta
	for k, v := range map[string]string{"dataset": m.Dataset, "rep": m.Rep, "bundle": m.Bundle, "dims": strconv.Itoa(m.Dims), "fingerprint": m.Fingerprint} {
		if _, err := tx.ExecContext(ctx, `INSERT INTO meta(key, value) VALUES (?, ?)`, k, v); err != nil {
			return err
		}
	}
	if err := tx.Commit(); err != nil {
		return err
	}
	before := idx.fileSize(ctx)
	for _, s := range ftsSchema {
		if _, err := idx.db.ExecContext(ctx, s); err != nil {
			return fmt.Errorf("index: %s: %w", s, err)
		}
	}
	_, err = idx.db.ExecContext(ctx, `INSERT INTO meta(key, value) VALUES ('fts_bytes', ?)`, strconv.FormatInt(idx.fileSize(ctx)-before, 10))
	return err
}

// Open opens an existing variant file. A file in an older layout fails to
// open, so OpenOrCreate rebuilds it.
func Open(ctx context.Context, path string) (*Index, error) {
	if _, err := os.Stat(path); err != nil {
		return nil, err
	}
	db, err := sqlite.Open(path, vec.Option())
	if err != nil {
		return nil, err
	}
	db.SetMaxOpenConns(1)
	idx := &Index{db: db, path: path}
	rows, err := db.QueryContext(ctx, `SELECT key, value FROM meta`)
	if err != nil {
		db.Close()
		return nil, err
	}
	for rows.Next() {
		var k, v string
		if err := rows.Scan(&k, &v); err != nil {
			rows.Close()
			db.Close()
			return nil, err
		}
		switch k {
		case "dataset":
			idx.meta.Dataset = v
		case "rep":
			idx.meta.Rep = v
		case "bundle":
			idx.meta.Bundle = v
		case "dims":
			idx.meta.Dims, _ = strconv.Atoi(v)
		case "fingerprint":
			idx.meta.Fingerprint = v
		}
	}
	rows.Close()
	if idx.meta.Fingerprint == "" {
		db.Close()
		return nil, errors.New("index: " + path + ": no fingerprint (older layout)")
	}
	return idx, nil
}

// Build is a shortcut for tests and small tools: a file whose vectors are
// given directly (vectors[i] belongs to docs[i], already at the run's
// dims; nil for keyword-only). It has no query rows.
func Build(ctx context.Context, path string, docs []corpus.Doc, vectors []DocVectors) (*Index, error) {
	var chunks []ChunkRow
	var flat [][]float32
	dims := 0
	for i := range vectors {
		for c, v := range vectors[i] {
			chunks = append(chunks, ChunkRow{Doc: i, Chunk: c})
			flat = append(flat, v)
			dims = len(v)
		}
	}
	idx, err := Create(ctx, path, Meta{Dims: dims}, docs, chunks, nil)
	if err != nil {
		return nil, err
	}
	tx, err := idx.db.BeginTx(ctx, nil)
	if err != nil {
		idx.Close()
		return nil, err
	}
	for i, v := range flat {
		blob := vcache.Encode(v)
		if _, err := tx.ExecContext(ctx, `UPDATE chunks SET embedding = ?, embedding_768 = ? WHERE rowid = ?`, blob, blob, i+1); err != nil {
			tx.Rollback()
			idx.Close()
			return nil, err
		}
	}
	if err := tx.Commit(); err != nil {
		idx.Close()
		return nil, err
	}
	return idx, nil
}

// Meta returns what the file holds.
func (idx *Index) Meta() Meta { return idx.meta }

// Path is the file's location.
func (idx *Index) Path() string { return idx.path }

// Close closes and deletes the database file.
func (idx *Index) Close() error {
	err := idx.db.Close()
	os.Remove(idx.path)
	return err
}

// Keep closes the database and leaves the file in place.
func (idx *Index) Keep() error { return idx.db.Close() }

// Vectors calls fn with every full vector already in the file, keyed as the
// model input it came from, so other files can reuse it.
func (idx *Index) Vectors(ctx context.Context, fn func(vcache.Key, []float32)) error {
	for _, t := range []struct{ table, variant string }{{"chunks", "doc"}, {"queries", "query"}} {
		rows, err := idx.db.QueryContext(ctx, `SELECT `+inputCol(t.table)+`, cut, embedding_768 FROM `+t.table+` WHERE embedding_768 IS NOT NULL`)
		if err != nil {
			return err
		}
		for rows.Next() {
			var text string
			var cut int
			var blob []byte
			if err := rows.Scan(&text, &cut, &blob); err != nil {
				rows.Close()
				return err
			}
			fn(vcache.Key{Text: text, Bundle: idx.meta.Bundle, SeqLen: cut, Variant: t.variant}, vcache.Decode(blob))
		}
		rows.Close()
		if err := rows.Err(); err != nil {
			return err
		}
	}
	return nil
}

// inputCol is the column holding the exact model input of a table.
func inputCol(table string) string {
	if table == "queries" {
		return "input"
	}
	return "text"
}

// Fill sets the vectors of every row that has none and whose full vector
// lookup knows (nil = unknown): embedding_768 as given, embedding cut to the
// file's dims. It returns how many rows it filled.
func (idx *Index) Fill(ctx context.Context, lookup func(vcache.Key) []float32) (int, error) {
	if idx.meta.Dims == 0 {
		return 0, nil
	}
	tx, err := idx.db.BeginTx(ctx, nil)
	if err != nil {
		return 0, err
	}
	defer tx.Rollback()
	filled := 0
	for _, t := range []struct{ table, variant string }{{"chunks", "doc"}, {"queries", "query"}} {
		rows, err := tx.QueryContext(ctx, `SELECT rowid, `+inputCol(t.table)+`, cut FROM `+t.table+` WHERE embedding_768 IS NULL`)
		if err != nil {
			return 0, err
		}
		type update struct {
			rowid int64
			full  []float32
		}
		var updates []update
		for rows.Next() {
			var rowid int64
			var text string
			var cut int
			if err := rows.Scan(&rowid, &text, &cut); err != nil {
				rows.Close()
				return 0, err
			}
			if v := lookup(vcache.Key{Text: text, Bundle: idx.meta.Bundle, SeqLen: cut, Variant: t.variant}); v != nil {
				updates = append(updates, update{rowid, v})
			}
		}
		rows.Close()
		for _, u := range updates {
			if len(u.full) != FullDims {
				return 0, fmt.Errorf("index: %s row %d: vector has %d dims, want %d", t.table, u.rowid, len(u.full), FullDims)
			}
			if _, err := tx.ExecContext(ctx, `UPDATE `+t.table+` SET embedding_768 = ?, embedding = ? WHERE rowid = ?`,
				vcache.Encode(u.full), vcache.Encode(vcache.Truncate(u.full, idx.meta.Dims)), u.rowid); err != nil {
				return 0, err
			}
		}
		filled += len(updates)
	}
	return filled, tx.Commit()
}

// Missing counts chunk and query rows that have no vector yet.
func (idx *Index) Missing(ctx context.Context) (int, error) {
	if idx.meta.Dims == 0 {
		return 0, nil
	}
	var n int
	err := idx.db.QueryRowContext(ctx, `SELECT (SELECT count(*) FROM chunks WHERE embedding_768 IS NULL) + (SELECT count(*) FROM queries WHERE embedding_768 IS NULL)`).Scan(&n)
	return n, err
}

// fileSize is page_count × page_size: the database's own size, independent
// of the journal or of filesystem block rounding.
func (idx *Index) fileSize(ctx context.Context) int64 {
	var pages, size int64
	idx.db.QueryRowContext(ctx, `PRAGMA page_count`).Scan(&pages)
	idx.db.QueryRowContext(ctx, `PRAGMA page_size`).Scan(&size)
	return pages * size
}

// SearchBytes estimates what an app stores to search this variant: the doc
// rows, the vectors at the file's width and the FTS index. The eval's own
// extras (chunk texts, full vectors, queries) are left out.
func (idx *Index) SearchBytes(ctx context.Context) int64 {
	var docs, vecs, fts int64
	idx.db.QueryRowContext(ctx, `SELECT coalesce(sum(length(id) + length(collection) + length(title) + length(text) + 8), 0) FROM docs`).Scan(&docs)
	idx.db.QueryRowContext(ctx, `SELECT coalesce(sum(length(embedding)), 0) FROM chunks`).Scan(&vecs)
	idx.db.QueryRowContext(ctx, `SELECT coalesce(CAST(value AS INTEGER), 0) FROM meta WHERE key = 'fts_bytes'`).Scan(&fts)
	return docs + vecs + fts
}

// semanticSQL ranks docs by their best chunk: min() over a doc's chunks,
// then the top k in the CTE so only k rows are joined back to docs.
const semanticSQL = `
WITH nearest AS (
	SELECT doc, min(vec_distance_cosine(embedding, CAST(? AS BLOB))) AS distance
	FROM chunks
	WHERE embedding IS NOT NULL
	GROUP BY doc
	ORDER BY distance
	LIMIT ?
)
SELECT d.id, n.distance FROM nearest n JOIN docs d ON d.rowid = n.doc ORDER BY n.distance`

// Semantic returns the k docs nearest to query (a unit vector at the
// index's dims).
func (idx *Index) Semantic(ctx context.Context, query []float32, k int) ([]Hit, error) {
	if idx.meta.Dims != 0 && len(query) != idx.meta.Dims {
		return nil, fmt.Errorf("index: query has %d dims, index %d", len(query), idx.meta.Dims)
	}
	rows, err := idx.db.QueryContext(ctx, semanticSQL, vcache.Encode(query), k)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []Hit
	for rows.Next() {
		var h Hit
		if err := rows.Scan(&h.DocID, &h.Distance); err != nil {
			return nil, err
		}
		out = append(out, h)
	}
	return out, rows.Err()
}

// bm25SQL weights a title match 10× a body match, like Tangerine weights a
// repo name over its README.
const bm25SQL = `
SELECT d.id FROM docs_fts JOIN docs d ON d.rowid = docs_fts.rowid
WHERE docs_fts MATCH ?
ORDER BY bm25(docs_fts, 10.0, 1.0), d.ord
LIMIT ?`

// BM25 is FTS5 keyword search.
func (idx *Index) BM25(ctx context.Context, query string, k int) ([]Hit, error) {
	return idx.bm25(ctx, FTSQuery(query), k)
}

// BM25All is BM25 where every word must match (prefix terms joined by AND),
// so a sentence-style query usually finds nothing instead of loose partial
// matches. Precise on names and keywords, silent otherwise: the property
// that makes it safe to fuse with semantic hits.
func (idx *Index) BM25All(ctx context.Context, query string, k int) ([]Hit, error) {
	return idx.bm25(ctx, strings.ReplaceAll(FTSQuery(query), " OR ", " AND "), k)
}

func (idx *Index) bm25(ctx context.Context, match string, k int) ([]Hit, error) {
	if match == "" {
		return nil, nil
	}
	rows, err := idx.db.QueryContext(ctx, bm25SQL, match, k)
	if err != nil {
		return nil, err
	}
	return scanIDs(rows)
}

// FTSQuery turns free text into an FTS5 expression: every word a quoted
// prefix term, joined with OR (Tangerine's ftsQuery).
func FTSQuery(text string) string {
	words := strings.FieldsFunc(text, func(r rune) bool {
		return !unicode.IsLetter(r) && !unicode.IsDigit(r)
	})
	terms := make([]string, 0, len(words))
	for _, w := range words {
		terms = append(terms, `"`+w+`"*`)
	}
	return strings.Join(terms, " OR ")
}

// ILIKEPerCollection is CraVfted's HIT_LIMIT.
const ILIKEPerCollection = 8

// ILIKE is CraVfted's substring search: all terms must match somewhere,
// perCollection hits per collection (0 = no cap), in id order. Collections
// come out in the order they first appear in the corpus.
func (idx *Index) ILIKE(ctx context.Context, query string, perCollection int) ([]Hit, error) {
	terms := strings.Fields(strings.ToLower(query))
	if len(terms) == 0 {
		return nil, nil
	}
	var where []string
	args := []any{}
	for _, t := range terms {
		// instr on lower() is a case-insensitive substring test, what
		// lower(col) LIKE lower('%term%') compiles to without LIKE's
		// wildcard escaping. Each term is ORed over the fields, terms ANDed.
		where = append(where, `(instr(lower(title), ?) > 0 OR instr(lower(text), ?) > 0)`)
		args = append(args, t, t)
	}
	limit := ""
	if perCollection > 0 {
		limit = fmt.Sprintf("LIMIT %d", perCollection)
	}
	// One query per collection, as the app runs one live query per table.
	collections, err := idx.collections(ctx)
	if err != nil {
		return nil, err
	}
	var out []Hit
	for _, c := range collections {
		q := `SELECT id FROM docs WHERE collection = ? AND ` + strings.Join(where, " AND ") + ` ORDER BY ord ` + limit
		rows, err := idx.db.QueryContext(ctx, q, append([]any{c}, args...)...)
		if err != nil {
			return nil, err
		}
		hits, err := scanIDs(rows)
		if err != nil {
			return nil, err
		}
		out = append(out, hits...)
	}
	return out, nil
}

func (idx *Index) collections(ctx context.Context) ([]string, error) {
	rows, err := idx.db.QueryContext(ctx, `SELECT collection FROM docs GROUP BY collection ORDER BY min(rowid)`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []string
	for rows.Next() {
		var c string
		if err := rows.Scan(&c); err != nil {
			return nil, err
		}
		out = append(out, c)
	}
	return out, rows.Err()
}

func scanIDs(rows *sql.Rows) ([]Hit, error) {
	defer rows.Close()
	var out []Hit
	for rows.Next() {
		var h Hit
		if err := rows.Scan(&h.DocID); err != nil {
			return nil, err
		}
		out = append(out, h)
	}
	return out, rows.Err()
}

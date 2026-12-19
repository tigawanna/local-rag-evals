// Package index is the search side of the eval: one SQLite file per run
// configuration, built the way the apps build theirs, with the three
// retrievers they use or might use.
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
	"database/sql"
	"fmt"
	"hash/fnv"
	"os"
	"path/filepath"
	"strings"
	"unicode"

	"github.com/liustack/sqlite"
	"github.com/liustack/sqlite/ext/vec"

	"github.com/tigawanna/local-rag-evals/go/corpus"
	"github.com/tigawanna/local-rag-evals/go/vcache"
)

// Hit is one ranked result. Distance is cosine distance (0 identical, 2
// opposite) for semantic hits and 0 for keyword hits.
type Hit struct {
	DocID    string
	Distance float64
}

// Index is one built search database.
type Index struct {
	db   *sql.DB
	path string
	dims int
	// Bytes is the file size after each part was built.
	VectorBytes int64
	FTSBytes    int64
}

// DocVectors are the chunk vectors of one doc (already at the run's dims).
type DocVectors [][]float32

// Build writes docs, their chunk vectors and the FTS5 index into a fresh
// database at path. vectors[i] belongs to docs[i]; nil skips vectors (a
// keyword-only index).
func Build(ctx context.Context, path string, docs []corpus.Doc, vectors []DocVectors) (*Index, error) {
	os.Remove(path)
	os.Remove(path + "-wal")
	os.Remove(path + "-shm")
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return nil, err
	}
	db, err := sqlite.Open(path, vec.Option())
	if err != nil {
		return nil, err
	}
	db.SetMaxOpenConns(1)
	idx := &Index{db: db, path: path}
	if err := idx.build(ctx, docs, vectors); err != nil {
		db.Close()
		return nil, err
	}
	return idx, nil
}

func (idx *Index) build(ctx context.Context, docs []corpus.Doc, vectors []DocVectors) error {
	schema := []string{
		`PRAGMA journal_mode=OFF`,
		`PRAGMA synchronous=OFF`,
		// ord is a hash of the id: CraVfted orders keyword hits by id, which
		// is unrelated to relevance; insertion order here is not (labelled
		// docs come before distractors), so ordering by it would flatter ILIKE.
		`CREATE TABLE docs (rowid INTEGER PRIMARY KEY, id TEXT NOT NULL, collection TEXT NOT NULL, title TEXT NOT NULL, text TEXT NOT NULL, ord INTEGER NOT NULL)`,
		`CREATE TABLE chunks (doc INTEGER NOT NULL, chunk INTEGER NOT NULL, embedding BLOB NOT NULL)`,
	}
	for _, s := range schema {
		if _, err := idx.db.ExecContext(ctx, s); err != nil {
			return fmt.Errorf("index: %s: %w", s, err)
		}
	}
	tx, err := idx.db.BeginTx(ctx, nil)
	if err != nil {
		return err
	}
	insDoc, _ := tx.Prepare(`INSERT INTO docs(rowid, id, collection, title, text, ord) VALUES (?, ?, ?, ?, ?, ?)`)
	insVec, _ := tx.Prepare(`INSERT INTO chunks(doc, chunk, embedding) VALUES (?, ?, ?)`)
	for i, d := range docs {
		h := fnv.New64a()
		h.Write([]byte(d.ID))
		// int64(...>>1): SQLite integers are signed, keep it positive.
		if _, err := insDoc.Exec(i+1, d.ID, d.Collection, d.Title, d.Text, int64(h.Sum64()>>1)); err != nil {
			tx.Rollback()
			return err
		}
		if vectors == nil {
			continue
		}
		for c, v := range vectors[i] {
			if idx.dims == 0 {
				idx.dims = len(v)
			}
			if _, err := insVec.Exec(i+1, c, vcache.Encode(v)); err != nil {
				tx.Rollback()
				return err
			}
		}
	}
	insDoc.Close()
	insVec.Close()
	if err := tx.Commit(); err != nil {
		return err
	}
	// Size of docs + vectors, before the full-text index is added.
	idx.VectorBytes = idx.fileSize(ctx)
	fts := []string{
		`CREATE VIRTUAL TABLE docs_fts USING fts5(title, text, content='docs', content_rowid='rowid', tokenize='unicode61 remove_diacritics 2')`,
		`INSERT INTO docs_fts(docs_fts) VALUES ('rebuild')`,
	}
	for _, s := range fts {
		if _, err := idx.db.ExecContext(ctx, s); err != nil {
			return fmt.Errorf("index: %s: %w", s, err)
		}
	}
	idx.FTSBytes = idx.fileSize(ctx) - idx.VectorBytes
	return nil
}

// fileSize is page_count × page_size: the database's own size, independent
// of the WAL or of filesystem block rounding.
func (idx *Index) fileSize(ctx context.Context) int64 {
	var pages, size int64
	idx.db.QueryRowContext(ctx, `PRAGMA page_count`).Scan(&pages)
	idx.db.QueryRowContext(ctx, `PRAGMA page_size`).Scan(&size)
	return pages * size
}

// ChunkBytes is the raw size of the vector payload alone (rows × dims × 4).
func (idx *Index) ChunkBytes(ctx context.Context) int64 {
	var n int64
	idx.db.QueryRowContext(ctx, `SELECT coalesce(sum(length(embedding)), 0) FROM chunks`).Scan(&n)
	return n
}

// Close closes and deletes the database file.
func (idx *Index) Close() error {
	err := idx.db.Close()
	os.Remove(idx.path)
	return err
}

// semanticSQL ranks docs by their best chunk: min() over a doc's chunks,
// then the top k in the CTE so only k rows are joined back to docs.
const semanticSQL = `
WITH nearest AS (
	SELECT doc, min(vec_distance_cosine(embedding, CAST(? AS BLOB))) AS distance
	FROM chunks
	GROUP BY doc
	ORDER BY distance
	LIMIT ?
)
SELECT d.id, n.distance FROM nearest n JOIN docs d ON d.rowid = n.doc ORDER BY n.distance`

// Semantic returns the k docs nearest to query (a unit vector at the
// index's dims).
func (idx *Index) Semantic(ctx context.Context, query []float32, k int) ([]Hit, error) {
	if idx.dims != 0 && len(query) != idx.dims {
		return nil, fmt.Errorf("index: query has %d dims, index %d", len(query), idx.dims)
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

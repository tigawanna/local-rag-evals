// Package vcache holds the vector helpers shared by the eval: the Key that
// names one model input, the float32 blob encoding sqlite-vec reads, and
// Truncate. Smaller Matryoshka dims (512/256/128) are never embedded:
// Truncate derives them from the full vector, which is exactly what the apps
// do (CraVfted's dims.go).
//
// Cache is the old standalone vector cache (.cache/vectors.db). Vectors now
// live in the variant files (package index); the eval only reads an old
// cache, to carry its vectors over, and it can be deleted afterwards.
package vcache

import (
	"crypto/sha256"
	"database/sql"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/liustack/sqlite"
)

// Key names one embedding: the exact text that went into the model, which
// bundle ran it, the sequence length it was cut at, and the prompt variant.
//
// SeqLen is the cut that actually applied: 0 when the text fit the window
// whole. An uncut text gives the same vector at 512 and at 1024 (the input
// mask hides padding), so recording "not cut" instead of the configured
// length lets the 1024 run reuse every short doc from the 512 run.
type Key struct {
	Text    string
	Bundle  string
	SeqLen  int
	Variant string
}

// ID is the primary key: a hash of the text plus the other fields in clear,
// so the table stays inspectable.
func (k Key) ID() string {
	sum := sha256.Sum256([]byte(k.Text))
	return strings.Join([]string{hex.EncodeToString(sum[:16]), k.Bundle, strconv.Itoa(k.SeqLen), k.Variant}, "|")
}

// Cache is an open vector cache.
type Cache struct {
	db *sql.DB
}

// OpenExisting opens an old cache at path, or returns an error satisfying
// errors.Is(err, os.ErrNotExist) when there is none.
func OpenExisting(path string) (*Cache, error) {
	if _, err := os.Stat(path); err != nil {
		return nil, err
	}
	return Open(path)
}

// Open opens (creating) the cache database at path.
func Open(path string) (*Cache, error) {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return nil, err
	}
	db, err := sqlite.Open(path)
	if err != nil {
		return nil, err
	}
	db.SetMaxOpenConns(1)
	for _, stmt := range []string{
		`PRAGMA journal_mode=WAL`,
		`PRAGMA synchronous=NORMAL`,
		`CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, vector BLOB NOT NULL) WITHOUT ROWID`,
	} {
		if _, err := db.Exec(stmt); err != nil {
			db.Close()
			return nil, fmt.Errorf("vcache: %s: %w", stmt, err)
		}
	}
	return &Cache{db: db}, nil
}

// Close closes the database.
func (c *Cache) Close() error { return c.db.Close() }

// Get returns the cached vector for key, or nil.
func (c *Cache) Get(key Key) ([]float32, error) {
	var blob []byte
	err := c.db.QueryRow(`SELECT vector FROM vectors WHERE key = ?`, key.ID()).Scan(&blob)
	if err == sql.ErrNoRows {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	return Decode(blob), nil
}

// GetMany looks up keys and returns the vectors found, by index into keys.
func (c *Cache) GetMany(keys []Key) (map[int][]float32, error) {
	out := make(map[int][]float32, len(keys))
	stmt, err := c.db.Prepare(`SELECT vector FROM vectors WHERE key = ?`)
	if err != nil {
		return nil, err
	}
	defer stmt.Close()
	for i, k := range keys {
		var blob []byte
		err := stmt.QueryRow(k.ID()).Scan(&blob)
		if err == sql.ErrNoRows {
			continue
		}
		if err != nil {
			return nil, err
		}
		out[i] = Decode(blob)
	}
	return out, nil
}

// PutMany stores vectors in one transaction (keys[i] ↔ vectors[i]).
func (c *Cache) PutMany(keys []Key, vectors [][]float32) error {
	tx, err := c.db.Begin()
	if err != nil {
		return err
	}
	stmt, err := tx.Prepare(`INSERT OR REPLACE INTO vectors(key, vector) VALUES (?, ?)`)
	if err != nil {
		tx.Rollback()
		return err
	}
	for i, k := range keys {
		if vectors[i] == nil {
			continue
		}
		if _, err := stmt.Exec(k.ID(), Encode(vectors[i])); err != nil {
			stmt.Close()
			tx.Rollback()
			return err
		}
	}
	stmt.Close()
	return tx.Commit()
}

// Len counts cached vectors.
func (c *Cache) Len() (int, error) {
	var n int
	err := c.db.QueryRow(`SELECT count(*) FROM vectors`).Scan(&n)
	return n, err
}

// Encode writes a vector as little-endian float32, ext/vec's blob format.
func Encode(v []float32) []byte {
	blob := make([]byte, len(v)*4)
	for i, f := range v {
		binary.LittleEndian.PutUint32(blob[i*4:], math.Float32bits(f))
	}
	return blob
}

// Decode is the inverse of Encode.
func Decode(blob []byte) []float32 {
	v := make([]float32, len(blob)/4)
	for i := range v {
		v[i] = math.Float32frombits(binary.LittleEndian.Uint32(blob[i*4:]))
	}
	return v
}

// Truncate keeps the first n numbers and rescales them to unit length, the
// Matryoshka way: EmbeddingGemma was trained so a prefix is an embedding on
// its own. It always returns a fresh slice.
func Truncate(v []float32, n int) []float32 {
	cut := make([]float32, min(n, len(v)))
	copy(cut, v)
	var sum float64
	for _, x := range cut {
		sum += float64(x) * float64(x)
	}
	if sum == 0 {
		return cut
	}
	scale := float32(1 / math.Sqrt(sum))
	for i := range cut {
		cut[i] *= scale
	}
	return cut
}

package pipeline

import (
	"context"
	"errors"
	"fmt"
	"os"
	"time"

	"github.com/tigawanna/local-rag-evals/go/embed"
	"github.com/tigawanna/local-rag-evals/go/vcache"
)

// Store holds full 768-d vectors by model input. The eval's store is the
// variant files themselves (cmd/eval/store.go).
type Store interface {
	// GetMany returns the vectors it has, by index into keys.
	GetMany(keys []vcache.Key) (map[int][]float32, error)
	// PutMany keeps freshly embedded vectors (keys[i] ↔ vectors[i]).
	PutMany(keys []vcache.Key, vectors [][]float32) error
}

// Vectors hands out full 768-d vectors, embedding only what the store lacks.
type Vectors struct {
	Store     Store
	ModelsDir string
	Workers   int
	Threads   int
	Download  bool

	tokenizers map[string]*embed.Tokenizer
	pool       *embed.Pool
	poolKey    string

	// CachedOnly makes Get fail with ErrNotCached instead of embedding, so a
	// report can be built from whatever is already stored.
	CachedOnly bool

	// Throughput of what this process actually embedded.
	Embedded      int
	EmbeddedTok   int
	EmbedDuration time.Duration
}

// ErrNotCached is returned by Get when CachedOnly is set and a text has no
// stored vector.
var ErrNotCached = errors.New("not embedded yet")

// Close releases the open model pool.
func (v *Vectors) Close() {
	if v.pool != nil {
		v.pool.Close()
		v.pool = nil
	}
}

// Tokenizer returns the bundle's tokenizer (loaded once).
func (v *Vectors) Tokenizer(bundleID string) (*embed.Tokenizer, error) {
	if t, ok := v.tokenizers[bundleID]; ok {
		return t, nil
	}
	b, ok := embed.FindBundle(bundleID)
	if !ok {
		return nil, fmt.Errorf("unknown bundle %q", bundleID)
	}
	if err := v.ensureBundle(b); err != nil {
		return nil, err
	}
	t, err := embed.LoadTokenizer(embed.Options{Bundle: b, ModelsDir: v.ModelsDir})
	if err != nil {
		return nil, err
	}
	if v.tokenizers == nil {
		v.tokenizers = map[string]*embed.Tokenizer{}
	}
	v.tokenizers[bundleID] = t
	return t, nil
}

// ensureBundle makes sure the bundle file exists (downloading only with
// Download set) before the tokenizer reads it.
func (v *Vectors) ensureBundle(b embed.Bundle) error {
	dir := v.ModelsDir
	if dir == "" {
		d, err := embed.SharedModelsDir()
		if err != nil {
			return err
		}
		dir = d
	}
	if _, err := os.Stat(dir + "/" + b.FileName); err == nil {
		return nil
	}
	if !v.Download {
		return fmt.Errorf("%s is not in %s (run with -download to fetch it)", b.FileName, dir)
	}
	// Opening a model downloads it (part file + rename) and stages it.
	m, err := embed.Open(context.Background(), embed.Options{Bundle: b, ModelsDir: v.ModelsDir, Download: true, Threads: 1})
	if err != nil {
		return err
	}
	return m.Close()
}

// Key builds the cache key for text under bundle/seqLen.
func (v *Vectors) Key(bundleID string, seqLen int, text, variant string) (vcache.Key, error) {
	tok, err := v.Tokenizer(bundleID)
	if err != nil {
		return vcache.Key{}, err
	}
	cut := 0
	if tok.Count(text) > seqLen {
		cut = seqLen
	}
	return vcache.Key{Text: text, Bundle: bundleID, SeqLen: cut, Variant: variant}, nil
}

// Get returns vectors for texts, embedding the missing ones in batches that
// are written to the store as they finish, so an interrupted run resumes.
func (v *Vectors) Get(ctx context.Context, bundleID string, seqLen int, texts []string, variant, label string) ([][]float32, error) {
	keys := make([]vcache.Key, len(texts))
	for i, t := range texts {
		k, err := v.Key(bundleID, seqLen, t, variant)
		if err != nil {
			return nil, err
		}
		keys[i] = k
	}
	found, err := v.Store.GetMany(keys)
	if err != nil {
		return nil, err
	}
	out := make([][]float32, len(texts))
	// Missing texts, deduplicated by key (the same chunk text can repeat).
	var missing []int
	firstOf := map[string]int{}
	for i := range texts {
		if vec, ok := found[i]; ok {
			out[i] = vec
			continue
		}
		id := keys[i].ID()
		if _, dup := firstOf[id]; dup {
			continue
		}
		firstOf[id] = i
		missing = append(missing, i)
	}
	if len(missing) > 0 && v.CachedOnly {
		// %w wraps the sentinel so callers can test it with errors.Is.
		return nil, fmt.Errorf("%s: %d of %d texts: %w", label, len(missing), len(texts), ErrNotCached)
	}
	if len(missing) > 0 {
		if err := v.embedMissing(ctx, bundleID, seqLen, texts, keys, missing, out, label); err != nil {
			return nil, err
		}
	}
	for i := range texts {
		if out[i] == nil {
			out[i] = out[firstOf[keys[i].ID()]]
		}
	}
	return out, nil
}

func (v *Vectors) embedMissing(ctx context.Context, bundleID string, seqLen int, texts []string, keys []vcache.Key, missing []int, out [][]float32, label string) error {
	pool, err := v.Pool(ctx, bundleID, seqLen)
	if err != nil {
		return err
	}
	tok, _ := v.Tokenizer(bundleID)
	const batch = 64
	start := time.Now()
	done := 0
	for lo := 0; lo < len(missing); lo += batch {
		hi := min(lo+batch, len(missing))
		idx := missing[lo:hi]
		batchTexts := make([]string, len(idx))
		batchKeys := make([]vcache.Key, len(idx))
		tokens := 0
		for j, i := range idx {
			batchTexts[j] = texts[i]
			batchKeys[j] = keys[i]
			tokens += min(tok.Count(texts[i]), seqLen)
		}
		t0 := time.Now()
		vecs, err := pool.EmbedAll(ctx, batchTexts, nil)
		if err != nil {
			return err
		}
		v.EmbedDuration += time.Since(t0)
		v.Embedded += len(idx)
		v.EmbeddedTok += tokens
		if err := v.Store.PutMany(batchKeys, vecs); err != nil {
			return err
		}
		for j, i := range idx {
			out[i] = vecs[j]
		}
		done = hi
		rate := float64(done) / time.Since(start).Seconds()
		eta := time.Duration(float64(len(missing)-done)/rate) * time.Second
		fmt.Fprintf(os.Stderr, "\r  embedding %s: %d/%d (%.1f texts/s, eta %s)   ", label, done, len(missing), rate, eta.Round(time.Second))
	}
	fmt.Fprintln(os.Stderr)
	return nil
}

// Pool returns a model pool for bundle/seqLen, closing any other one first.
func (v *Vectors) Pool(ctx context.Context, bundleID string, seqLen int) (*embed.Pool, error) {
	key := fmt.Sprintf("%s/%d", bundleID, seqLen)
	if v.pool != nil && v.poolKey == key {
		return v.pool, nil
	}
	v.Close() // one pool at a time: each model holds its weights in memory
	b, _ := embed.FindBundle(bundleID)
	pool, err := embed.OpenPool(ctx, embed.Options{
		Bundle: b, ModelsDir: v.ModelsDir, SequenceLength: seqLen,
		Threads: v.Threads, Download: v.Download,
	}, v.Workers)
	if err != nil {
		return nil, err
	}
	v.pool, v.poolKey = pool, key
	return pool, nil
}

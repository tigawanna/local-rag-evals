package main

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"

	"github.com/tigawanna/local-rag-evals/go/index"
	"github.com/tigawanna/local-rag-evals/go/vcache"
)

// fileStore is where the eval keeps full vectors: the variant files
// themselves. Before a representation is embedded it collects every vector
// already in the dataset's files (and in its scale-run siblings, which share
// most texts), so no text is embedded twice; each new batch is written
// straight into the files being built, so an interrupted run resumes.
type fileStore struct {
	root   string
	legacy *vcache.Cache // old .cache/vectors.db, read only; nil if none
	known  map[string][]float32
	loaded map[string]bool
	// targets are the files of the representation being embedded.
	targets []*index.Index
	ctx     context.Context
}

func newFileStore(ctx context.Context, root, legacyPath string) (*fileStore, error) {
	s := &fileStore{root: root, known: map[string][]float32{}, loaded: map[string]bool{}, ctx: ctx}
	if legacyPath != "" {
		c, err := vcache.OpenExisting(legacyPath)
		switch {
		case err == nil:
			s.legacy = c
		case !errors.Is(err, fs.ErrNotExist):
			return nil, err
		}
	}
	return s, nil
}

func (s *fileStore) Close() {
	if s.legacy != nil {
		s.legacy.Close()
	}
}

// load reads the vectors of every file of dataset and of the datasets that
// share its texts (synthetic, synthetic@1000, ...), once per folder.
func (s *fileStore) load(dataset string) error {
	base, _, _ := strings.Cut(dataset, "@")
	dirs, err := os.ReadDir(s.root)
	if errors.Is(err, fs.ErrNotExist) {
		return nil
	}
	if err != nil {
		return err
	}
	for _, d := range dirs {
		name := d.Name()
		if !d.IsDir() || s.loaded[name] || (name != sanitize(base) && !strings.HasPrefix(name, sanitize(base)+"-")) {
			continue
		}
		s.loaded[name] = true
		files, _ := filepath.Glob(filepath.Join(s.root, name, "*.db"))
		for _, f := range files {
			idx, err := index.Open(s.ctx, f)
			if err != nil {
				continue // older layout or not a variant file: rebuilt when used
			}
			err = idx.Vectors(s.ctx, func(k vcache.Key, v []float32) { s.known[k.ID()] = v })
			idx.Keep()
			if err != nil {
				return fmt.Errorf("%s: %w", f, err)
			}
		}
	}
	return nil
}

func (s *fileStore) lookup(k vcache.Key) []float32 { return s.known[k.ID()] }

// GetMany implements pipeline.Store: vectors from the files, then from the
// old cache.
func (s *fileStore) GetMany(keys []vcache.Key) (map[int][]float32, error) {
	out := map[int][]float32{}
	var rest []vcache.Key
	var restAt []int
	for i, k := range keys {
		if v, ok := s.known[k.ID()]; ok {
			out[i] = v
		} else {
			rest = append(rest, k)
			restAt = append(restAt, i)
		}
	}
	if s.legacy != nil && len(rest) > 0 {
		found, err := s.legacy.GetMany(rest)
		if err != nil {
			return nil, err
		}
		for j, v := range found {
			s.known[rest[j].ID()] = v
			out[restAt[j]] = v
		}
	}
	return out, nil
}

// PutMany implements pipeline.Store: remember the batch and write it into
// the files being built.
func (s *fileStore) PutMany(keys []vcache.Key, vectors [][]float32) error {
	for i, k := range keys {
		if vectors[i] != nil {
			s.known[k.ID()] = vectors[i]
		}
	}
	return s.fill()
}

// fill writes every known vector the target files still lack.
func (s *fileStore) fill() error {
	for _, idx := range s.targets {
		if _, err := idx.Fill(s.ctx, s.lookup); err != nil {
			return fmt.Errorf("%s: %w", idx.Path(), err)
		}
	}
	return nil
}

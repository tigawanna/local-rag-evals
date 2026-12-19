package embed

import (
	"context"
	"errors"
	"sync"
)

// Pool runs several Models side by side. One Model embeds one text at a time
// (its LiteRT engines have a single set of input buffers), so bulk embedding
// scales by opening N models with T threads each rather than by sharing one.
type Pool struct {
	models []*Model
	free   chan *Model // a buffered channel used as a queue of idle models
}

// OpenPool opens workers models with the same options.
func OpenPool(ctx context.Context, opts Options, workers int) (*Pool, error) {
	if workers < 1 {
		workers = 1
	}
	p := &Pool{free: make(chan *Model, workers)}
	for range workers {
		m, err := Open(ctx, opts)
		if err != nil {
			p.Close()
			return nil, err
		}
		p.models = append(p.models, m)
		p.free <- m
	}
	return p, nil
}

// Model returns one of the pool's models, for tokenising and chunking.
func (p *Pool) Model() *Model { return p.models[0] }

// Embed borrows an idle model, embeds text and gives the model back.
func (p *Pool) Embed(ctx context.Context, text string) ([]float32, error) {
	m := <-p.free
	defer func() { p.free <- m }()
	return m.Embed(ctx, text)
}

// EmbedAll embeds texts concurrently, one goroutine per model, and returns
// the vectors in input order. onDone (optional) is called after each text.
func (p *Pool) EmbedAll(ctx context.Context, texts []string, onDone func()) ([][]float32, error) {
	out := make([][]float32, len(texts))
	jobs := make(chan int)
	var (
		wg       sync.WaitGroup
		mu       sync.Mutex
		firstErr error
	)
	for _, m := range p.models {
		wg.Add(1)
		// Each goroutine owns one model for the whole run, so no borrowing.
		go func(m *Model) {
			defer wg.Done()
			for i := range jobs {
				v, err := m.Embed(ctx, texts[i])
				mu.Lock()
				if err != nil && firstErr == nil {
					firstErr = err
				}
				out[i] = v
				mu.Unlock()
				if onDone != nil {
					onDone()
				}
			}
		}(m)
	}
	for i := range texts {
		if ctx.Err() != nil {
			break
		}
		jobs <- i
	}
	close(jobs)
	wg.Wait()
	return out, errors.Join(firstErr, ctx.Err())
}

// Close closes every model.
func (p *Pool) Close() error {
	var errs []error
	for _, m := range p.models {
		errs = append(errs, m.Close())
	}
	return errors.Join(errs...)
}

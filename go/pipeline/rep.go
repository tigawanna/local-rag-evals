// Package pipeline turns corpus docs into the exact texts a configuration
// embeds, and gets their vectors: from the vcache when it has them, from a
// pool of EmbeddingGemma models when it does not.
package pipeline

import (
	"fmt"

	"github.com/tigawanna/local-rag-evals/go/embed"
)

// Chunking modes.
const (
	// ChunkOff embeds one text per doc, cut at the sequence length
	// (CraVfted today).
	ChunkOff = "off"
	// ChunkOn splits the whole doc text, title prefix included, into
	// overlapping windows, so only the first chunk carries the title
	// (Tangerine today).
	ChunkOn = "on"
	// ChunkTitle splits the body and puts the title on every chunk, so a
	// chunk from the middle of a long README still says which repo it is.
	ChunkTitle = "title"
)

// Rep is the document representation: everything that changes the vectors
// stored for a doc. Dims is not here because smaller dims are derived from
// the same 768-d vectors.
type Rep struct {
	Bundle    string // "270m", "440m", "740m"
	SeqLen    int    // 512 or 1024
	DocPrompt bool   // "title: X | text: Y" vs title + newline + text
	Chunking  string // ChunkOff, ChunkOn, ChunkTitle
}

// Name is a short label for tables.
func (r Rep) Name() string {
	prompt := "raw"
	if r.DocPrompt {
		prompt = "prompt"
	}
	return fmt.Sprintf("%s/%d/%s/chunk-%s", r.Bundle, r.SeqLen, prompt, r.Chunking)
}

// DocTexts returns the texts embedded for one doc under rep.
func DocTexts(tok *embed.Tokenizer, rep Rep, title, text string) []string {
	switch rep.Chunking {
	case ChunkOff:
		return []string{embed.DocumentText(title, text, rep.DocPrompt)}
	case ChunkOn:
		full := embed.DocumentText(title, text, rep.DocPrompt)
		if chunks := tok.Chunk(full, rep.SeqLen); len(chunks) > 0 {
			return chunks
		}
		return []string{full}
	case ChunkTitle:
		full := embed.DocumentText(title, text, rep.DocPrompt)
		if tok.Count(full) <= rep.SeqLen {
			return []string{full}
		}
		// Leave room for the title prefix in every window. Both counts
		// include BOS and EOS, which the joined text has only once: those two
		// tokens are kept spare, because BPE can tokenise the seam between
		// prefix and body differently from either half alone.
		budget := rep.SeqLen - tok.Count(embed.DocumentText(title, "", rep.DocPrompt))
		if budget < rep.SeqLen/4 {
			budget = rep.SeqLen / 4 // absurdly long title: still make progress
		}
		var out []string
		for _, body := range tok.Chunk(text, budget) {
			out = append(out, embed.DocumentText(title, body, rep.DocPrompt))
		}
		return out
	default:
		panic("pipeline: unknown chunking " + rep.Chunking)
	}
}

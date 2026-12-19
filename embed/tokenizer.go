package embed

import (
	"errors"
	"path/filepath"
)

// Tokenizer is a bundle's SentencePiece tokenizer on its own, without
// LiteRT: enough to count tokens, chunk text and work out cache keys, so a
// fully cached run never compiles a model at all.
type Tokenizer struct {
	sp *SentencePieceTokenizer
}

// LoadTokenizer reads only the tokenizer section of the bundle in opts.
func LoadTokenizer(opts Options) (*Tokenizer, error) {
	if opts.Bundle.FileName == "" {
		opts.Bundle = Bundles[0]
	}
	if opts.ModelsDir == "" {
		dir, err := SharedModelsDir()
		if err != nil {
			return nil, err
		}
		opts.ModelsDir = dir
	}
	bundle, err := OpenLitertLMBundle(filepath.Join(opts.ModelsDir, opts.Bundle.FileName))
	if err != nil {
		return nil, err
	}
	defer bundle.Close()
	section, ok := bundle.FindSection(LitertLMSectionSentencePiece, "")
	if !ok {
		return nil, errors.New("embed: bundle has no SentencePiece tokenizer")
	}
	data, err := bundle.ReadSection(section)
	if err != nil {
		return nil, err
	}
	sp, err := ParseSentencePieceModel(data)
	if err != nil {
		return nil, err
	}
	return &Tokenizer{sp: sp}, nil
}

// Count is the document-side token count (BOS + pieces + EOS), the number
// the encoder window is measured against.
func (t *Tokenizer) Count(text string) int { return len(t.sp.EncodeDocument(text)) }

// Chunk splits text into windows of at most maxTokens tokens sharing about
// an eighth of a window: Tangerine's ChunkText.
func (t *Tokenizer) Chunk(text string, maxTokens int) []string {
	return splitText(text, maxTokens, maxTokens/8, t.Count)
}

package pipeline

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tigawanna/local-rag-evals/go/embed"
)

func testTokenizer(t *testing.T) *embed.Tokenizer {
	t.Helper()
	dir, err := embed.SharedModelsDir()
	if err != nil {
		t.Skip(err)
	}
	if _, err := os.Stat(filepath.Join(dir, embed.Bundles[0].FileName)); err != nil {
		t.Skip("270m bundle not in the shared models folder")
	}
	tok, err := embed.LoadTokenizer(embed.Options{})
	if err != nil {
		t.Fatal(err)
	}
	return tok
}

func TestDocTexts(t *testing.T) {
	tok := testTokenizer(t)
	body := strings.Repeat("The quick brown fox jumps over the lazy dog near the river bank. ", 120)
	rep := Rep{Bundle: "270m", SeqLen: 256, DocPrompt: true}

	rep.Chunking = ChunkOff
	if got := DocTexts(tok, rep, "acme/fox", body); len(got) != 1 || !strings.HasPrefix(got[0], "title: acme/fox | text: ") {
		t.Fatalf("off: %d texts", len(got))
	}

	rep.Chunking = ChunkOn
	on := DocTexts(tok, rep, "acme/fox", body)
	if len(on) < 4 || !strings.HasPrefix(on[0], "title: acme/fox") || strings.HasPrefix(on[1], "title:") {
		t.Fatalf("on: want the title on the first chunk only, got %d chunks", len(on))
	}

	rep.Chunking = ChunkTitle
	titled := DocTexts(tok, rep, "acme/fox", body)
	for i, c := range titled {
		if !strings.HasPrefix(c, "title: acme/fox | text: ") {
			t.Fatalf("title: chunk %d lacks the title", i)
		}
		if n := tok.Count(c); n > rep.SeqLen {
			t.Fatalf("title: chunk %d has %d tokens > %d", i, n, rep.SeqLen)
		}
	}

	rep.DocPrompt = false
	rep.Chunking = ChunkOff
	if got := DocTexts(tok, rep, "acme/fox", "short"); got[0] != "acme/fox\nshort" {
		t.Fatalf("raw: %q", got[0])
	}
}

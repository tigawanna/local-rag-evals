// Package embed runs EmbeddingGemma 2 from a .litertlm bundle on Google's
// LiteRT runtime, the same pipeline Tangerine ships
// (tangerine/apps/wails-desktop/internal/embeddings): a pure-Go SentencePiece
// tokenizer, a per-token embedder model, a transformer text encoder, then an
// L2-normalised 768-d vector.
//
// The tokenizer, bundle, FlatBuffers and TFLite parsers (sentencepiece.go,
// litertlm.go, flatbuffer.go, tflite.go) are copied verbatim; this file is a
// trimmed EmbeddingGemmaModel without the app's progress events, pacing and
// model manager, plus a token-embedding memo that makes bulk embedding faster
// without changing a single output bit.
package embed

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"

	"github.com/vladimirvivien/litert-go/pkg/libfetch"
	"github.com/vladimirvivien/litert-go/pkg/litert"
	"github.com/vladimirvivien/litert-go/pkg/loader"
	"github.com/vladimirvivien/litert-go/pkg/tensor"
)

// Dims is the width of every vector the model returns.
const Dims = 768

// Bundle is one downloadable EmbeddingGemma 2 .litertlm file. All three share
// the text tower (the apps rely on that to share one store key); the eval
// checks it instead of trusting it.
type Bundle struct {
	ID       string
	FileName string
	URL      string
}

// Bundles is the catalog the apps use (Tangerine's model_manager.go).
var Bundles = []Bundle{
	{"270m", "embeddinggemma-2-text-270m.litertlm", "https://huggingface.co/litert-community/embeddinggemma-2-text-270m-litert-lm/resolve/main/embeddinggemma-2-text-270m.litertlm"},
	{"440m", "embeddinggemma-2-text-vision-440m.litertlm", "https://huggingface.co/litert-community/embeddinggemma-2-text-vision-440m-litert-lm/resolve/main/embeddinggemma-2-text-vision-440m.litertlm"},
	{"740m", "embeddinggemma-2-740m.litertlm", "https://huggingface.co/litert-community/embeddinggemma-2-740m-litert-lm/resolve/main/embeddinggemma-2-740m.litertlm"},
}

// FindBundle looks a bundle up by ID ("270m", "440m", "740m").
func FindBundle(id string) (Bundle, bool) {
	for _, b := range Bundles {
		if b.ID == id {
			return b, true
		}
	}
	return Bundle{}, false
}

// SharedModelsDir is the machine-wide folder Tangerine and CraVfted keep
// LiteRT models in (~/.cache/litert-models on Linux). This tool treats it as
// read-mostly: it only ever adds files through a uniquely named .part file and
// an atomic rename, which is the contract the apps follow too.
func SharedModelsDir() (string, error) {
	cache, err := os.UserCacheDir()
	if err != nil {
		return "", err
	}
	return filepath.Join(cache, "litert-models"), nil
}

// QueryPrompt is the instruction EmbeddingGemma expects in front of a search
// query. Documents get none (or the title/text template below), which is
// what makes the model asymmetric.
const QueryPrompt = "task: search result | query: "

// QueryText is what actually goes into the model for a search query.
func QueryText(query string) string { return QueryPrompt + query }

// DocumentText builds the document-side input. With prompt it is the model
// card's "title: X | text: Y" template (what Tangerine stores); without it is
// title and body joined by a newline (what CraVfted embeds today).
func DocumentText(title, text string, prompt bool) string {
	if prompt {
		if title == "" {
			title = "none"
		}
		return "title: " + title + " | text: " + text
	}
	if title == "" {
		return text
	}
	return title + "\n" + text
}

// Options configures Open.
type Options struct {
	// Bundle picks the .litertlm file; zero value means 270m.
	Bundle Bundle
	// ModelsDir holds the bundles; empty means SharedModelsDir().
	ModelsDir string
	// SequenceLength is the longest encoder signature to use and where text is
	// cut off (128, 256, 512, 1024, 2048 or 8192). Zero means 512.
	SequenceLength int
	// Threads is the XNNPACK thread pool size; 0 lets LiteRT choose.
	Threads int
	// Download fetches a missing bundle (part file + rename). Without it a
	// missing bundle is an error: nothing is ever fetched behind your back.
	Download bool
}

// Model is one loaded bundle. Embed calls are serialised by mu because the
// two LiteRT engines each own a single set of input buffers; run several
// Models side by side for parallelism (see Pool).
type Model struct {
	opts Options

	mu              sync.Mutex
	tokenizer       *SentencePieceTokenizer
	embedder        *litert.Engine
	embedderSig     TFLiteSignature
	encoder         *litert.Engine
	encoderLengths  []encoderLength
	encoderSequence int
	width           int

	// tokenMemo caches the embedder's output per token id. The embedder is a
	// context-free lookup (one token in, one vector out), so memoising it is
	// exact, and it turns most of the per-token LiteRT calls into map reads.
	tokenMemo map[int32][]float32
}

// encoderLength is one "encoder_1xN" signature of the text encoder.
type encoderLength struct {
	signature TFLiteSignature
	sequence  int
}

// Open stages the runtime and the bundle and compiles both models.
func Open(ctx context.Context, opts Options) (*Model, error) {
	if opts.Bundle.FileName == "" {
		opts.Bundle = Bundles[0]
	}
	if opts.SequenceLength == 0 {
		opts.SequenceLength = 512
	}
	if opts.ModelsDir == "" {
		dir, err := SharedModelsDir()
		if err != nil {
			return nil, err
		}
		opts.ModelsDir = dir
	}
	bundlePath := filepath.Join(opts.ModelsDir, opts.Bundle.FileName)
	if info, err := os.Stat(bundlePath); err != nil || info.Size() == 0 {
		if !opts.Download {
			return nil, fmt.Errorf("embed: %s is not in %s (pass -download to fetch it)", opts.Bundle.FileName, opts.ModelsDir)
		}
		if err := downloadToFile(ctx, opts.Bundle.URL, bundlePath); err != nil {
			return nil, err
		}
	}

	bundle, err := OpenLitertLMBundle(bundlePath)
	if err != nil {
		return nil, err
	}
	// defer runs when Open returns, success or error: the .tflite files are
	// extracted by then and the bundle file is no longer needed.
	defer bundle.Close()

	tokSection, ok := bundle.FindSection(LitertLMSectionSentencePiece, "")
	if !ok {
		return nil, errors.New("embed: bundle has no SentencePiece tokenizer")
	}
	tokBytes, err := bundle.ReadSection(tokSection)
	if err != nil {
		return nil, err
	}
	tokenizer, err := ParseSentencePieceModel(tokBytes)
	if err != nil {
		return nil, err
	}

	// Same extraction folder the apps use, so an already extracted model is
	// reused (writeSectionIfNeeded skips files of the right size).
	modelDir := filepath.Join(opts.ModelsDir, strings.TrimSuffix(opts.Bundle.FileName, filepath.Ext(opts.Bundle.FileName)))
	embedderPath, embedderInfo, err := extractModel(bundle, filepath.Join(modelDir, "embedder"), "embeddinggemma-embedder.tflite", "tf_lite_embedder")
	if err != nil {
		return nil, err
	}
	encoderPath, encoderInfo, err := extractModel(bundle, filepath.Join(modelDir, "text-encoder"), "embeddinggemma-text-encoder.tflite", "tf_lite_text_encoder")
	if err != nil {
		return nil, err
	}
	if len(embedderInfo.Signatures) == 0 || len(embedderInfo.Signatures[0].Inputs) == 0 {
		return nil, errors.New("embed: embedder has no usable signature")
	}
	lengths, width, err := selectEncoderSignatures(encoderInfo, opts.SequenceLength)
	if err != nil {
		return nil, err
	}

	libDir, err := stageLiteRTLibrary(ctx)
	if err != nil {
		return nil, err
	}
	embedder, err := litert.Open(ctx, embedderPath, openOptions(libDir, opts.Threads)...)
	if err != nil {
		return nil, fmt.Errorf("embed: open embedder: %w", err)
	}
	encoder, err := litert.Open(ctx, encoderPath, openOptions(libDir, opts.Threads)...)
	if err != nil {
		embedder.Close()
		return nil, fmt.Errorf("embed: open text encoder: %w", err)
	}
	return &Model{
		opts:            opts,
		tokenizer:       tokenizer,
		embedder:        embedder,
		embedderSig:     embedderInfo.Signatures[0],
		encoder:         encoder,
		encoderLengths:  lengths,
		encoderSequence: lengths[len(lengths)-1].sequence,
		width:           width,
		tokenMemo:       map[int32][]float32{},
	}, nil
}

// SequenceLength is the longest encoder window, where documents get cut.
func (m *Model) SequenceLength() int { return m.encoderSequence }

// CountTokens is the document-side token count (BOS + pieces + EOS).
func (m *Model) CountTokens(text string) int { return len(m.tokenizer.EncodeDocument(text)) }

// Chunk splits text into windows of at most maxTokens tokens sharing about an
// eighth of a window, exactly like Tangerine's ChunkText. maxTokens 0 means
// the model's sequence length.
func (m *Model) Chunk(text string, maxTokens int) []string {
	if maxTokens <= 0 {
		maxTokens = m.encoderSequence
	}
	return splitText(text, maxTokens, maxTokens/8, m.CountTokens)
}

// Embed turns text (already carrying whatever prompt it needs) into a
// unit-length vector. Text past SequenceLength tokens is cut off.
func (m *Model) Embed(ctx context.Context, text string) ([]float32, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.encoder == nil {
		return nil, errors.New("embed: model closed")
	}
	tokenIDs := m.tokenizer.EncodeDocument(text)
	if len(tokenIDs) > m.encoderSequence {
		// Keep BOS and make the cut-off document end on EOS, like a full one.
		tokenIDs = tokenIDs[:m.encoderSequence]
		if m.tokenizer.eosID >= 0 {
			tokenIDs[len(tokenIDs)-1] = m.tokenizer.eosID
		}
	}
	width := m.width
	enc := m.encoderFor(len(tokenIDs))
	embeddings := make([]float32, enc.sequence*width)
	for i, id := range tokenIDs {
		vector, ok := m.tokenMemo[id]
		if !ok {
			outputs, err := m.embedder.Run(ctx,
				litert.Inputs{m.embedderSig.Inputs[0].Name: []int32{id}},
				litert.WithSignature(m.embedderSig.Key))
			if err != nil {
				return nil, fmt.Errorf("embed: token %d: %w", i, err)
			}
			out, err := outputs.FirstSlice[float32]()
			if err != nil {
				return nil, err
			}
			if len(out) != width {
				return nil, fmt.Errorf("embed: token %d has %d dims, want %d", i, len(out), width)
			}
			// slices.Clone: LiteRT may reuse its output buffer on the next Run.
			vector = slices.Clone(out)
			m.tokenMemo[id] = vector
		}
		copy(embeddings[i*width:], vector)
	}
	mask := make([]float32, enc.sequence)
	for i := range tokenIDs {
		mask[i] = 1
	}
	outputs, err := m.encoder.Run(ctx, litert.Inputs{
		enc.signature.Inputs[0].Name: embeddings,
		enc.signature.Inputs[1].Name: mask,
	}, litert.WithSignature(enc.signature.Key))
	if err != nil {
		return nil, fmt.Errorf("embed: text encoder: %w", err)
	}
	encoding, err := outputs.FirstSlice[float32]()
	if err != nil {
		return nil, err
	}
	return tensor.L2Normalize(slices.Clone(encoding)), nil
}

// Close frees both engines. Safe to call twice.
func (m *Model) Close() error {
	m.mu.Lock()
	defer m.mu.Unlock()
	var errs []error
	if m.embedder != nil {
		errs = append(errs, m.embedder.Close())
		m.embedder = nil
	}
	if m.encoder != nil {
		errs = append(errs, m.encoder.Close())
		m.encoder = nil
	}
	return errors.Join(errs...)
}

// encoderFor returns the shortest encoder signature that holds tokens: the
// mask makes padding invisible, so a short query on the 128 window gives the
// same vector as on 512, several times faster.
func (m *Model) encoderFor(tokens int) encoderLength {
	for _, l := range m.encoderLengths {
		if l.sequence >= tokens {
			return l
		}
	}
	return m.encoderLengths[len(m.encoderLengths)-1]
}

// selectEncoderSignatures returns the "encoder_1xN" signatures up to
// maxSequence, shortest first, and the embedding width they take.
func selectEncoderSignatures(info *TFLiteModelInfo, maxSequence int) ([]encoderLength, int, error) {
	var (
		lengths []encoderLength
		width   int
	)
	for _, sig := range info.Signatures {
		if len(sig.Inputs) < 2 {
			continue
		}
		shape := sig.Inputs[0].Shape
		if len(shape) != 3 || shape[0] != 1 {
			continue
		}
		seq, w := int(shape[1]), int(shape[2])
		if seq <= 0 || w <= 0 || seq > maxSequence {
			continue
		}
		if width != 0 && w != width {
			return nil, 0, fmt.Errorf("embed: encoder signatures disagree on width (%d vs %d)", width, w)
		}
		width = w
		lengths = append(lengths, encoderLength{signature: sig, sequence: seq})
	}
	if len(lengths) == 0 {
		return nil, 0, fmt.Errorf("embed: text encoder has no signature up to %d tokens", maxSequence)
	}
	slices.SortFunc(lengths, func(a, b encoderLength) int { return a.sequence - b.sequence })
	return lengths, width, nil
}

// extractModel writes one .tflite section and its external weights next to
// each other. LiteRT's weight loader opens a file named after the model's
// ExternalBufferGroup, so the weights keep that exact name.
func extractModel(bundle *LitertLMBundle, dir, fileName, modelType string) (string, *TFLiteModelInfo, error) {
	modelSection, ok := bundle.FindSection(LitertLMSectionTFLiteModel, modelType)
	if !ok {
		return "", nil, fmt.Errorf("embed: bundle has no %q model", modelType)
	}
	weightsSection, ok := bundle.FindSection(LitertLMSectionTFLiteWeights, modelType)
	if !ok {
		return "", nil, fmt.Errorf("embed: bundle has no %q weights", modelType)
	}
	modelBytes, err := bundle.ReadSection(modelSection)
	if err != nil {
		return "", nil, err
	}
	info, err := ParseTFLiteModelInfo(modelBytes)
	if err != nil {
		return "", nil, fmt.Errorf("embed: parse %s: %w", modelType, err)
	}
	if len(info.ExternalWeights) != 1 || info.ExternalWeights[0].GroupName == "" {
		return "", nil, fmt.Errorf("embed: %s has unexpected external weights", modelType)
	}
	modelPath := filepath.Join(dir, fileName)
	if err := writeSectionIfNeeded(bundle, modelSection, modelPath); err != nil {
		return "", nil, err
	}
	if err := writeSectionIfNeeded(bundle, weightsSection, filepath.Join(dir, info.ExternalWeights[0].GroupName)); err != nil {
		return "", nil, err
	}
	return modelPath, info, nil
}

// writeSectionIfNeeded streams a bundle section to destination unless a file
// of the expected size is already there, via a part file and rename.
func writeSectionIfNeeded(bundle *LitertLMBundle, section LitertLMSection, destination string) error {
	if info, err := os.Stat(destination); err == nil && info.Size() == section.Size() {
		return nil
	}
	if err := os.MkdirAll(filepath.Dir(destination), 0o755); err != nil {
		return err
	}
	file, err := createPartFile(destination)
	if err != nil {
		return err
	}
	tmp := file.Name()
	writeErr := bundle.WriteSection(file, section)
	closeErr := file.Close()
	if err := errors.Join(writeErr, closeErr); err != nil {
		os.Remove(tmp)
		return err
	}
	return os.Rename(tmp, destination)
}

// downloadToFile fetches url into destination through a private part file,
// so a half download never looks complete to the apps sharing the folder.
func downloadToFile(ctx context.Context, rawURL, destination string) error {
	if err := os.MkdirAll(filepath.Dir(destination), 0o755); err != nil {
		return err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, rawURL, nil)
	if err != nil {
		return err
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return fmt.Errorf("embed: download %s: %w", rawURL, err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("embed: download %s: %s", rawURL, resp.Status)
	}
	file, err := createPartFile(destination)
	if err != nil {
		return err
	}
	tmp := file.Name()
	fmt.Fprintf(os.Stderr, "downloading %s (%d MB)\n", filepath.Base(destination), resp.ContentLength>>20)
	_, copyErr := io.Copy(file, resp.Body)
	closeErr := file.Close()
	if err := errors.Join(copyErr, closeErr); err != nil {
		os.Remove(tmp)
		return err
	}
	return os.Rename(tmp, destination)
}

// createPartFile opens a uniquely named temp file next to destination: two
// processes writing the same model each get their own, and the rename that
// follows is atomic within one folder.
func createPartFile(destination string) (*os.File, error) {
	return os.CreateTemp(filepath.Dir(destination), filepath.Base(destination)+".*.part")
}

// stageLiteRTLibrary finds libLiteRt: LITERT_LIB if set, otherwise
// litert-go's shared download cache (already populated by the apps).
func stageLiteRTLibrary(ctx context.Context) (string, error) {
	if dir := os.Getenv(loader.EnvVar); dir != "" {
		return dir, nil
	}
	dir, err := libfetch.Fetch(ctx, libfetch.LatestVersion)
	if err != nil {
		return "", fmt.Errorf("embed: stage LiteRT runtime: %w", err)
	}
	return dir, nil
}

// openOptions: CPU (XNNPACK) only, warnings and up logged, and an optional
// thread pool size. Same as the apps' openOptions.
func openOptions(libDir string, threads int) []litert.OpenOption {
	options := []litert.OpenOption{
		litert.WithLibDir(libDir),
		litert.WithAccelerator(litert.AccelCPU),
		litert.WithLogSeverity(litert.LogWarning),
	}
	if threads > 0 {
		options = append(options, litert.WithCPUOptions(litert.CPUOptions{NumThreads: threads}))
	}
	return options
}

// Command eval runs the labelled queries of one or more corpora under many
// search configurations and prints a comparison table per corpus.
//
//	go run ./cmd/eval -corpus scifact
//	go run ./cmd/eval -corpus synthetic,repos -groups apps,fusion
//	go run ./cmd/eval -corpus synthetic -scale 1000,10000,50000
//	go run ./cmd/eval -bundles 270m,440m,740m -download   (text tower check)
//
// Vectors are cached in .cache/vectors.db, so only the first run of a
// representation pays for embedding; an interrupted run resumes.
package main

import (
	"context"
	"flag"
	"fmt"
	"io"
	"os"
	"os/signal"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"

	"github.com/tigawanna/local-rag-evals/go/corpus"
	"github.com/tigawanna/local-rag-evals/go/pipeline"
)

func main() {
	var (
		corpora   = flag.String("corpus", "scifact", "comma list of datasets under -data (scifact, synthetic, repos)")
		dataDir   = flag.String("data", "../data", "dataset folder")
		legacy    = flag.String("legacy-cache", ".cache/vectors.db", "old vector cache to carry vectors over from, read only (delete it once every variant file is built)")
		groups    = flag.String("groups", "all", "comma list of sweep groups: "+strings.Join(sweepGroups, ","))
		scale     = flag.String("scale", "", "corpus sizes for scale runs, e.g. 1000,10000,50000 (pads with <corpus>/distractors.jsonl)")
		bundles   = flag.String("bundles", "", "comma list of bundles to compare against 270m (text tower check), e.g. 440m,740m")
		workers   = flag.Int("workers", 4, "models embedding in parallel")
		threads   = flag.Int("threads", max(1, runtime.NumCPU()/4), "LiteRT threads per model")
		download  = flag.Bool("download", false, "download missing bundles into the shared models folder")
		probe     = flag.Bool("probe", true, "time fresh (uncached) doc and query embeds")
		outDir    = flag.String("out", "", "also write each report as markdown into this folder")
		embedOnly = flag.Bool("embed-only", false, "fill the variant files with vectors and stop")
		cached    = flag.Bool("cached-only", false, "never embed corpus texts: skip configs whose vectors are not stored yet")
		indexDir  = flag.String("index", "../.cache/index", "folder the index of every variant is kept in, one SQLite file each: <index>/<corpus>/<rep>-<dims>d.db")
	)
	flag.Parse()

	// signal.NotifyContext cancels ctx on Ctrl-C, so a long embedding run
	// stops after its current batch (already in the files) instead of mid-write.
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()

	store, err := newFileStore(ctx, *indexDir, *legacy)
	if err != nil {
		fatal(err)
	}
	defer store.Close()
	vectors := &pipeline.Vectors{Store: store, Workers: *workers, Threads: *threads, Download: *download, CachedOnly: *cached}
	defer vectors.Close()

	groupList := sweepGroups
	if *groups != "all" {
		groupList = splitList(*groups)
	}

	if *bundles != "" {
		if err := checkBundles(ctx, vectors, store, *indexDir, *dataDir, splitList(*corpora)[0], splitList(*bundles), os.Stdout); err != nil {
			fatal(err)
		}
		return
	}

	for _, name := range splitList(*corpora) {
		ds, err := corpus.Load(filepath.Join(*dataDir, name))
		if err != nil {
			fatal(fmt.Errorf("load %s: %w (run go run ./cmd/prepare -set %s)", name, err, name))
		}
		if err := ds.Validate(); err != nil {
			fatal(err)
		}
		runs := []*corpus.Dataset{ds}
		configs := buildConfigs(groupList)
		if *scale != "" {
			distractors, err := corpus.ReadJSONL[corpus.Doc](filepath.Join(*dataDir, name, "distractors.jsonl"))
			if err != nil {
				fatal(fmt.Errorf("scale runs need %s/distractors.jsonl: %w", name, err))
			}
			runs = nil
			for _, s := range splitList(*scale) {
				n, err := strconv.Atoi(s)
				if err != nil {
					fatal(err)
				}
				padded, err := ds.Pad(distractors, n)
				if err != nil {
					fatal(err)
				}
				runs = append(runs, padded)
			}
			configs = buildConfigs([]string{"scale"})
		}
		for _, run := range runs {
			var out io.Writer = os.Stdout
			var file *os.File
			if *outDir != "" && !*embedOnly {
				os.MkdirAll(*outDir, 0o755)
				file, err = os.Create(filepath.Join(*outDir, run.Name+".md"))
				if err != nil {
					fatal(err)
				}
				out = io.MultiWriter(os.Stdout, file)
			}
			err := evaluate(ctx, vectors, run, configs, evalOptions{probe: *probe, embedOnly: *embedOnly, indexDir: *indexDir, store: store}, out)
			if file != nil {
				file.Close()
			}
			if err != nil {
				fatal(err)
			}
		}
	}
}

func splitList(s string) []string {
	var out []string
	for _, p := range strings.Split(s, ",") {
		if p = strings.TrimSpace(p); p != "" {
			out = append(out, p)
		}
	}
	return out
}

func fatal(err error) {
	fmt.Fprintln(os.Stderr, "eval:", err)
	os.Exit(1)
}

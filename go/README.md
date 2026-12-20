# local-rag-evals: Go runner

The reference runner: EmbeddingGemma 2 on LiteRT, SQLite (`sqlite-vec` +
FTS5) indexes. Run everything from this folder; datasets are read from
`../data` (override with `-data`). The shared spec is [../SPEC.md](../SPEC.md),
findings are in [../RESULTS.md](../RESULTS.md).

```bash
go run ./cmd/prepare -set scifact        # download + convert BEIR SciFact
go run ./cmd/prepare -set synthetic      # generate resume/job/cover-letter rows
go run ./cmd/prepare -set repos          # fetch public READMEs (needs gh auth)
go run ./cmd/eval -corpus scifact        # sweep + table
go test ./...
```

The first run of a representation embeds every text (about 2 texts/s on an
8-thread laptop CPU), so a full sweep takes hours; `scripts/full-run.sh` runs
everything back to back and writes `results/`.

Everything the eval computes lives in one SQLite file per variant (dataset ×
representation × width): `../.cache/index/<corpus>/<rep>-<dims>d.db`, plus
`keyword.db` for keyword-only rows (`-index` to move the folder). Each file
holds the docs and their FTS5 index, every chunk's exact model input, the
768-d model output and the vector at the file's width, and the queries with
theirs. Vectors start NULL and are written batch by batch as they are
embedded, so an interrupted run resumes; before embedding, the eval collects
every vector already in the dataset's files, so another width or a rerun
embeds nothing twice. `node/` opens and fills the same files.

Upgrading from the old `.cache/vectors.db`: the eval reads it (read only,
`-legacy-cache`) to fill the variant files, so no embedding is redone. Once a
run has built every variant you use, delete it. Findings and recommendations:
[../RESULTS.md](../RESULTS.md).
`-cached-only` builds a report from whatever is already embedded and skips
the rest.

## Layout

| Package | What |
|---|---|
| `embed` | EmbeddingGemma 2 `.litertlm` runner copied from Tangerine (`internal/embeddings`): SentencePiece tokenizer, bundle and TFLite parsers, shortest-fitting encoder signature, `ChunkText` splitter, query prompt. Adds a `Pool` of models for parallel embedding and an exact per-token memo. |
| `vcache` | Vector helpers: the `Key` naming one model input (text, bundle, cut length, variant), float32 blob encoding, `Truncate` (prefix + re-normalise: 512/256/128 are derived, never embedded). Also the old cache, read once to migrate. |
| `index` | One SQLite file per variant, kept on disk: create / reopen by fingerprint, `Fill` vectors, `Missing`; search (`liustack/sqlite` + `ext/vec`): brute-force `vec_distance_cosine` with best chunk per doc (Tangerine's `SearchRepos`), FTS5 `bm25` (Tangerine's `SearchReposText`), CraVfted's all-terms ILIKE. |
| `fusion` | semantic / keyword only, replace (Tangerine), RRF K=60 (CraVfted's `hybrid-rank.ts`), weighted RRF, optional distance cut-off. |
| `metrics` | recall@1/5/10, MRR@10, nDCG@10, latency percentiles. |
| `corpus` | JSONL docs `{id, collection, title, text}` and queries `{id, text, relevant, kind}`; padding with distractors for scale runs. |
| `pipeline` | doc → embedded texts for a representation (prompt, chunking, sequence length); vector lookup through a `Store` (the variant files, `cmd/eval/store.go`), embedding only what is missing. |
| `cmd/prepare` | builds `../data/<set>/`. |
| `cmd/eval` | the sweep: `-corpus`, `-groups`, `-scale`, `-bundles`, `-out`. |

## Models

Bundles are read from the machine-wide folder the apps share,
`os.UserCacheDir()/litert-models`. Nothing is downloaded unless you pass
`-download`, and anything written there goes through a uniquely named part
file and an atomic rename, the same contract the apps follow.

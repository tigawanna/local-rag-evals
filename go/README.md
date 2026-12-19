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
everything back to back and writes `results/`. Vectors are cached in
`.cache/vectors.db`, so a rerun only re-reads them, and an interrupted run
resumes. Findings and recommendations: [RESULTS.md](RESULTS.md).
`-cached-only` builds a report from whatever is already embedded and skips
the rest.

## Layout

| Package | What |
|---|---|
| `embed` | EmbeddingGemma 2 `.litertlm` runner copied from Tangerine (`internal/embeddings`): SentencePiece tokenizer, bundle and TFLite parsers, shortest-fitting encoder signature, `ChunkText` splitter, query prompt. Adds a `Pool` of models for parallel embedding and an exact per-token memo. |
| `vcache` | Full 768-d vectors on disk, keyed by (text hash, bundle, cut length, variant). 512/256/128 are derived by `Truncate` (prefix + re-normalise), never embedded. |
| `index` | One SQLite file per configuration (`liustack/sqlite` + `ext/vec`): brute-force `vec_distance_cosine` with best chunk per doc (Tangerine's `SearchRepos`), FTS5 `bm25` (Tangerine's `SearchReposText`), CraVfted's all-terms ILIKE. |
| `fusion` | semantic / keyword only, replace (Tangerine), RRF K=60 (CraVfted's `hybrid-rank.ts`), weighted RRF, optional distance cut-off. |
| `metrics` | recall@1/5/10, MRR@10, nDCG@10, latency percentiles. |
| `corpus` | JSONL docs `{id, collection, title, text}` and queries `{id, text, relevant, kind}`; padding with distractors for scale runs. |
| `pipeline` | doc → embedded texts for a representation (prompt, chunking, sequence length); cache-first vector lookup. |
| `cmd/prepare` | builds `../data/<set>/`. |
| `cmd/eval` | the sweep: `-corpus`, `-groups`, `-scale`, `-bundles`, `-out`. |

## Models

Bundles are read from the machine-wide folder the apps share,
`os.UserCacheDir()/litert-models`. Nothing is downloaded unless you pass
`-download`, and anything written there goes through a uniquely named part
file and an atomic rename, the same contract the apps follow.

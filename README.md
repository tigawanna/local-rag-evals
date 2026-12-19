# local-rag-evals

Measures on-device search choices before they go into the desktop apps.
CraVfted (resume/job rows) and Tangerine (GitHub repos) both embed with
EmbeddingGemma 2 on LiteRT and search a local SQLite file, but they made
different calls on dims, document prompt, chunking, keyword search and
fusion. This repo runs labelled queries against fixed corpora under each
choice and prints one comparison table per corpus.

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

## The shared search setup

Both apps now implement the same setup. The full spec, the file each value lives in, and the evidence are in [SPEC.md](SPEC.md). In short:

| setting | value | why |
|---|---|---|
| Vector size | **256 dims** (first 256 of 768, normalized again) | Local search should give good-enough results for the least CPU, disk and battery. Against 768d it is a third of the disk and less than half the scan time, for 1–3 points of nDCG@10. 512 is one constant away. |
| Document text | `title: X \| text: Y` | EmbeddingGemma's documented format: ahead of or level with plain text on both datasets (+1.9 on SciFact at 256d). |
| Query text | `task: search result \| query: Q` | The model's query prompt. |
| Long documents | 512-token chunks with 64-token overlap; best chunk per document | Text after the first window would otherwise never be found. |
| Keyword list | **All words must match** when fused; any word when it is the only answer | A loose any-word list hurts fusion: −8 points on SciFact, −13 on synthetic. An all-words list stays quiet for sentences and wins on names. |
| Fusion | **RRF, K = 60** | Best on both datasets (0.842 SciFact, 0.951 synthetic). Replace scores 0.838 and 0.906, because it ignores exact-name matches. |
| Cut-off | Drop semantic hits further than **0.45** cosine distance | Removes nothing in the measured results; a guard for queries with no answer in the library. |

Change a value in both apps together. Each app's settings file points to the other's.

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
| `cmd/prepare` | builds `data/<set>/`. |
| `cmd/eval` | the sweep: `-corpus`, `-groups`, `-scale`, `-bundles`, `-out`. |

## Data

Each dataset is `data/<name>/docs.jsonl` + `queries.jsonl` (plus
`distractors.jsonl` for scale runs). Query `kind` is one of `exact-name`,
`keyword`, `paraphrase`, `vague`, and the tables break nDCG down by kind.
The format is plain JSONL so a later TypeScript/WASM runner can read it.

- **scifact**: BEIR SciFact test split (5,183 abstracts, 300 claims), to
  check the pipeline against published MTEB numbers. Downloaded, not committed.
- **synthetic**: 192 job posts, resumes and cover letters in 16 roles, with
  114 queries, plus 50k distractor rows. Generated from a fixed seed; the
  labelled rows and distractors use disjoint roles, skills, companies and
  surnames, so padding never adds an unlabelled relevant doc.
- **repos**: 144 well-known public repositories (description, language,
  topics, README, as Tangerine builds its document), 100 hand-labelled
  queries. Raw API responses are cached in `data/raw/repos/`.

## Models

Bundles are read from the machine-wide folder the apps share,
`os.UserCacheDir()/litert-models`. Nothing is downloaded unless you pass
`-download`, and anything written there goes through a uniquely named part
file and an atomic rename, the same contract the apps follow.

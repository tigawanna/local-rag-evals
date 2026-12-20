# local-rag-evals

Measures on-device search choices before they go into the desktop apps.
CraVfted (resume/job rows) and Tangerine (GitHub repos) both embed with
EmbeddingGemma 2 on LiteRT and search a local SQLite file, but they made
different calls on dims, document prompt, chunking, keyword search and
fusion. This repo runs labelled queries against fixed corpora under each
choice and prints one comparison table per corpus.

## Repo layout

This is a monorepo: one runner per language, all reading the same datasets
and measured against the same spec, so results compare across runtimes.

| Path | What |
|---|---|
| [`go/`](go/) | Go runner (LiteRT + SQLite): the reference implementation. See [go/README.md](go/README.md). |
| [`node/`](node/) | Node runner (Drizzle + better-sqlite3 + sqlite-vec): the same queries, on the index files the Go eval keeps. See [node/README.md](node/README.md). |
| `data/` | Shared datasets (JSONL), language-agnostic. |
| [SPEC.md](SPEC.md) | The shared search setup every runner and app follows. |
| [RESULTS.md](RESULTS.md) | Findings from the Go runner. |

A WASM runner can go in a sibling `wasm/` folder. Runners read `../data`.
Everything the eval computes is kept in one SQLite file per variant,
`.cache/index/<corpus>/<rep>-<dims>d.db` (`keyword.db` for keyword-only rows):
docs, FTS5 index, every chunk's model input with its 768-d and truncated
vectors, the queries with theirs, and meta. There is no separate vector
cache: any runner can open a file, search it, or embed its missing rows into
it.

Tasks run through [Turborepo](https://turborepo.com) on a pnpm workspace;
`go/package.json` wraps the Go commands:

```bash
pnpm install
pnpm test        # go test + node --test
pnpm typecheck   # go vet + tsc
```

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

## Data

Each dataset is `data/<name>/docs.jsonl` + `queries.jsonl` (plus
`distractors.jsonl` for scale runs). Query `kind` is one of `exact-name`,
`keyword`, `paraphrase`, `vague`, and the tables break nDCG down by kind.
The format is plain JSONL so every runner (Go, Node.js, WASM) reads the same files.

- **scifact**: BEIR SciFact test split (5,183 abstracts, 300 claims), to
  check the pipeline against published MTEB numbers. Downloaded, not committed.
- **synthetic**: 192 job posts, resumes and cover letters in 16 roles, with
  114 queries, plus 50k distractor rows. Generated from a fixed seed; the
  labelled rows and distractors use disjoint roles, skills, companies and
  surnames, so padding never adds an unlabelled relevant doc.
- **repos**: 144 well-known public repositories (description, language,
  topics, README, as Tangerine builds its document), 100 hand-labelled
  queries. Raw API responses are cached in `data/raw/repos/`.

Datasets are built by the Go runner: `cd go && go run ./cmd/prepare -set <name>`.

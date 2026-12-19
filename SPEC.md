# Shared search spec (CraVfted + Tangerine)

Both apps implement this setup. The values are named constants with the same names and comments in each app:

| | CraVfted | Tangerine |
|---|---|---|
| Settings file | `apps/desktop/internal/embeddings/dims.go` | `apps/wails-desktop/internal/repoingest/search_settings.go` |
| Fusion code | `frontend/src/modules/global-search/hybrid-rank.ts`, `packages/ai-chat/src/tools/semantic-search/fuse.ts` | `internal/repoingest/search_fuse.go` |

To change a setting, change it in both apps and in the `Shared spec` row of the eval (`go/cmd/eval/configs.go`, `sharedMaxDistance`). Then re-run from `go/`:

```bash
.cache/eval -corpus scifact,synthetic -cached-only -out results
```

## Settings

| setting | value | where it lives |
|---|---|---|
| Model | EmbeddingGemma 2, 270m text tower (440m/740m share it), shared `litert-models` folder | model manager (both) |
| Window | 512 tokens; the shortest encoder signature that fits runs | `SequenceLength` (both) |
| **Dims** | **256**: the first 256 of 768 values, normalized again | `Dims` (both); part of the model key |
| Document text | `title: <title> \| text: <body>`; `title: none` when there is no separate title | CraVfted `documentText`; Tangerine's store document |
| Query text | `task: search result \| query: <query>` | `embedLocked` (both) |
| Long documents | 512-token chunks with 64-token overlap; a document ranks by its best chunk | `ChunkDocument` in both apps (same `splitText`), title head on every chunk |
| Keyword list, fused | Every word must match (all-words) | CraVfted palette: AppDb ILIKE; CraVfted assistant: `match: "all"`; Tangerine: `SearchReposTextAll` (FTS5 bm25, terms joined by AND) |
| Keyword list, alone | Any word counts | CraVfted assistant without a model: `match: "any"`; Tangerine `SearchText`, the fallback when nothing else matched |
| Fusion | RRF, K = 60, semantic list first | `hybrid-rank.ts` / `fuse.ts` / `search_fuse.go` |
| Cut-off | Drop semantic hits with cosine distance > **0.45** | `MaxDistance` (both) |
| Model key | `<model>@<dims>[+doc format]`; changing either re-embeds in the background | CraVfted `embeddinggemma-2@256+doc2`, Tangerine `embeddinggemma-2-v2@256+doc2` |

## Why each value

Numbers are nDCG@10 from [RESULTS.md](RESULTS.md). SciFact has 300 real paraphrase queries over 5,183 science abstracts. Synthetic has 114 queries (exact-name, keyword, paraphrase, vague) over 192 resume, job and cover-letter rows.

**256 dims.** This is local search on the user's own machine. What matters is good-enough results for the least CPU, disk and battery, not the last point of precision.

| | 768d | 512d | 256d |
|---|---|---|---|
| SciFact, semantic only | 0.838 | 0.837 | 0.826 |
| Synthetic, semantic only | 0.906 | 0.890 | 0.854 |
| Shared setup with fusion (SciFact / synthetic) | 0.842 / 0.951 | — | 0.828 / 0.924 |

- 256d takes a third of the disk and less than half the scan time: 16 ms against 39 ms over 5.6k chunks.
- With fusion, 256d costs 1–3 points.
- If quality isn't good enough in use, set `Dims` to 512 in both apps. The model key changes and both apps re-embed in the background.

**Document prompt.** Google's model card documents this format.
- Against plain `title\ntext`, it is ahead or level everywhere: SciFact +2.4 at 768d and +1.9 at 256d, synthetic +1.8 at 768d and a tie at 256d.
- It helps most on exact-name queries: synthetic 0.881 against 0.817 at 256d.
- It costs about 10 tokens per document.

**All-words keyword list, fused by RRF.** This decision mattered most, and the two apps had each got half of it right:

| | SciFact | Synthetic |
|---|---|---|
| RRF with all-words keyword list | **0.842** | **0.951** |
| CraVfted: RRF with ILIKE (also all-words) | 0.840 | 0.949 |
| Tangerine: replace (semantic only, in effect) | 0.838 | 0.906 |
| RRF with any-word bm25 | 0.757 | 0.774 |

- An any-word list matches a word or two of a sentence-style query and pushes good semantic hits down. It cost 8 points on SciFact and 13 on synthetic.
- An all-words list stays silent for sentences and speaks up for names and exact terms: synthetic exact-name 0.988, keyword 1.000.
- Replace never uses the keyword list once semantic search returns anything, so it misses the exact-name gain: 0.912 against 0.988.
- When words are the whole answer (no model, the web build, Tangerine's instant first phase), any-word stays, because all-words would return nothing for a sentence.

**Cut-off 0.45.**
- None of the thresholds from 0.40 to 0.55 changes a single measured result at 256d. All top-10 hits on both datasets are closer than that.
- 0.35 starts to cut relevant hits: −1 point on synthetic.
- The 0.4–0.7 thresholds first proposed were looser and never fired.
- So 0.45 removes nothing we measured. It is there for queries with no answer in the library, where the nearest hits are unrelated. Those queries are **not in the benchmark yet**. The value is a guard, not a tuned number.

**Chunking at 512 with 1/8 overlap.**
- Without it, everything after the first 512 tokens is invisible to search.
- Tangerine chunks its READMEs; CraVfted chunks long rows (job descriptions, cover letters, resumes).
- Both apps put `title: X | text: ` in front of every chunk, so each chunk says which row or repo it belongs to. Not measured yet (`-corpus repos` would), but it is the model's documented document format, and a chunk without it reads as a document with no title.
- On SciFact, only 7% of documents go over the window, so the effect couldn't be measured.

## Differences kept on purpose

The apps differ in what they search and how the search is used, so some details stay different:

- **CraVfted palette keyword search runs in the frontend** (AppDb ILIKE over 12 collections, instant as you type). Tangerine's runs in Go (FTS5 over one repos table). Both give the all-words property, which is what the eval rewards: 0.949 against 0.951. bm25 ordering would only re-order rows that match every word.
- **Tangerine shows text hits first and replaces them with the fused list.** CraVfted shows keyword hits and fuses semantic hits in once typing pauses. Same result, different pacing, because Tangerine's text phase uses Go's FTS5.
- **Tangerine's instant phase is any-word.** It is a preview while the query is still being typed, and it is never fused.

## Not done (follow-ups)

- **Measure title on every chunk.** Both apps do it now; the embedding run stopped before the representation that measures it (`-corpus repos`).
- **No-answer queries** to tune `MaxDistance`, and the 440m/740m bundle check.
- **One shared Go module** for `embed`, `index` and `fusion`, imported by both apps, so the constants can't drift.

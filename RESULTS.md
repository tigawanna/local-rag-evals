# Results, 2026-12-19

The full sweep (`go/scripts/full-run.sh`) was stopped after about 2 h. Everything below comes from the vectors cached by then, built with `-cached-only`. Full tables: [go/results/scifact.md](go/results/scifact.md) and [go/results/synthetic.md](go/results/synthetic.md). The settings this led to are in [SPEC.md](SPEC.md).

| dataset | docs | queries | representations embedded |
|---|---|---|---|
| SciFact (BEIR) | 5,183 abstracts | 300, all paraphrase | prompt + chunks (Tangerine), raw without chunks (CraVfted) |
| Synthetic | 192 resume/job/letter rows | 114: 32 exact-name, 32 keyword, 32 paraphrase, 18 vague | the same two |

**Not reached:**
- The GitHub README set.
- The 1k/10k/50k scale runs.
- The 440m/740m bundle check.
- Title on every chunk.
- Seqlen 1024.
- Prompt without chunks.

Model: EmbeddingGemma 2, 270m bundle, window 512, on 8 CPUs.

## Sanity check

| | SciFact nDCG@10 |
|---|---|
| This harness, 768d, prompt + chunks | **0.838** (R@10 0.919) |
| MTEB, `google/embeddinggemma-300m` (first generation) | 0.787 |
| MTEB, `google/embeddinggemma-2` | not published for SciFact |

That is 5 points above the older model's published score. On the BEIR tasks EG2 does publish, it is level with or below the 300m model, so our number is somewhat high. Recall (313 of 339 relevant pairs in the top 10) suggests the qrels and metric are wired correctly. Re-check once an EG2 SciFact score exists.

## Findings (nDCG@10, SciFact / synthetic)

**The apps as shipped before this change.**

| | SciFact | synthetic | exact-name | keyword | paraphrase | vague |
|---|---|---|---|---|---|---|
| CraVfted (256d, raw, no chunks, ILIKE, RRF) | 0.807 | 0.949 | 0.982 | 0.997 | 0.875 | 0.936 |
| Tangerine (768d, prompt, chunks, bm25, replace) | 0.838 | 0.906 | 0.912 | 0.918 | 0.862 | 0.957 |
| **Shared spec** (256d, prompt, chunks, all-words, RRF, cut 0.45) | **0.828** | **0.924** | 0.988 | 0.997 | 0.814 | 0.873 |
| Same at 768d (no cut) | 0.842 | 0.951 | 0.988 | 1.000 | 0.862 | 0.957 |

**Dims.** At 768/512/256/128d, semantic only:

| | 768d | 512d | 256d | 128d |
|---|---|---|---|---|
| SciFact | 0.838 | 0.837 | 0.826 | 0.780 |
| Synthetic | 0.906 | 0.890 | 0.854 | 0.729 |
| Scan time, SciFact (ms) | 39 | 33 | 16 | 12 |

Fusion recovers most of the 256d loss on names and keywords. We chose 256d for the local CPU, disk and battery budget.

**Doc prompt vs raw `title\ntext`.**

| | 768d | 256d |
|---|---|---|
| SciFact | 0.838 vs 0.814 | 0.826 vs 0.807 |
| Synthetic | 0.906 vs 0.888 | 0.854 vs 0.855 |

On synthetic at 256d, the prompt helps exact-name queries (0.881 vs 0.817) and costs on paraphrase (0.814 vs 0.875) and vague (0.873 vs 0.936). In a fused system the keyword list already covers names, so CraVfted's old raw-text setup scores **2.5 points above the shared spec on synthetic** (0.949 vs 0.924). It scores 2.1 points below on SciFact. The prompt was kept: it is the documented format, and it wins on the real benchmark. Synthetic has only 50 paraphrase/vague queries, and they were generated from templates. This is the most debatable call in the spec.

**Keyword method, alone.**

| | SciFact | synthetic | exact-name | keyword | paraphrase | vague |
|---|---|---|---|---|---|---|
| ILIKE, all words (CraVfted) | 0.007 | 0.551 | 0.962 | 1.000 | 0 | 0 |
| FTS5 bm25, any word (Tangerine) | 0.671 | 0.611 | 0.948 | 1.000 | 0.075 | 0.272 |
| FTS5 bm25, all words | 0.025 | 0.554 | 0.973 | 1.000 | 0 | 0 |

**Fusion, 768d.**

| | SciFact | synthetic |
|---|---|---|
| Semantic only / replace | 0.838 | 0.906 |
| RRF + any-word bm25 | 0.757 | 0.774 |
| Weighted RRF 2:1 + any-word bm25 | 0.775 | 0.810 |
| RRF + ILIKE | 0.840 | 0.949 |
| **RRF + all-words bm25** | **0.842** | **0.951** |

An any-word list scores better alone, but it ranks loose partial matches that drag the fused list down. An all-words list scores worse alone, and it is the right partner for fusion.

**Cut-off.**
- At 768d, every top-10 hit on SciFact is within distance 0.30. Relevant hits have a median of 0.155; non-relevant hits, 0.221.
- On synthetic the two overlap: 0.310 against 0.305.
- At 256d, cut-offs from 0.40 to 0.55 change nothing on either set. 0.35 costs 1 point on synthetic.
- The 0.4–0.7 thresholds first proposed for the apps never fired at 768d.
- The spec's 0.45 is a guard for no-answer queries, which the benchmark doesn't contain yet.

**Cost.**
- Embedding runs at 1.5 docs/s for ~300-token documents, and 6–8/s for ~85-token rows (4 models × 2 threads).
- A query embed takes p50 240–260 ms, the largest part of search latency.
- A brute-force scan over 5.6k chunks takes 16 ms at 256d.
- Extrapolating linearly, about 0.2 s at 50k chunks. Not measured.

## Changes made to the apps

Neither repo is committed.

**CraVfted:**
- The doc prompt (`documentPrefix`), with `DocFormat` in the model key, so all rows re-embed once.
- Chunking: rows longer than 512 tokens become overlapping chunks (`chunk.go`, Tangerine's `splitText`), each with the title prefix. They are stored in a new `store_embedding_chunks` table; the old one-vector-per-row `store_embeddings` table is dropped. Search ranks a row by its closest chunk. Model key `+doc2`.
- The `MaxDistance` cut-off.
- The search query is sent to SQLite as a blob instead of JSON.
- `Service.Search` takes `collections`, fixing the assistant filter bug: filtering after a global top 30 lost small collections. Bindings were regenerated.
- The assistant's words list requires every word when it is fused with meaning hits.

**Tangerine:**
- Vectors cut to 256d. The model key gains `@256`, so `EmbedMissing` re-embeds on start.
- The `MaxDistance` cut-off.
- `Search` now fuses semantic hits with `SearchReposTextAll` by RRF, instead of replacing.
- The `title: … | text: ` head on every chunk, not only the first (`ChunkDocument`, `DocFormat` `+doc2` in the model key), matching CraVfted.

**Both:** the settings live in one file per app, each pointing to the other (see SPEC.md).

## Finishing the run

```bash
.cache/eval -corpus scifact -embed-only        # remaining SciFact representations, ~30 min
.cache/eval -corpus repos -embed-only          # long READMEs: chunking and title-on-every-chunk
.cache/eval -corpus synthetic -bundles 440m,740m -download
.cache/eval -corpus scifact,synthetic,repos -out results
```

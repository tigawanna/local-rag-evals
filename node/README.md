# local-rag-evals: Node runner

The eval in Node: [Drizzle](https://orm.drizzle.team) on `better-sqlite3`
with the `sqlite-vec` extension. It opens the SQLite variant files the Go
eval keeps, `../.cache/index/<corpus>/<rep>-<dims>d.db`, and runs the same
queries on them. Each file holds `docs`, `docs_fts`, `chunks` (exact model
input, 768-d vector, vector at the file's width), `queries` (same) and
`meta`. Go creates the files and owns the layout, so there's no Drizzle
config and no migrations here.

Node has no embedder yet, but the files are ready for one:
`SearchIndex.open(path, { write: true })`, then `pending()` lists the rows
without a vector (text + cut length) and `fill()` stores 768-d vectors the
way Go does (full vector plus the truncated one).

```bash
# from go/: the eval writes (and keeps) one index file per variant
go run ./cmd/eval -corpus synthetic,scifact -groups dims -cached-only

# from node/ (Node ≥ 23.6 runs the .ts files directly)
node src/eval.ts --corpus synthetic,scifact
node --test 'src/**/*.test.ts'
```

| File | What |
|---|---|
| `src/schema.ts` | Drizzle tables matching the Go-written file: `docs`, `chunks` (float32 blobs), FTS5 `docs_fts`, `queries`, `meta`. |
| `src/db.ts` | `SearchIndex`: `open`, `queries`, `meta`, `pending` / `fill` (vectors), `semantic` (best chunk per doc, `vec_distance_cosine` in a CTE), `bm25` / `bm25All` (FTS5), `ilike` (CraVfted's all-terms search). |
| `src/fusion.ts` | semantic / keyword only, replace, RRF K=60, distance cut-off. |
| `src/metrics.ts` | recall@1/5/10, MRR@10, nDCG@10, percentiles. |
| `src/eval.ts` | the CLI: a few rows of the Go sweep, Go's row names. |

On SciFact and synthetic every row matched the Go report to three decimals
(checked before the move to variant files; rerun both evals to confirm).

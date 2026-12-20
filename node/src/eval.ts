// Replays the labelled queries of a dataset against the SQLite index files
// the Go eval keeps, one per variant (../.cache/index/<corpus>/<rep>-<dims>d.db), through Drizzle, and prints one table.
//
//   cd go && go run ./cmd/eval -corpus synthetic -cached-only   # writes the files
//   cd node && node src/eval.ts --corpus synthetic
import { join } from "node:path";
import { parseArgs } from "node:util";

import { count } from "drizzle-orm";

import { docs } from "./schema.ts";
import { ILIKE_PER_COLLECTION, SearchIndex, type Hit } from "./db.ts";
import { fuse, type FuseOptions } from "./fusion.ts";
import { mean, percentile, score, type Scores } from "./metrics.ts";

type Keyword = "none" | "bm25" | "bm25-all" | "ilike";
// dims picks the variant file; keyword-only rows use the 256 one (the docs
// and FTS tables are the same in every file).
type Config = { name: string; dims: 768 | 256; semantic: boolean; keyword: Keyword; fusion: FuseOptions };

// Depth of each list before fusion, as in go/cmd/eval/configs.go.
const SEMANTIC_DEPTH = 100;
const KEYWORD_DEPTH = 100;
// SPEC.md's cut-off (cosine distance at 256d).
const SHARED_MAX_DISTANCE = 0.45;

// A few rows of the Go sweep, enough to check the two runners agree and to
// show each retriever on its own. Names match the Go report.
const CONFIGS: Config[] = [
  { name: "semantic 768d", dims: 768, semantic: true, keyword: "none", fusion: { method: "semantic" } },
  { name: "semantic 256d", dims: 256, semantic: true, keyword: "none", fusion: { method: "semantic" } },
  { name: "FTS5 bm25 (Tangerine)", dims: 256, semantic: false, keyword: "bm25", fusion: { method: "keyword" } },
  { name: "FTS5 bm25, every word must match", dims: 256, semantic: false, keyword: "bm25-all", fusion: { method: "keyword" } },
  { name: "ILIKE, 8 per collection, id order (CraVfted)", dims: 256, semantic: false, keyword: "ilike", fusion: { method: "keyword" } },
  { name: "Tangerine today (768d, prompt, chunks, bm25, replace)", dims: 768, semantic: true, keyword: "bm25", fusion: { method: "replace" } },
  {
    name: "Shared spec (256d, prompt, chunks, bm25 all-words, RRF, cut 0.45)",
    dims: 256,
    semantic: true,
    keyword: "bm25-all",
    fusion: { method: "rrf", maxDistance: SHARED_MAX_DISTANCE },
  },
];

type Result = { cfg: Config; scores: Scores; latencies: number[] };

function run(idx: SearchIndex, cfg: Config): Result {
  const all: Scores[] = [];
  const latencies: number[] = [];
  for (const q of idx.queries()) {
    const start = performance.now();
    const sem: Hit[] = cfg.semantic ? idx.semantic(q.embedding, SEMANTIC_DEPTH) : [];
    let kw: Hit[] = [];
    if (cfg.keyword === "bm25") kw = idx.bm25(q.text, KEYWORD_DEPTH);
    else if (cfg.keyword === "bm25-all") kw = idx.bm25All(q.text, KEYWORD_DEPTH);
    else if (cfg.keyword === "ilike") kw = idx.ilike(q.text, ILIKE_PER_COLLECTION);
    const ranked = fuse(kw, sem, { ...cfg.fusion, limit: 10 });
    latencies.push(performance.now() - start);
    all.push(score(ranked, q.relevant));
  }
  return { cfg, scores: mean(all), latencies };
}

const { values } = parseArgs({
  options: {
    corpus: { type: "string", default: "synthetic" },
    index: { type: "string", default: "../.cache/index" },
  },
});

// The shared spec's document representation (SPEC.md), as Go names its files.
const REP = "270m-512-prompt-chunk-on";

const f = (x: number) => x.toFixed(3);
for (const name of values.corpus.split(",").map((s) => s.trim()).filter(Boolean)) {
  const files = new Map<number, SearchIndex>();
  try {
    for (const dims of [768, 256]) files.set(dims, SearchIndex.open(join(values.index, name, `${REP}-${dims}d.db`)));
  } catch (err) {
    console.error(`${name}: ${(err as Error).message}\nRun: cd go && go run ./cmd/eval -corpus ${name} -groups dims -cached-only`);
    process.exit(1);
  }
  const m = files.get(256)!.meta();
  const first = files.get(256)!;
  const docCount = first.db.select({ n: count() }).from(docs).get()!.n;
  console.log(`\n## ${name} (node, drizzle + better-sqlite3 + sqlite-vec)\n`);
  console.log(`${docCount} docs, ${first.queries().length} queries, ${m.rep}, files: ${values.index}/${name}/${REP}-{768,256}d.db\n`);
  console.log("| config | R@1 | R@5 | R@10 | MRR@10 | nDCG@10 | p50 ms | p95 ms |");
  console.log("|---|---|---|---|---|---|---|---|");
  for (const cfg of CONFIGS) {
    const { scores: s, latencies } = run(files.get(cfg.dims)!, cfg);
    console.log(
      `| ${cfg.name} | ${f(s.recall1)} | ${f(s.recall5)} | ${f(s.recall10)} | ${f(s.mrr10)} | **${f(s.ndcg10)}** | ${percentile(latencies, 50).toFixed(1)} | ${percentile(latencies, 95).toFixed(1)} |`,
    );
  }
  for (const idx of files.values()) idx.close();
}

// Scores ranked lists against relevance labels (go/metrics).
export type Scores = { recall1: number; recall5: number; recall10: number; mrr10: number; ndcg10: number };

const zero = (): Scores => ({ recall1: 0, recall5: 0, recall10: 0, mrr10: 0, ndcg10: 0 });

// score rates one ranked list with binary relevance: nDCG gain 1 per
// relevant doc, recall@k the share of relevant docs in the top k.
export function score(ranked: string[], relevant: string[]): Scores {
  const rel = new Set(relevant);
  const s = zero();
  if (rel.size === 0) return s;
  let dcg = 0;
  for (let i = 0; i < ranked.length && i < 10; i++) {
    if (!rel.has(ranked[i]!)) continue;
    if (s.mrr10 === 0) s.mrr10 = 1 / (i + 1);
    dcg += 1 / Math.log2(i + 2);
    if (i < 1) s.recall1++;
    if (i < 5) s.recall5++;
    s.recall10++;
  }
  s.recall1 /= rel.size;
  s.recall5 /= rel.size;
  s.recall10 /= rel.size;
  let ideal = 0;
  for (let i = 0; i < rel.size && i < 10; i++) ideal += 1 / Math.log2(i + 2);
  s.ndcg10 = dcg / ideal;
  return s;
}

export function mean(all: Scores[]): Scores {
  const m = zero();
  if (all.length === 0) return m;
  for (const s of all) for (const k of Object.keys(m) as (keyof Scores)[]) m[k] += s[k];
  for (const k of Object.keys(m) as (keyof Scores)[]) m[k] /= all.length;
  return m;
}

// percentile by nearest rank, p in 0–100.
export function percentile(values: number[], p: number): number {
  if (values.length === 0) return NaN;
  const sorted = [...values].sort((a, b) => a - b);
  const rank = Math.ceil((p / 100) * sorted.length) - 1;
  return sorted[Math.max(0, Math.min(rank, sorted.length - 1))]!;
}

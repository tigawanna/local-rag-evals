// Merges keyword and semantic hit lists into the one ranked list a search
// box shows (go/fusion).
import type { Hit } from "./db.ts";

export type Method = "semantic" | "keyword" | "replace" | "rrf";

// The usual RRF constant: damps the gap between rank 1 and rank 2.
export const K = 60;

export type FuseOptions = { method: Method; maxDistance?: number; limit?: number };

// cut drops semantic hits farther than maxDistance (0 or unset = keep all).
export function cut(semantic: Hit[], maxDistance = 0): Hit[] {
  return maxDistance > 0 ? semantic.filter((h) => h.distance <= maxDistance) : semantic;
}

export function fuse(keyword: Hit[], semantic: Hit[], opts: FuseOptions): string[] {
  semantic = cut(semantic, opts.maxDistance);
  let out: string[];
  switch (opts.method) {
    case "semantic":
      out = semantic.map((h) => h.docId);
      break;
    case "keyword":
      out = keyword.map((h) => h.docId);
      break;
    case "replace":
      out = (semantic.length > 0 ? semantic : keyword).map((h) => h.docId);
      break;
    case "rrf":
      out = rrf(keyword, semantic);
      break;
  }
  return opts.limit ? out.slice(0, opts.limit) : out;
}

// rrf mirrors CraVfted's hybrid-rank.ts: each list adds 1/(K+rank) per hit;
// semantic hits go in first, so on a tie the semantic order wins (JS sort is
// stable).
function rrf(keyword: Hit[], semantic: Hit[]): string[] {
  const score = new Map<string, number>();
  const add = (hits: Hit[]) => {
    const seen = new Set<string>();
    hits.forEach((h, rank) => {
      if (seen.has(h.docId)) return;
      seen.add(h.docId);
      score.set(h.docId, (score.get(h.docId) ?? 0) + 1 / (K + rank + 1));
    });
  };
  add(semantic);
  add(keyword);
  return [...score.keys()].sort((a, b) => score.get(b)! - score.get(a)!);
}

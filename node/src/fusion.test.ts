import assert from "node:assert/strict";
import { test } from "node:test";

import { fuse } from "./fusion.ts";
import { score } from "./metrics.ts";

const hits = (...ids: string[]) => ids.map((docId, i) => ({ docId, distance: i * 0.2 }));

test("rrf lifts docs both lists agree on; ties keep semantic order", () => {
  assert.deepEqual(fuse(hits("x", "y"), hits("a", "x"), { method: "rrf" }), ["x", "a", "y"]);
  assert.deepEqual(fuse([], hits("a", "b"), { method: "rrf" }), ["a", "b"]);
});

test("cut-off drops far semantic hits; replace falls back to keywords", () => {
  assert.deepEqual(fuse([], hits("a", "b", "c"), { method: "semantic", maxDistance: 0.25 }), ["a", "b"]);
  assert.deepEqual(fuse(hits("k"), hits("a", "b"), { method: "replace" }), ["a", "b"]);
  assert.deepEqual(fuse(hits("k"), [], { method: "replace" }), ["k"]);
  assert.deepEqual(fuse([], hits("a", "b", "c"), { method: "semantic", limit: 2 }), ["a", "b"]);
});

test("score: recall, MRR and nDCG with binary relevance", () => {
  const s = score(["x", "a", "y", "b"], ["a", "b"]);
  assert.equal(s.recall1, 0);
  assert.equal(s.recall5, 1);
  assert.equal(s.mrr10, 0.5);
  const dcg = 1 / Math.log2(3) + 1 / Math.log2(5);
  assert.ok(Math.abs(s.ndcg10 - dcg / (1 + 1 / Math.log2(3))) < 1e-12);
  assert.equal(score(["a"], []).ndcg10, 0);
});

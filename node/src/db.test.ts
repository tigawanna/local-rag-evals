// Runs against the index file the Go eval keeps for the synthetic set:
//   cd go && go run ./cmd/eval -corpus synthetic -groups dims -cached-only
import assert from "node:assert/strict";
import { copyFileSync, existsSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, describe, test } from "node:test";
import { fileURLToPath } from "node:url";

import { decode, encode, ftsQuery, SearchIndex, truncate } from "./db.ts";

test("ftsQuery quotes every word as a prefix term", () => {
  assert.equal(ftsQuery("Site-Reliability  engineer 2024!"), '"Site"* OR "Reliability"* OR "engineer"* OR "2024"*');
  assert.equal(ftsQuery("  ?! "), "");
});

test("truncate keeps a unit-length prefix", () => {
  const v = truncate(Float32Array.from([3, 4, 12]), 2);
  assert.deepEqual([...v], [Math.fround(0.6), Math.fround(0.8)]);
});

test("encode/decode round-trip float32 blobs", () => {
  const v = Float32Array.from([0.5, -1.25, 3e-8]);
  assert.deepEqual(decode(encode(v)), v);
});

// RAG_TEST_INDEX points the tests at another synthetic 256d variant file.
const path = process.env.RAG_TEST_INDEX ?? fileURLToPath(new URL("../../.cache/index/synthetic/270m-512-prompt-chunk-on-256d.db", import.meta.url));
const missing = existsSync(path) ? false : `${path} missing: run the Go eval on synthetic first`;

describe("Go-written synthetic index", { skip: missing }, () => {
  const idx = missing ? undefined : SearchIndex.open(path);
  after(() => idx?.close());

  test("meta, dims and queries come from the file", () => {
    assert.equal(idx!.dims, 256);
    const m = idx!.meta();
    assert.deepEqual([m.dataset, m.rep, m.bundle, m.dims], ["synthetic", "270m/512/prompt/chunk-on", "270m", "256"]);
    assert.deepEqual(idx!.pending(), []);
    const qs = idx!.queries();
    assert.equal(qs.length, 114);
    assert.equal(qs[0]!.id, "syn-001");
    assert.deepEqual(qs[0]!.relevant, ["job-125"]);
    assert.equal(qs[0]!.embedding.length, 256);
    assert.equal(qs[0]!.input, "task: search result | query: " + qs[0]!.text);
  });

  test("semantic: best match first, distances ascending, k respected", () => {
    const q = idx!.queries()[0]!;
    const hits = idx!.semantic(q.embedding, 5);
    assert.equal(hits.length, 5);
    for (let i = 1; i < hits.length; i++) assert.ok(hits[i]!.distance >= hits[i - 1]!.distance);
    assert.throws(() => idx!.semantic(q.embedding.slice(0, 128), 5), /dims/);
  });

  test("keyword retrievers find an exact company name", () => {
    // syn-001 is "Saffron Systems" → job-125.
    assert.ok(idx!.bm25All("Saffron Systems", 10).some((h) => h.docId === "job-125"));
    assert.ok(idx!.ilike("saffron systems", 8).some((h) => h.docId === "job-125"));
    assert.deepEqual(idx!.bm25All("saffron zzzunknownzzz", 10), []);
    assert.deepEqual(idx!.ilike("   ", 8), []);
  });
  test("fill: a row emptied in a copy is pending, and filling it restores search", () => {
    const copy = join(mkdtempSync(join(tmpdir(), "rag-")), "copy.db");
    copyFileSync(path, copy);
    const rw = SearchIndex.open(copy, { write: true });
    try {
      const q = rw.queries()[0]!;
      const before = rw.semantic(q.embedding, 10);
      const full = decode(rw.sqlite.prepare("SELECT embedding_768 FROM chunks WHERE rowid = 1").pluck().get() as Buffer);
      rw.sqlite.exec("UPDATE chunks SET embedding = NULL, embedding_768 = NULL WHERE rowid = 1");
      assert.deepEqual(rw.pending().map((p) => [p.table, p.rowid]), [["chunks", 1]]);
      assert.ok(rw.pending()[0]!.text.startsWith("title: "));
      assert.throws(() => rw.fill([{ table: "chunks", rowid: 1, vector: full.slice(0, 256) }]), /768/);
      rw.fill([{ table: "chunks", rowid: 1, vector: full }]);
      assert.deepEqual(rw.pending(), []);
      assert.deepEqual(rw.semantic(q.embedding, 10), before);
    } finally {
      rw.close();
    }
  });
});

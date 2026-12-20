// Opens a variant file the Go eval keeps and works with it through Drizzle on
// better-sqlite3 + sqlite-vec: the Node twin of go/index/index.go. Queries
// are kept in step with the Go ones so both runners score the same, and
// fill() writes vectors in the same format Go does.
import Database from "better-sqlite3";
import { and, asc, eq, isNotNull, isNull, min, or, sql, type SQL } from "drizzle-orm";
import { drizzle, type BetterSQLite3Database } from "drizzle-orm/better-sqlite3";
import * as sqliteVec from "sqlite-vec";

import * as schema from "./schema.ts";
import { chunks, docs, docsFts, meta, queries } from "./schema.ts";

export type Hit = { docId: string; distance: number };

// CraVfted's HIT_LIMIT for keyword search.
export const ILIKE_PER_COLLECTION = 8;

// encode is the blob sqlite-vec reads: little-endian float32.
export function encode(v: Float32Array): Buffer {
  const buf = Buffer.alloc(v.length * 4);
  v.forEach((x, i) => buf.writeFloatLE(x, i * 4));
  return buf;
}

export function decode(buf: Buffer): Float32Array {
  const v = new Float32Array(buf.byteLength / 4);
  for (let i = 0; i < v.length; i++) v[i] = buf.readFloatLE(i * 4);
  return v;
}

// Width of the model output stored in embedding_768.
export const FULL_DIMS = 768;

// truncate keeps the first n numbers and rescales them to unit length, the
// Matryoshka cut (go/vcache.Truncate): sum in float64, scale in float32.
export function truncate(v: Float32Array, n: number): Float32Array {
  const cut = v.slice(0, Math.min(n, v.length));
  let sum = 0;
  for (const x of cut) sum += x * x;
  if (sum === 0) return cut;
  const scale = Math.fround(1 / Math.sqrt(sum));
  for (let i = 0; i < cut.length; i++) cut[i] = Math.fround(cut[i]! * scale);
  return cut;
}

// A row that still needs a vector: embed `text` (cut at `cut` tokens, or
// whole when 0) and pass the 768-d result to fill().
export type Pending = { table: "chunks" | "queries"; rowid: number; text: string; cut: number };

export class SearchIndex {
  readonly sqlite: Database.Database;
  readonly db: BetterSQLite3Database<typeof schema>;
  readonly dims: number;

  private constructor(sqlite: Database.Database) {
    this.sqlite = sqlite;
    this.db = drizzle({ client: sqlite, schema });
    this.dims = Number(this.meta().dims ?? 0);
  }

  // open opens a variant file the Go eval made: read-only unless write is
  // set (to fill in vectors).
  static open(path: string, { write = false } = {}): SearchIndex {
    const sqlite = new Database(path, { readonly: !write, fileMustExist: true });
    sqliteVec.load(sqlite);
    return new SearchIndex(sqlite);
  }

  // pending lists the chunk and query rows that have no vector yet.
  pending(): Pending[] {
    const c = this.db.select({ rowid: chunks.rowid, text: chunks.text, cut: chunks.cut }).from(chunks).where(isNull(chunks.embedding768)).all();
    const q = this.db.select({ rowid: queries.rowid, text: queries.input, cut: queries.cut }).from(queries).where(isNull(queries.embedding768)).all();
    return [...c.map((r) => ({ table: "chunks" as const, ...r })), ...q.map((r) => ({ table: "queries" as const, ...r }))];
  }

  // fill stores full 768-d vectors for pending rows: embedding_768 as given,
  // embedding cut to the file's dims. One transaction for the batch.
  fill(rows: { table: Pending["table"]; rowid: number; vector: Float32Array }[]) {
    if (this.dims === 0) throw new Error("keyword-only file: nothing to embed");
    this.db.transaction((tx) => {
      for (const { table, rowid, vector } of rows) {
        if (vector.length !== FULL_DIMS) throw new Error(`${table} row ${rowid}: vector has ${vector.length} dims, want ${FULL_DIMS}`);
        const values = { embedding768: encode(vector), embedding: encode(truncate(vector, this.dims)) };
        if (table === "chunks") tx.update(chunks).set(values).where(eq(chunks.rowid, rowid)).run();
        else tx.update(queries).set(values).where(eq(queries.rowid, rowid)).run();
      }
    });
  }

  meta(): Record<string, string> {
    return Object.fromEntries(this.db.select().from(meta).all().map((r) => [r.key, r.value]));
  }

  // The labelled queries in file order, with their vectors.
  queries() {
    return this.db
      .select()
      .from(queries)
      .orderBy(asc(queries.rowid))
      .all()
      .map((q) => {
        if (!q.embedding) throw new Error(`query ${q.id} has no vector yet (or this is keyword.db)`);
        return { ...q, embedding: decode(q.embedding) };
      });
  }

  close() {
    this.sqlite.close();
  }

  // Semantic ranks docs by their best chunk: min cosine distance over a
  // doc's chunks, top k in a CTE so only k rows join back to docs.
  // Tangerine's SearchRepos.
  private prepareSemantic() {
    const distance = min(sql<number>`vec_distance_cosine(${chunks.embedding}, CAST(${sql.placeholder("query")} AS BLOB))`);
    const nearest = this.db.$with("nearest").as(
      this.db
        .select({ doc: chunks.doc, distance: sql<number>`${distance}`.as("distance") })
        .from(chunks)
        .where(isNotNull(chunks.embedding))
        .groupBy(chunks.doc)
        .orderBy(sql`distance`)
        .limit(sql.placeholder("k")),
    );
    return this.db
      .with(nearest)
      .select({ docId: docs.id, distance: nearest.distance })
      .from(nearest)
      .innerJoin(docs, eq(docs.rowid, nearest.doc))
      .orderBy(sql`distance`)
      .prepare();
  }
  // Prepared on first use: the tables must exist first.
  private semanticStmt?: ReturnType<SearchIndex["prepareSemantic"]>;

  semantic(query: Float32Array, k: number): Hit[] {
    if (this.dims && query.length !== this.dims) throw new Error(`query has ${query.length} dims, index ${this.dims}`);
    this.semanticStmt ??= this.prepareSemantic();
    return this.semanticStmt.all({ query: encode(query), k });
  }

  // bm25 is FTS5 keyword search, a title match weighted 10× a body match.
  // Tangerine's SearchReposText.
  private prepareBM25() {
    return this.db
    .select({ docId: docs.id })
    .from(docsFts)
    .innerJoin(docs, eq(docs.rowid, docsFts.rowid))
    .where(sql`${docsFts} MATCH ${sql.placeholder("match")}`)
    .orderBy(sql`bm25(${docsFts}, 10.0, 1.0)`, docs.ord)
    .limit(sql.placeholder("k"))
    .prepare();
  }
  private bm25Stmt?: ReturnType<SearchIndex["prepareBM25"]>;

  bm25(query: string, k: number): Hit[] {
    return this.runBM25(ftsQuery(query), k);
  }

  // bm25All needs every word to match, so a sentence-style query usually
  // finds nothing: the property that makes it safe to fuse (SPEC.md).
  bm25All(query: string, k: number): Hit[] {
    return this.runBM25(ftsQuery(query).replaceAll(" OR ", " AND "), k);
  }

  private runBM25(match: string, k: number): Hit[] {
    if (!match) return [];
    this.bm25Stmt ??= this.prepareBM25();
    return this.bm25Stmt.all({ match, k }).map((r) => ({ docId: r.docId, distance: 0 }));
  }

  // ilike is CraVfted's substring search: every term must appear
  // (case-insensitively) in the title or text, perCollection hits per
  // collection (0 = no cap), in `ord` order. One query per collection, as the
  // app runs one live query per table.
  ilike(query: string, perCollection: number): Hit[] {
    const terms = query.toLowerCase().split(/\s+/u).filter(Boolean);
    if (terms.length === 0) return [];
    const matchAll: SQL[] = terms.map(
      (t) => or(sql`instr(lower(${docs.title}), ${t}) > 0`, sql`instr(lower(${docs.text}), ${t}) > 0`)!,
    );
    const out: Hit[] = [];
    for (const { collection } of this.collections()) {
      const q = this.db
        .select({ docId: docs.id })
        .from(docs)
        .where(and(eq(docs.collection, collection), ...matchAll))
        .orderBy(docs.ord);
      const rows = perCollection > 0 ? q.limit(perCollection).all() : q.all();
      out.push(...rows.map((r) => ({ docId: r.docId, distance: 0 })));
    }
    return out;
  }

  // Collections in the order they first appear in the corpus.
  private collections() {
    return this.db
      .select({ collection: docs.collection })
      .from(docs)
      .groupBy(docs.collection)
      .orderBy(min(docs.rowid))
      .all();
  }
}

// ftsQuery turns free text into an FTS5 expression: every word (a run of
// letters or digits) a quoted prefix term, joined with OR. Tangerine's
// ftsQuery; Go's unicode.IsLetter / IsDigit are \p{L} / \p{Nd}.
export function ftsQuery(text: string): string {
  return text
    .split(/[^\p{L}\p{Nd}]+/u)
    .filter(Boolean)
    .map((w) => `"${w}"*`)
    .join(" OR ");
}

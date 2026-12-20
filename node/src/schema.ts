// Drizzle schema of the variant files the Go eval keeps, one per dataset ×
// representation × width (../.cache/index/<corpus>/<rep>-<dims>d.db,
// go/index/index.go). Go creates them and owns the DDL; Node opens them as
// they are (no migrations here), searches them, and can fill in vectors.
import { blob, integer, sqliteTable, text } from "drizzle-orm/sqlite-core";

export const docs = sqliteTable("docs", {
  rowid: integer("rowid").primaryKey(),
  id: text("id").notNull(),
  collection: text("collection").notNull(),
  title: text("title").notNull(),
  text: text("text").notNull(),
  // FNV-1a hash of the id (beyond 2^53: only ever sorted on, never read).
  // Keyword hits are ordered by it, so insertion order never flatters ILIKE.
  ord: integer("ord").notNull(),
});

// One embedded piece of a doc. Vectors are little-endian float32 blobs
// (sqlite-vec's format) and NULL until something embeds the text.
export const chunks = sqliteTable("chunks", {
  rowid: integer("rowid").primaryKey(),
  doc: integer("doc").notNull(),
  chunk: integer("chunk").notNull(),
  // The exact model input, and the sequence length it was cut at (0 = whole).
  text: text("text").notNull(),
  cut: integer("cut").notNull(),
  // At the file's dims: what search reads.
  embedding: blob("embedding", { mode: "buffer" }),
  // The model's full output; other widths are prefixes of it.
  embedding768: blob("embedding_768", { mode: "buffer" }),
});

// FTS5 external-content table over docs(title, text). Its hidden column
// shares the table's name, which is what MATCH and bm25() take.
export const docsFts = sqliteTable("docs_fts", {
  rowid: integer("rowid"),
  title: text("title"),
  text: text("text"),
});

// The labelled queries, the text embedded for each (query prompt applied)
// and their vectors. keyword.db has no inputs and no vectors.
export const queries = sqliteTable("queries", {
  rowid: integer("rowid").primaryKey(),
  id: text("id").notNull(),
  text: text("text").notNull(),
  kind: text("kind").notNull(),
  relevant: text("relevant", { mode: "json" }).$type<string[]>().notNull(),
  input: text("input").notNull(),
  cut: integer("cut").notNull(),
  embedding: blob("embedding", { mode: "buffer" }),
  embedding768: blob("embedding_768", { mode: "buffer" }),
});

// dataset, rep, bundle, dims, fingerprint, fts_bytes.
export const meta = sqliteTable("meta", {
  key: text("key").primaryKey(),
  value: text("value").notNull(),
});

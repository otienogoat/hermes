-- Durable memory (PLAN.md §0.5, §8.2).
--
-- One row per key. `doc` separates MEMORY / USER / SOUL so the three projections share a table
-- without sharing a namespace: the same key may exist in more than one document.
--
-- `created_at` is preserved on update; `updated_at` moves. Nothing renders either timestamp into a
-- projection, so `MEMORY.md` is a pure function of (doc, key, value) and reproduces byte-for-byte.

CREATE TABLE IF NOT EXISTS memory_entries (
    doc        TEXT NOT NULL,
    key        TEXT NOT NULL,
    value      TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (doc, key)
);

CREATE INDEX IF NOT EXISTS memory_by_doc ON memory_entries(doc, key);

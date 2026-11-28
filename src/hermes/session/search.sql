-- Full-text index over messages and events, for `session_search` (PLAN.md M3).
--
-- A separate virtual table rather than an external-content index over `events`: the searchable text
-- of an event is a projection of its payload (`core/recall.py::indexable_event_text`), not a column,
-- and indexing `event_json` would return JSON noise in every snippet.
--
-- This file is executed separately from `schema.sql` so a Python build without FTS5 degrades to the
-- `search_fallback` table instead of failing to open the database at all.
--
-- Column order matters: `snippet(search_index, 5, ...)` selects `body`.

CREATE VIRTUAL TABLE IF NOT EXISTS search_index USING fts5(
    session_id UNINDEXED,
    position   UNINDEXED,
    kind       UNINDEXED,
    label      UNINDEXED,
    ts         UNINDEXED,
    body,
    tokenize = 'unicode61'
);

-- Session persistence (PLAN.md §3.6, §8).
--
-- M2 ships all four tables: sessions, messages, events, and bounded process receipts. M3 adds FTS5
-- indexes over messages/events for `session_search`. The DDL is written once here so a migration is
-- a schema change, not an ad-hoc `CREATE TABLE` in Python.
--
-- Invariants enforced by the store, not only by this file:
--   * one `messages` row per append, ordered by its integer id (never by timestamp);
--   * `(session_id, seq)` is unique, so two appends cannot collide;
--   * process receipts are pruned to 64 rows / 7 days / 200 KB by `SqliteSessionStore`.

CREATE TABLE IF NOT EXISTS sessions (
    session_id        TEXT PRIMARY KEY,
    model             TEXT NOT NULL,
    cwd               TEXT NOT NULL,
    created_at        TEXT NOT NULL,
    parent_session_id TEXT,
    -- Compaction marker: messages with `id` at or below it are represented by the summary message
    -- appended at compaction time. The rows stay on disk; only the working set skips them (§10.4).
    compacted_upto    INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS messages (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id   TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    message_json TEXT NOT NULL,
    created_at   TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS messages_by_session ON messages(session_id, id);

CREATE TABLE IF NOT EXISTS events (
    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    seq        INTEGER NOT NULL,
    type       TEXT NOT NULL,
    ts         TEXT NOT NULL,
    event_json TEXT NOT NULL,
    PRIMARY KEY (session_id, seq)
);

CREATE TABLE IF NOT EXISTS process_receipts (
    receipt_id   TEXT PRIMARY KEY,
    session_id   TEXT NOT NULL,
    command      TEXT NOT NULL,
    cwd          TEXT NOT NULL,
    started_at   TEXT NOT NULL,
    finished_at  TEXT,
    exit_code    INTEGER,
    output_bytes INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS receipts_by_started_at ON process_receipts(started_at);

-- M7 scheduled jobs. `next_run_at` is the scheduler's only query key; receipts are pruned per job.
CREATE TABLE IF NOT EXISTS cron_jobs (
    job_id          TEXT PRIMARY KEY,
    session_id      TEXT NOT NULL,
    name            TEXT NOT NULL,
    schedule        TEXT NOT NULL,
    prompt          TEXT NOT NULL,
    created_at      TEXT NOT NULL,
    next_run_at     TEXT NOT NULL,
    enabled         INTEGER NOT NULL DEFAULT 1,
    last_run_at     TEXT,
    last_receipt_id TEXT
);

CREATE INDEX IF NOT EXISTS cron_jobs_by_next_run ON cron_jobs(enabled, next_run_at);

CREATE TABLE IF NOT EXISTS cron_receipts (
    receipt_id       TEXT PRIMARY KEY,
    job_id           TEXT NOT NULL,
    session_id       TEXT NOT NULL,
    fired_at         TEXT NOT NULL,
    finished_at      TEXT,
    child_session_id TEXT,
    error            TEXT
);

CREATE INDEX IF NOT EXISTS cron_receipts_by_job ON cron_receipts(job_id, fired_at);

-- Used only when the interpreter's SQLite has no FTS5 (see `search.sql`). Keeping it in the base
-- schema means `session_search` has one storage contract with two backends, and `_open()` never has
-- to decide whether the table exists.
CREATE TABLE IF NOT EXISTS search_fallback (
    session_id TEXT NOT NULL,
    position   INTEGER NOT NULL,
    kind       TEXT NOT NULL,
    label      TEXT NOT NULL,
    ts         TEXT NOT NULL,
    body       TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS search_fallback_by_session
    ON search_fallback(session_id, position);


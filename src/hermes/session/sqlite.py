"""SQLite session persistence: sessions, messages, events, and bounded process receipts.

One class implements `SessionStore`, `EventLog`, and `ReceiptStore` because they share a connection
and a transaction boundary; splitting them would mean three objects racing to open the same file.

`sqlite3` is synchronous, so every statement runs in `asyncio.to_thread` behind one lock. That keeps
the event loop free and makes concurrent appends serial, which is the same guarantee
`InMemoryEventLog` gives. Nothing touches the file in `__init__`; `start()` opens it and `close()`
releases it, both idempotent (AGENTS.md Rule 9).
"""

from __future__ import annotations

import asyncio
import re
import sqlite3
from collections.abc import AsyncIterator, Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Self, TypeVar

from hermes.core.clock import Clock
from hermes.core.cron import CronJob, CronReceipt
from hermes.core.events import AgentEvent
from hermes.core.messages import Message
from hermes.core.recall import RecallHit, RecallKind, indexable_event_text
from hermes.core.receipts import ProcessReceipt
from hermes.core.result import Err
from hermes.session.store import SessionMeta, SessionSummary

SCHEMA_PATH = Path(__file__).with_name("schema.sql")
SEARCH_SCHEMA_PATH = Path(__file__).with_name("search.sql")
RECEIPT_MAX_ROWS = 64
RECEIPT_MAX_AGE_DAYS = 7
RECEIPT_MAX_BYTES = 200_000
CRON_RECEIPT_MAX_ROWS = 64
SEARCH_MAX_BODY_CHARS = 32_000
SEARCH_MAX_TERMS = 8
SEARCH_SNIPPET_TOKENS = 12
SEARCH_BODY_COLUMN = 5

TOKEN_RE = re.compile(r"\w+", re.UNICODE)

T = TypeVar("T")


class SessionStoreError(RuntimeError):
    """The database file could not be opened: a normal startup failure, not a programmer error."""


class SqliteSessionStore:
    def __init__(self, path: Path | str, *, clock: Clock) -> None:
        self._path = Path(path)
        self._clock = clock
        self._connection: sqlite3.Connection | None = None
        self._lock = asyncio.Lock()
        self._fts = False

    # ------------------------------------------------------------------ lifecycle

    async def start(self) -> None:
        if self._connection is not None:
            return
        try:
            self._connection = await asyncio.to_thread(self._open)
        except (OSError, sqlite3.Error) as exc:
            raise SessionStoreError(str(exc)) from exc

    async def close(self) -> None:
        # Take the statement lock: `connection.close()` from another thread while a write is in
        # flight is a use-after-close on the native handle (an access violation on Windows).
        async with self._lock:
            connection, self._connection = self._connection, None
            if connection is not None:
                await asyncio.to_thread(connection.close)

    async def __aenter__(self) -> Self:
        await self.start()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    # ------------------------------------------------------------------ SessionStore

    async def create(self, meta: SessionMeta) -> None:
        await self._write(
            "INSERT OR IGNORE INTO sessions "
            "(session_id, model, cwd, created_at, parent_session_id) VALUES (?, ?, ?, ?, ?)",
            (
                meta.session_id,
                meta.model,
                meta.cwd,
                meta.created_at.isoformat(),
                meta.parent_session_id,
            ),
        )

    async def get(self, session_id: str) -> SessionMeta | None:
        row = await self._one(
            "SELECT session_id, model, cwd, created_at, parent_session_id "
            "FROM sessions WHERE session_id = ?",
            (session_id,),
        )
        if row is None:
            return None
        return SessionMeta(
            session_id=str(row["session_id"]),
            model=str(row["model"]),
            cwd=str(row["cwd"]),
            created_at=datetime.fromisoformat(str(row["created_at"])),
            parent_session_id=(
                str(row["parent_session_id"]) if row["parent_session_id"] is not None else None
            ),
        )

    async def exists(self, session_id: str) -> bool:
        return await self.get(session_id) is not None

    async def append_message(self, session_id: str, message: Message) -> None:
        body = _clip(message.text())

        def insert(connection: sqlite3.Connection) -> None:
            cursor = connection.execute(
                "INSERT INTO messages (session_id, message_json, created_at) VALUES (?, ?, ?)",
                (session_id, _message_json(message), self._clock.now().isoformat()),
            )
            if body:
                self._index(
                    connection,
                    session_id=session_id,
                    position=int(cursor.lastrowid or 0),
                    kind=RecallKind.MESSAGE,
                    label=message.role.value,
                    body=body,
                )
            connection.commit()

        await self._call(insert)

    async def messages(self, session_id: str) -> tuple[Message, ...]:
        rows = await self._all(
            "SELECT m.message_json FROM messages m JOIN sessions s ON s.session_id = m.session_id "
            "WHERE m.session_id = ? AND m.id > s.compacted_upto ORDER BY m.id",
            (session_id,),
        )
        return tuple(_message_from_json(str(row["message_json"])) for row in rows)

    async def messages_with_positions(
        self, session_id: str
    ) -> tuple[tuple[int, Message], ...]:
        """`(row id, message)` for the working set, oldest first. Compaction plans in these."""
        rows = await self._all(
            "SELECT m.id, m.message_json FROM messages m "
            "JOIN sessions s ON s.session_id = m.session_id "
            "WHERE m.session_id = ? AND m.id > s.compacted_upto ORDER BY m.id",
            (session_id,),
        )
        return tuple(
            (int(row["id"]), _message_from_json(str(row["message_json"]))) for row in rows
        )

    async def set_compacted_upto(self, session_id: str, position: int) -> None:
        """Move the marker forward, never back: a later compaction must not resurrect old rows."""
        await self._write(
            "UPDATE sessions SET compacted_upto = MAX(compacted_upto, ?) WHERE session_id = ?",
            (position, session_id),
        )

    async def list_sessions(self, *, limit: int = 20) -> tuple[SessionSummary, ...]:
        rows = await self._all(
            "SELECT s.session_id, s.model, s.cwd, s.created_at, s.parent_session_id, "
            "(SELECT COUNT(*) FROM messages m WHERE m.session_id = s.session_id) AS message_count, "
            "(SELECT COUNT(*) FROM events e WHERE e.session_id = s.session_id) AS event_count "
            "FROM sessions s ORDER BY s.created_at DESC, s.session_id DESC LIMIT ?",
            (max(1, limit),),
        )
        return tuple(
            SessionSummary(
                meta=SessionMeta(
                    session_id=str(row["session_id"]),
                    model=str(row["model"]),
                    cwd=str(row["cwd"]),
                    created_at=datetime.fromisoformat(str(row["created_at"])),
                    parent_session_id=(
                        str(row["parent_session_id"])
                        if row["parent_session_id"] is not None
                        else None
                    ),
                ),
                message_count=int(row["message_count"]),
                event_count=int(row["event_count"]),
            )
            for row in rows
        )

    # ------------------------------------------------------------------ EventLog

    async def next_seq(self, session_id: str) -> int:
        row = await self._one(
            "SELECT COALESCE(MAX(seq), 0) AS last FROM events WHERE session_id = ?",
            (session_id,),
        )
        last = 0 if row is None else int(row["last"])
        return last + 1

    async def append(self, event: AgentEvent) -> None:
        def insert(connection: sqlite3.Connection) -> None:
            row = connection.execute(
                "SELECT COALESCE(MAX(seq), 0) AS last FROM events WHERE session_id = ?",
                (event.session_id,),
            ).fetchone()
            last = 0 if row is None else int(row["last"])
            if event.seq != last + 1:
                raise ValueError(
                    f"event seq {event.seq} is not gap-free for {event.session_id} "
                    f"(expected {last + 1})"
                )
            connection.execute(
                "INSERT INTO events (session_id, seq, type, ts, event_json) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    event.session_id,
                    event.seq,
                    event.type.value,
                    event.ts.isoformat(),
                    event.to_json(),
                ),
            )
            body = indexable_event_text(event)
            if body:
                self._index(
                    connection,
                    session_id=event.session_id,
                    position=event.seq,
                    kind=RecallKind.EVENT,
                    label=event.type.value,
                    body=_clip(body),
                    ts=event.ts,
                )
            connection.commit()

        await self._call(insert)

    async def last_seq(self, session_id: str) -> int:
        row = await self._one(
            "SELECT COALESCE(MAX(seq), 0) AS last FROM events WHERE session_id = ?",
            (session_id,),
        )
        return 0 if row is None else int(row["last"])

    async def read(self, session_id: str, *, after_seq: int = 0) -> AsyncIterator[AgentEvent]:
        rows = await self._all(
            "SELECT event_json FROM events WHERE session_id = ? AND seq > ? ORDER BY seq",
            (session_id, after_seq),
        )
        for row in rows:
            decoded = AgentEvent.from_json(str(row["event_json"]))
            if isinstance(decoded, Err):
                raise ValueError(
                    f"corrupt event row for {session_id}: {decoded.error.code}"
                )
            yield decoded.value

    # ------------------------------------------------------------------ SessionRecall

    async def search(self, query: str, *, limit: int = 10) -> tuple[RecallHit, ...]:
        """Full-text search over messages and events, newest-first only in the fallback backend.

        FTS5 ranks by bm25 (`ORDER BY rank`); the `LIKE` fallback cannot rank, so it orders by time.
        Both return the same shape, so `session_search` never learns which backend answered.
        """
        terms = _search_terms(query)
        if not terms:
            return ()
        rows = await self._call(
            lambda connection: self._search_rows(connection, terms, max(1, limit))
        )
        return tuple(
            RecallHit(
                session_id=session_id,
                position=position,
                kind=RecallKind(kind),
                label=label,
                ts=datetime.fromisoformat(ts),
                snippet=snippet,
            )
            for session_id, position, kind, label, ts, snippet in rows
        )

    def _search_rows(
        self,
        connection: sqlite3.Connection,
        terms: tuple[str, ...],
        limit: int,
    ) -> list[tuple[str, int, str, str, str, str]]:
        if self._fts:
            expression = " AND ".join(f'"{term}"*' for term in terms)
            rows = connection.execute(
                "SELECT session_id, position, kind, label, ts, "
                f"snippet(search_index, {SEARCH_BODY_COLUMN}, '[', ']', '...', "
                f"{SEARCH_SNIPPET_TOKENS}) AS snippet "
                "FROM search_index WHERE search_index MATCH ? ORDER BY rank LIMIT ?",
                (expression, limit),
            ).fetchall()
            return [
                (
                    str(row["session_id"]),
                    int(row["position"]),
                    str(row["kind"]),
                    str(row["label"]),
                    str(row["ts"]),
                    str(row["snippet"]),
                )
                for row in rows
            ]

        clauses = " AND ".join("body LIKE ?" for _ in terms)
        rows = connection.execute(
            "SELECT session_id, position, kind, label, ts, body FROM search_fallback "
            f"WHERE {clauses} ORDER BY ts DESC, position DESC LIMIT ?",
            (*[f"%{term}%" for term in terms], limit),
        ).fetchall()
        return [
            (
                str(row["session_id"]),
                int(row["position"]),
                str(row["kind"]),
                str(row["label"]),
                str(row["ts"]),
                _excerpt(str(row["body"]), terms),
            )
            for row in rows
        ]

    # ------------------------------------------------------------------ ReceiptStore

    async def record_started(self, receipt: ProcessReceipt) -> None:
        await self._write(
            "INSERT OR REPLACE INTO process_receipts "
            "(receipt_id, session_id, command, cwd, started_at, finished_at, exit_code, "
            "output_bytes) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                receipt.receipt_id,
                receipt.session_id,
                receipt.command,
                receipt.cwd,
                receipt.started_at.isoformat(),
                receipt.finished_at.isoformat() if receipt.finished_at is not None else None,
                receipt.exit_code,
                receipt.output_bytes,
            ),
        )
        await self.prune_receipts()

    async def record_finished(
        self,
        receipt_id: str,
        *,
        exit_code: int,
        output_bytes: int,
        finished_at: datetime,
    ) -> None:
        await self._write(
            "UPDATE process_receipts SET finished_at = ?, exit_code = ?, output_bytes = ? "
            "WHERE receipt_id = ?",
            (finished_at.isoformat(), exit_code, output_bytes, receipt_id),
        )
        await self.prune_receipts()

    async def prune_receipts(self) -> None:
        """Keep at most 64 rows, none older than 7 days, and total output under 200 KB.

        The newest row survives even when it alone exceeds the byte bound: losing the command a
        session just started is worse than a receipt table that briefly reports one large process.
        """
        cutoff = (self._clock.now() - timedelta(days=RECEIPT_MAX_AGE_DAYS)).isoformat()

        def prune(connection: sqlite3.Connection) -> None:
            connection.execute(
                "DELETE FROM process_receipts WHERE started_at < ?", (cutoff,)
            )
            rows = connection.execute(
                "SELECT receipt_id, output_bytes FROM process_receipts "
                "ORDER BY started_at DESC, receipt_id DESC"
            ).fetchall()
            for row in rows[RECEIPT_MAX_ROWS:]:
                connection.execute(
                    "DELETE FROM process_receipts WHERE receipt_id = ?",
                    (row["receipt_id"],),
                )

            total = 0
            over = False
            for index, row in enumerate(rows[:RECEIPT_MAX_ROWS]):
                if over:
                    connection.execute(
                        "DELETE FROM process_receipts WHERE receipt_id = ?",
                        (row["receipt_id"],),
                    )
                    continue
                total += int(row["output_bytes"])
                if index > 0 and total > RECEIPT_MAX_BYTES:
                    over = True
                    connection.execute(
                        "DELETE FROM process_receipts WHERE receipt_id = ?",
                        (row["receipt_id"],),
                    )
            connection.commit()

        await self._call(prune)

    async def receipts(self) -> tuple[ProcessReceipt, ...]:
        rows = await self._all(
            "SELECT receipt_id, session_id, command, cwd, started_at, finished_at, exit_code, "
            "output_bytes FROM process_receipts ORDER BY started_at DESC, receipt_id DESC",
            (),
        )
        return tuple(_receipt_from_row(row) for row in rows)

    # ------------------------------------------------------------------ CronStore

    async def save_job(self, job: CronJob) -> None:
        await self._write(
            "INSERT INTO cron_jobs (job_id, session_id, name, schedule, prompt, created_at, "
            "next_run_at, enabled, last_run_at, last_receipt_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(job_id) DO UPDATE SET name = excluded.name, "
            "schedule = excluded.schedule, prompt = excluded.prompt, "
            "next_run_at = excluded.next_run_at, enabled = excluded.enabled, "
            "last_run_at = excluded.last_run_at, last_receipt_id = excluded.last_receipt_id",
            (
                job.job_id,
                job.session_id,
                job.name,
                job.schedule,
                job.prompt,
                job.created_at.isoformat(),
                job.next_run_at.isoformat(),
                int(job.enabled),
                job.last_run_at.isoformat() if job.last_run_at is not None else None,
                job.last_receipt_id,
            ),
        )

    async def get_job(self, job_id: str) -> CronJob | None:
        row = await self._one("SELECT * FROM cron_jobs WHERE job_id = ?", (job_id,))
        return None if row is None else _cron_job_from_row(row)

    async def list_jobs(self, *, session_id: str | None = None) -> tuple[CronJob, ...]:
        if session_id is None:
            rows = await self._all(
                "SELECT * FROM cron_jobs ORDER BY created_at DESC, job_id DESC", ()
            )
        else:
            rows = await self._all(
                "SELECT * FROM cron_jobs WHERE session_id = ? "
                "ORDER BY created_at DESC, job_id DESC",
                (session_id,),
            )
        return tuple(_cron_job_from_row(row) for row in rows)

    async def delete_job(self, job_id: str) -> bool:
        def delete(connection: sqlite3.Connection) -> int:
            connection.execute("DELETE FROM cron_receipts WHERE job_id = ?", (job_id,))
            cursor = connection.execute("DELETE FROM cron_jobs WHERE job_id = ?", (job_id,))
            connection.commit()
            return int(cursor.rowcount)

        return await self._call(delete) > 0

    async def due_jobs(self, now: datetime) -> tuple[CronJob, ...]:
        rows = await self._all(
            "SELECT * FROM cron_jobs WHERE enabled = 1 AND next_run_at <= ? "
            "ORDER BY next_run_at, job_id",
            (now.isoformat(),),
        )
        return tuple(_cron_job_from_row(row) for row in rows)

    async def record_receipt(self, receipt: CronReceipt) -> None:
        def insert(connection: sqlite3.Connection) -> None:
            connection.execute(
                "INSERT OR REPLACE INTO cron_receipts "
                "(receipt_id, job_id, session_id, fired_at, finished_at, child_session_id, error) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    receipt.receipt_id,
                    receipt.job_id,
                    receipt.session_id,
                    receipt.fired_at.isoformat(),
                    receipt.finished_at.isoformat()
                    if receipt.finished_at is not None
                    else None,
                    receipt.child_session_id,
                    receipt.error,
                ),
            )
            connection.execute(
                "DELETE FROM cron_receipts WHERE job_id = ? AND receipt_id NOT IN "
                "(SELECT receipt_id FROM cron_receipts WHERE job_id = ? "
                "ORDER BY fired_at DESC, receipt_id DESC LIMIT ?)",
                (receipt.job_id, receipt.job_id, CRON_RECEIPT_MAX_ROWS),
            )
            connection.commit()

        await self._call(insert)

    async def finish_receipt(
        self,
        receipt_id: str,
        *,
        finished_at: datetime,
        child_session_id: str | None,
        error: str | None,
    ) -> None:
        await self._write(
            "UPDATE cron_receipts SET finished_at = ?, child_session_id = ?, error = ? "
            "WHERE receipt_id = ?",
            (finished_at.isoformat(), child_session_id, error, receipt_id),
        )

    async def list_receipts(self, job_id: str, *, limit: int = 10) -> tuple[CronReceipt, ...]:
        rows = await self._all(
            "SELECT * FROM cron_receipts WHERE job_id = ? "
            "ORDER BY fired_at DESC, receipt_id DESC LIMIT ?",
            (job_id, max(1, limit)),
        )
        return tuple(_cron_receipt_from_row(row) for row in rows)

    # ------------------------------------------------------------------ internals

    def _open(self) -> sqlite3.Connection:
        if str(self._path) != ":memory:":
            self._path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(str(self._path), check_same_thread=False)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        if str(self._path) != ":memory:":
            connection.execute("PRAGMA journal_mode = WAL")
        connection.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
        _migrate(connection)
        # Commit the base schema before attempting FTS5: on 3.12+ `executescript` no longer
        # commits implicitly, and a failed CREATE VIRTUAL TABLE must not take `search_fallback`
        # down with it.
        connection.commit()
        self._fts = _enable_fts(connection)
        self._backfill_search(connection)
        connection.commit()
        return connection

    def _backfill_search(self, connection: sqlite3.Connection) -> None:
        """Index rows that predate the index: an M2 database opened by M3.

        Runs at most once per database — any indexed row means the index is live, because `_index`
        writes in the same transaction as the message or event. The whole pass commits at the end,
        so an interrupted backfill rolls back and is retried on the next open rather than leaving a
        half-indexed history.
        """
        table = "search_index" if self._fts else "search_fallback"
        if connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]:
            return
        for row in connection.execute(
            "SELECT id, session_id, message_json, created_at FROM messages ORDER BY id"
        ).fetchall():
            message = _message_from_json(str(row["message_json"]))
            body = _clip(message.text())
            if body:
                self._index(
                    connection,
                    session_id=str(row["session_id"]),
                    position=int(row["id"]),
                    kind=RecallKind.MESSAGE,
                    label=message.role.value,
                    body=body,
                    ts=datetime.fromisoformat(str(row["created_at"])),
                )
        for row in connection.execute(
            "SELECT session_id, seq, ts, event_json FROM events ORDER BY session_id, seq"
        ).fetchall():
            decoded = AgentEvent.from_json(str(row["event_json"]))
            if isinstance(decoded, Err):
                continue
            event = decoded.value
            event_body = indexable_event_text(event)
            if event_body:
                self._index(
                    connection,
                    session_id=event.session_id,
                    position=event.seq,
                    kind=RecallKind.EVENT,
                    label=event.type.value,
                    body=_clip(event_body),
                    ts=event.ts,
                )

    def _index(
        self,
        connection: sqlite3.Connection,
        *,
        session_id: str,
        position: int,
        kind: RecallKind,
        label: str,
        body: str,
        ts: datetime | None = None,
    ) -> None:
        table = "search_index" if self._fts else "search_fallback"
        stamp = (ts or self._clock.now()).isoformat()
        connection.execute(
            f"INSERT INTO {table} (session_id, position, kind, label, ts, body) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (session_id, position, kind.value, label, stamp, body),
        )

    def _require(self) -> sqlite3.Connection:
        if self._connection is None:
            raise RuntimeError("SqliteSessionStore.start() has not been called")
        return self._connection

    async def _call(self, work: Callable[[sqlite3.Connection], T]) -> T:
        async with self._lock:
            connection = self._require()
            future = asyncio.get_running_loop().run_in_executor(None, work, connection)
            try:
                return await asyncio.shield(future)
            except asyncio.CancelledError:
                # A thread cannot be cancelled. Hold the lock until the native call finishes so
                # `close()` cannot free the connection underneath it (an access violation).
                await asyncio.shield(future)
                raise

    async def _write(self, sql: str, parameters: tuple[object, ...]) -> None:
        def write(connection: sqlite3.Connection) -> None:
            connection.execute(sql, parameters)
            connection.commit()

        await self._call(write)

    async def _one(
        self, sql: str, parameters: tuple[object, ...]
    ) -> sqlite3.Row | None:
        return await self._call(lambda connection: connection.execute(sql, parameters).fetchone())

    async def _all(self, sql: str, parameters: tuple[object, ...]) -> list[sqlite3.Row]:
        return await self._call(
            lambda connection: connection.execute(sql, parameters).fetchall()
        )


def _message_json(message: Message) -> str:
    import json

    return json.dumps(message.to_dict(), ensure_ascii=False, separators=(",", ":"))


def _message_from_json(raw: str) -> Message:
    import json

    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("stored message must be a JSON object")
    return Message.from_dict(data)


def _receipt_from_row(row: sqlite3.Row) -> ProcessReceipt:
    finished = row["finished_at"]
    exit_code = row["exit_code"]
    return ProcessReceipt(
        receipt_id=str(row["receipt_id"]),
        session_id=str(row["session_id"]),
        command=str(row["command"]),
        cwd=str(row["cwd"]),
        started_at=datetime.fromisoformat(str(row["started_at"])),
        finished_at=datetime.fromisoformat(str(finished)) if finished is not None else None,
        exit_code=int(exit_code) if exit_code is not None else None,
        output_bytes=int(row["output_bytes"]),
    )


def _cron_job_from_row(row: sqlite3.Row) -> CronJob:
    last_run = row["last_run_at"]
    return CronJob(
        job_id=str(row["job_id"]),
        session_id=str(row["session_id"]),
        name=str(row["name"]),
        schedule=str(row["schedule"]),
        prompt=str(row["prompt"]),
        created_at=datetime.fromisoformat(str(row["created_at"])),
        next_run_at=datetime.fromisoformat(str(row["next_run_at"])),
        enabled=bool(row["enabled"]),
        last_run_at=datetime.fromisoformat(str(last_run)) if last_run is not None else None,
        last_receipt_id=(
            str(row["last_receipt_id"]) if row["last_receipt_id"] is not None else None
        ),
    )


def _cron_receipt_from_row(row: sqlite3.Row) -> CronReceipt:
    finished = row["finished_at"]
    child = row["child_session_id"]
    error = row["error"]
    return CronReceipt(
        receipt_id=str(row["receipt_id"]),
        job_id=str(row["job_id"]),
        session_id=str(row["session_id"]),
        fired_at=datetime.fromisoformat(str(row["fired_at"])),
        finished_at=datetime.fromisoformat(str(finished)) if finished is not None else None,
        child_session_id=str(child) if child is not None else None,
        error=str(error) if error is not None else None,
    )


def _migrate(connection: sqlite3.Connection) -> None:
    """Add columns an older database is missing. `CREATE TABLE IF NOT EXISTS` cannot do this."""
    columns = {str(row["name"]) for row in connection.execute("PRAGMA table_info(sessions)")}
    if "compacted_upto" not in columns:
        connection.execute(
            "ALTER TABLE sessions ADD COLUMN compacted_upto INTEGER NOT NULL DEFAULT 0"
        )


def _enable_fts(connection: sqlite3.Connection) -> bool:
    """Create the FTS5 index, or report that this interpreter lacks it.

    A Python build without FTS5 is a supported configuration, not a crash: `session_search` falls
    back to `search_fallback`, which is created by the base schema and already committed here.
    """
    try:
        connection.executescript(SEARCH_SCHEMA_PATH.read_text(encoding="utf-8"))
    except sqlite3.OperationalError:
        return False
    return True


def _search_terms(query: str) -> tuple[str, ...]:
    """Deduplicated word terms, capped, lowercased. Punctuation never reaches the MATCH parser."""
    unique: list[str] = []
    for term in TOKEN_RE.findall(query):
        lowered = term.lower()
        if lowered not in unique:
            unique.append(lowered)
    return tuple(unique[:SEARCH_MAX_TERMS])


def _clip(text: str) -> str:
    """Bound the indexed body: a 4 MiB tool result must not become a 4 MiB index row."""
    trimmed = text.strip()
    return trimmed[:SEARCH_MAX_BODY_CHARS]


def _excerpt(body: str, terms: tuple[str, ...]) -> str:
    """Fallback snippet: a window around the first match, since `LIKE` cannot produce one."""
    lowered = body.lower()
    found = [index for term in terms if (index := lowered.find(term)) >= 0]
    if not found:
        return body[:240].replace("\n", " ")
    start = max(0, min(found) - 80)
    end = min(len(body), start + 240)
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(body) else ""
    return prefix + body[start:end].replace("\n", " ") + suffix

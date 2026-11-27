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
import sqlite3
from collections.abc import AsyncIterator, Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Self, TypeVar

from hermes.core.clock import Clock
from hermes.core.events import AgentEvent
from hermes.core.messages import Message
from hermes.core.receipts import ProcessReceipt
from hermes.core.result import Err
from hermes.session.store import SessionMeta

SCHEMA_PATH = Path(__file__).with_name("schema.sql")
RECEIPT_MAX_ROWS = 64
RECEIPT_MAX_AGE_DAYS = 7
RECEIPT_MAX_BYTES = 200_000

T = TypeVar("T")


class SessionStoreError(RuntimeError):
    """The database file could not be opened: a normal startup failure, not a programmer error."""


class SqliteSessionStore:
    def __init__(self, path: Path | str, *, clock: Clock) -> None:
        self._path = Path(path)
        self._clock = clock
        self._connection: sqlite3.Connection | None = None
        self._lock = asyncio.Lock()

    # ------------------------------------------------------------------ lifecycle

    async def start(self) -> None:
        if self._connection is not None:
            return
        try:
            self._connection = await asyncio.to_thread(self._open)
        except (OSError, sqlite3.Error) as exc:
            raise SessionStoreError(str(exc)) from exc

    async def close(self) -> None:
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
        await self._write(
            "INSERT INTO messages (session_id, message_json, created_at) VALUES (?, ?, ?)",
            (session_id, _message_json(message), self._clock.now().isoformat()),
        )

    async def messages(self, session_id: str) -> tuple[Message, ...]:
        rows = await self._all(
            "SELECT message_json FROM messages WHERE session_id = ? ORDER BY id",
            (session_id,),
        )
        return tuple(_message_from_json(str(row["message_json"])) for row in rows)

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
        connection.commit()
        return connection

    def _require(self) -> sqlite3.Connection:
        if self._connection is None:
            raise RuntimeError("SqliteSessionStore.start() has not been called")
        return self._connection

    async def _call(self, work: Callable[[sqlite3.Connection], T]) -> T:
        async with self._lock:
            connection = self._require()
            return await asyncio.to_thread(work, connection)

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

"""SQLite implementation of `MemoryStore`.

Same shape as `session/sqlite.py`: nothing opens the file in `__init__`, `start()` acquires it,
`close()` releases it, both idempotent, and every statement runs in `asyncio.to_thread` behind one
lock so two concurrent writes cannot interleave (AGENTS.md Rule 9, Mistake 2).

It opens its own connection to the session database file rather than borrowing the session store's:
`memory/` may not import `session/` (PLAN.md §1.1), and WAL mode makes a second connection to the
same file safe.
"""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Self, TypeVar

from hermes.core.clock import Clock
from hermes.memory.store import MemoryDoc, MemoryEntry

SCHEMA_PATH = Path(__file__).with_name("schema.sql")

T = TypeVar("T")


class MemoryStoreError(RuntimeError):
    """The memory database could not be opened: a normal startup failure, not a bug."""


class SqliteMemoryStore:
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
            raise MemoryStoreError(str(exc)) from exc

    async def close(self) -> None:
        # Serialize with in-flight statements: closing the native handle under a writer crashes.
        async with self._lock:
            connection, self._connection = self._connection, None
            if connection is not None:
                await asyncio.to_thread(connection.close)

    async def __aenter__(self) -> Self:
        await self.start()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    # ------------------------------------------------------------------ MemoryStore

    async def put(self, doc: MemoryDoc, key: str, value: str) -> MemoryEntry:
        now = self._clock.now().isoformat()

        def write(connection: sqlite3.Connection) -> None:
            connection.execute(
                "INSERT INTO memory_entries (doc, key, value, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(doc, key) DO UPDATE SET value = excluded.value, "
                "updated_at = excluded.updated_at",
                (doc.value, key, value, now, now),
            )
            connection.commit()

        await self._call(write)
        entry = await self.get(doc, key)
        if entry is None:  # pragma: no cover - the upsert above just wrote it
            raise MemoryStoreError(f"memory entry {doc.value}/{key} vanished after write")
        return entry

    async def get(self, doc: MemoryDoc, key: str) -> MemoryEntry | None:
        row = await self._one(
            "SELECT doc, key, value, created_at, updated_at FROM memory_entries "
            "WHERE doc = ? AND key = ?",
            (doc.value, key),
        )
        return None if row is None else _entry_from_row(row)

    async def delete(self, doc: MemoryDoc, key: str) -> bool:
        def remove(connection: sqlite3.Connection) -> bool:
            cursor = connection.execute(
                "DELETE FROM memory_entries WHERE doc = ? AND key = ?", (doc.value, key)
            )
            connection.commit()
            return cursor.rowcount > 0

        return await self._call(remove)

    async def entries(self, doc: MemoryDoc) -> tuple[MemoryEntry, ...]:
        rows = await self._all(
            "SELECT doc, key, value, created_at, updated_at FROM memory_entries "
            "WHERE doc = ? ORDER BY key",
            (doc.value,),
        )
        return tuple(_entry_from_row(row) for row in rows)

    # ------------------------------------------------------------------ internals

    def _open(self) -> sqlite3.Connection:
        if str(self._path) != ":memory:":
            self._path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(str(self._path), check_same_thread=False)
        connection.row_factory = sqlite3.Row
        if str(self._path) != ":memory:":
            connection.execute("PRAGMA journal_mode = WAL")
        connection.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
        connection.commit()
        return connection

    def _require(self) -> sqlite3.Connection:
        if self._connection is None:
            raise RuntimeError("SqliteMemoryStore.start() has not been called")
        return self._connection

    async def _call(self, work: Callable[[sqlite3.Connection], T]) -> T:
        async with self._lock:
            connection = self._require()
            future = asyncio.get_running_loop().run_in_executor(None, work, connection)
            try:
                return await asyncio.shield(future)
            except asyncio.CancelledError:
                # Same rule as the session store: a cancelled coroutine must not release the
                # connection while its worker thread is still using it.
                await asyncio.shield(future)
                raise

    async def _one(self, sql: str, parameters: tuple[object, ...]) -> sqlite3.Row | None:
        return await self._call(lambda connection: connection.execute(sql, parameters).fetchone())

    async def _all(self, sql: str, parameters: tuple[object, ...]) -> list[sqlite3.Row]:
        return await self._call(lambda connection: connection.execute(sql, parameters).fetchall())


def _entry_from_row(row: sqlite3.Row) -> MemoryEntry:
    return MemoryEntry(
        doc=MemoryDoc(str(row["doc"])),
        key=str(row["key"]),
        value=str(row["value"]),
        created_at=datetime.fromisoformat(str(row["created_at"])),
        updated_at=datetime.fromisoformat(str(row["updated_at"])),
    )

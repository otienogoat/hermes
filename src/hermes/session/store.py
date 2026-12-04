"""Session and event persistence interfaces, plus an in-memory implementation.

M1 ships the in-memory version so the loop is testable without SQLite; `session/sqlite.py` (M2)
implements the same protocols. Message history is a list of `Message`, never a pair of nullable
fields — that is what makes tool-call pairing checkable.

M3 adds two read-side protocols: `SessionIndex` for `hermes sessions list` and `SessionRecall` for
the `session_search` tool. `SessionRecall` itself is declared in `core/recall.py` because `tools/`
may not import this layer.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Protocol

from hermes.core.clock import Clock, SystemClock
from hermes.core.events import AgentEvent
from hermes.core.messages import Message
from hermes.core.recall import SessionRecall
from hermes.core.receipts import ProcessReceipt, ReceiptStore

__all__ = [
    "EventLog",
    "InMemoryEventLog",
    "InMemorySessionStore",
    "ProcessReceipt",
    "ReceiptStore",
    "SessionIndex",
    "SessionMeta",
    "SessionRecall",
    "SessionStore",
    "SessionSummary",
]


@dataclass(frozen=True, slots=True)
class SessionMeta:
    session_id: str
    model: str
    cwd: str
    created_at: datetime
    parent_session_id: str | None = None


@dataclass(frozen=True, slots=True)
class SessionSummary:
    """One row for `hermes sessions list`: metadata plus the two counts a reader asks for."""

    meta: SessionMeta
    message_count: int
    event_count: int


class SessionStore(Protocol):
    async def create(self, meta: SessionMeta) -> None: ...
    async def get(self, session_id: str) -> SessionMeta | None: ...
    async def exists(self, session_id: str) -> bool: ...
    async def append_message(self, session_id: str, message: Message) -> None: ...
    async def messages(self, session_id: str) -> tuple[Message, ...]: ...
    async def messages_with_positions(
        self, session_id: str
    ) -> tuple[tuple[int, Message], ...]: ...
    async def set_compacted_upto(self, session_id: str, position: int) -> None: ...


class SessionIndex(Protocol):
    async def list_sessions(self, *, limit: int = 20) -> tuple[SessionSummary, ...]: ...


class EventLog(Protocol):
    async def next_seq(self, session_id: str) -> int: ...
    async def append(self, event: AgentEvent) -> None: ...
    def read(self, session_id: str, *, after_seq: int = 0) -> AsyncIterator[AgentEvent]: ...
    async def last_seq(self, session_id: str) -> int: ...


@dataclass
class InMemorySessionStore:
    _meta: dict[str, SessionMeta] = field(default_factory=dict)
    _messages: dict[str, list[Message]] = field(default_factory=dict)
    _compacted_upto: dict[str, int] = field(default_factory=dict)

    async def create(self, meta: SessionMeta) -> None:
        self._meta.setdefault(meta.session_id, meta)
        self._messages.setdefault(meta.session_id, [])

    async def get(self, session_id: str) -> SessionMeta | None:
        return self._meta.get(session_id)

    async def exists(self, session_id: str) -> bool:
        return session_id in self._meta

    async def append_message(self, session_id: str, message: Message) -> None:
        self._messages.setdefault(session_id, []).append(message)

    async def messages(self, session_id: str) -> tuple[Message, ...]:
        marker = self._compacted_upto.get(session_id, 0)
        return tuple(self._messages.get(session_id, ())[marker:])

    async def messages_with_positions(
        self, session_id: str
    ) -> tuple[tuple[int, Message], ...]:
        """Positions are 1-based list indexes, matching the row id in the SQLite store."""
        marker = self._compacted_upto.get(session_id, 0)
        return tuple(
            (index + 1, message)
            for index, message in enumerate(self._messages.get(session_id, ()))
            if index + 1 > marker
        )

    async def set_compacted_upto(self, session_id: str, position: int) -> None:
        current = self._compacted_upto.get(session_id, 0)
        self._compacted_upto[session_id] = max(current, position)

    async def list_sessions(self, *, limit: int = 20) -> tuple[SessionSummary, ...]:
        """Newest first. `event_count` is always 0: events live in a separate `EventLog` here."""
        ordered = sorted(
            self._meta.values(),
            key=lambda meta: (meta.created_at, meta.session_id),
            reverse=True,
        )
        return tuple(
            SessionSummary(
                meta=meta,
                message_count=len(self._messages.get(meta.session_id, ())),
                event_count=0,
            )
            for meta in ordered[:limit]
        )

    def all(self) -> dict[str, tuple[Message, ...]]:
        return {key: tuple(value) for key, value in self._messages.items()}


@dataclass
class InMemoryEventLog:
    clock: Clock = field(default_factory=SystemClock)
    _events: dict[str, list[AgentEvent]] = field(default_factory=dict)

    async def next_seq(self, session_id: str) -> int:
        return len(self._events.get(session_id, ())) + 1

    async def append(self, event: AgentEvent) -> None:
        bucket = self._events.setdefault(event.session_id, [])
        if event.seq != len(bucket) + 1:
            raise ValueError(
                f"event seq {event.seq} is not gap-free for {event.session_id} "
                f"(expected {len(bucket) + 1})"
            )
        bucket.append(event)

    async def last_seq(self, session_id: str) -> int:
        return len(self._events.get(session_id, ()))

    async def read(self, session_id: str, *, after_seq: int = 0) -> AsyncIterator[AgentEvent]:
        for event in self._events.get(session_id, ()):
            if event.seq > after_seq:
                yield event

    def recorded(self, session_id: str) -> Sequence[AgentEvent]:
        return tuple(self._events.get(session_id, ()))

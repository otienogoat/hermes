"""Session and event persistence interfaces, plus an in-memory implementation.

M1 ships the in-memory version so the loop is testable without SQLite; `session/sqlite.py` (M2)
implements the same protocols. Message history is a list of `Message`, never a pair of nullable
fields — that is what makes tool-call pairing checkable.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Protocol

from hermes.core.clock import Clock, SystemClock
from hermes.core.events import AgentEvent
from hermes.core.messages import Message
from hermes.core.receipts import ProcessReceipt, ReceiptStore

__all__ = [
    "EventLog",
    "InMemoryEventLog",
    "InMemorySessionStore",
    "ProcessReceipt",
    "ReceiptStore",
    "SessionMeta",
    "SessionStore",
]


@dataclass(frozen=True, slots=True)
class SessionMeta:
    session_id: str
    model: str
    cwd: str
    created_at: datetime
    parent_session_id: str | None = None


class SessionStore(Protocol):
    async def create(self, meta: SessionMeta) -> None: ...
    async def get(self, session_id: str) -> SessionMeta | None: ...
    async def exists(self, session_id: str) -> bool: ...
    async def append_message(self, session_id: str, message: Message) -> None: ...
    async def messages(self, session_id: str) -> tuple[Message, ...]: ...


class EventLog(Protocol):
    async def next_seq(self, session_id: str) -> int: ...
    async def append(self, event: AgentEvent) -> None: ...
    def read(self, session_id: str, *, after_seq: int = 0) -> AsyncIterator[AgentEvent]: ...
    async def last_seq(self, session_id: str) -> int: ...


@dataclass
class InMemorySessionStore:
    _meta: dict[str, SessionMeta] = field(default_factory=dict)
    _messages: dict[str, list[Message]] = field(default_factory=dict)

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
        return tuple(self._messages.get(session_id, ()))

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

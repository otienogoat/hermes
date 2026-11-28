"""Cross-session recall vocabulary, shared by `session/` and `tools/`.

`session_search` lives in `tools/` and must query the session database, but the layer map forbids
`tools/` from importing `session/` (PLAN.md §1.1). The protocol therefore lives here, next to
`core/receipts.py`, and `session/sqlite.py` implements it. That is the same trade M2 made for
process receipts, for the same reason: a protocol in `core/` is cheaper than a sideways import.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Protocol

from hermes.core.events import AgentEvent, Error, TextCompleted, ToolFailed, ToolResult

__all__ = [
    "RecallHit",
    "RecallKind",
    "SessionRecall",
    "indexable_event_text",
]


class RecallKind(StrEnum):
    MESSAGE = "message"
    EVENT = "event"


@dataclass(frozen=True, slots=True)
class RecallHit:
    """One match, already ranked by the store.

    `position` is the message row id for a message hit and the event `seq` for an event hit: both
    are monotonic within a session, so a hit can be followed to its source without a second lookup
    key.
    """

    session_id: str
    position: int
    kind: RecallKind
    label: str
    ts: datetime
    snippet: str

    def render(self) -> str:
        day = self.ts.date().isoformat()
        return (
            f"{self.session_id} #{self.position} "
            f"[{self.kind.value}:{self.label}] {day}: {self.snippet}"
        )


class SessionRecall(Protocol):
    async def search(self, query: str, *, limit: int = 10) -> tuple[RecallHit, ...]: ...


def indexable_event_text(event: AgentEvent) -> str | None:
    """The searchable text of an event, or `None` when the event adds no durable fact.

    Deltas are excluded on purpose: `TEXT_COMPLETED` carries the whole message, so indexing both
    would return the same answer twice with half the characters.
    """
    payload = event.payload
    match payload:
        case TextCompleted():
            return payload.text
        case ToolResult():
            return f"{payload.name}: {payload.content}"
        case ToolFailed():
            return f"{payload.name}: {payload.error_code}: {payload.message}"
        case Error():
            return f"{payload.code}: {payload.message}"
        case _:
            return None

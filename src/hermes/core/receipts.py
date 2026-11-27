"""Process receipts: the durable record of a background command a tool started.

`process_manage` (tools layer) writes these, and `SqliteSessionStore` (session layer) persists
them. The type lives in `core/` for the same reason `Message` and `AgentEvent` do: both layers need
the vocabulary without `tools/` importing `session/` (PLAN.md §1.1, AGENTS.md Rule 3).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

__all__ = ["ProcessReceipt", "ReceiptStore"]


@dataclass(frozen=True, slots=True)
class ProcessReceipt:
    """One `process_manage` start, and its eventual result.

    Receipts exist so a crashed session can explain what it launched without replaying the whole
    event log. They are bounded by count, age, and bytes (PLAN.md §8).
    """

    receipt_id: str
    session_id: str
    command: str
    cwd: str
    started_at: datetime
    finished_at: datetime | None = None
    exit_code: int | None = None
    output_bytes: int = 0


class ReceiptStore(Protocol):
    async def record_started(self, receipt: ProcessReceipt) -> None: ...
    async def record_finished(
        self,
        receipt_id: str,
        *,
        exit_code: int,
        output_bytes: int,
        finished_at: datetime,
    ) -> None: ...
    async def prune_receipts(self) -> None: ...

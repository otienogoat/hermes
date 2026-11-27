"""Loop phases and the legal transition table.

Transitions are data, not `if` chains, so an illegal move raises `IllegalTransition` (a programmer
error) instead of producing a subtly wrong event order. `TOOL_PENDING → BUILDING` is present in
addition to PLAN.md §5.2: a denied tool still produces a tool message the model must see.
"""

from __future__ import annotations

from enum import StrEnum

from hermes.core.errors import IllegalTransition


class LoopPhase(StrEnum):
    IDLE = "idle"
    BUILDING = "building"
    STREAMING = "streaming"
    TOOL_PENDING = "tool_pending"
    TOOL_RUNNING = "tool_running"
    FINISHED = "finished"
    FAILED = "failed"
    ABORTED = "aborted"


TERMINAL: frozenset[LoopPhase] = frozenset(
    {LoopPhase.FINISHED, LoopPhase.FAILED, LoopPhase.ABORTED}
)

ALLOWED: dict[LoopPhase, frozenset[LoopPhase]] = {
    LoopPhase.IDLE: frozenset({LoopPhase.BUILDING, LoopPhase.ABORTED}),
    LoopPhase.BUILDING: frozenset(
        {LoopPhase.STREAMING, LoopPhase.FINISHED, LoopPhase.FAILED, LoopPhase.ABORTED}
    ),
    LoopPhase.STREAMING: frozenset(
        {LoopPhase.TOOL_PENDING, LoopPhase.FINISHED, LoopPhase.FAILED, LoopPhase.ABORTED}
    ),
    LoopPhase.TOOL_PENDING: frozenset(
        {LoopPhase.TOOL_RUNNING, LoopPhase.BUILDING, LoopPhase.FINISHED, LoopPhase.ABORTED}
    ),
    LoopPhase.TOOL_RUNNING: frozenset({LoopPhase.BUILDING, LoopPhase.FAILED, LoopPhase.ABORTED}),
    LoopPhase.FINISHED: frozenset(),
    LoopPhase.FAILED: frozenset(),
    LoopPhase.ABORTED: frozenset(),
}


class PhaseMachine:
    def __init__(self) -> None:
        self.phase = LoopPhase.IDLE

    def to(self, target: LoopPhase) -> None:
        if target not in ALLOWED[self.phase]:
            raise IllegalTransition(f"{self.phase} -> {target} is not allowed")
        self.phase = target

    @property
    def is_terminal(self) -> bool:
        return self.phase in TERMINAL

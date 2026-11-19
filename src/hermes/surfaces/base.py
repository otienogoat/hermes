"""Surface ABC.

A surface renders events and answers questions. It never decides what to do: approval policy and
tool selection live in `agent/` (AGENTS.md Rule 12). Keeping this ABC even though M1 ships only a
CLI is what makes a voice or HTTP surface additive later instead of a rewrite.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

from hermes.agent.approval import ApprovalOutcome
from hermes.core.events import AgentEvent, ApprovalRequested


class Surface(ABC):
    name: ClassVar[str]

    @property
    def interactive(self) -> bool:
        """Whether the surface can ask the user a question at all."""
        return False

    @abstractmethod
    def render(self, event: AgentEvent) -> None:
        """Display one event. Synchronous by contract: rendering must never block the loop."""

    async def approve(self, request: ApprovalRequested) -> ApprovalOutcome:
        """Answer an approval request. Non-interactive surfaces deny by default."""
        del request
        return ApprovalOutcome.DENIED

    async def ask(self, question: str, options: tuple[str, ...]) -> str | None:
        """Answer a `clarify` question. `None` means the user declined to answer."""
        del question, options
        return None

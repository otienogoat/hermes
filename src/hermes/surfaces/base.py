"""Surface ABC and the inbound vocabulary.

A surface renders events and answers questions. It never decides what to do: approval policy and
tool selection live in `agent/` (AGENTS.md Rule 12). M1 shipped the three methods the loop needs
(`render`, `approve`, `ask`); M6 adds the lifecycle and inbound half of PLAN.md §9.2 so a push-based
HTTP or gateway surface is an implementation rather than a rewrite.

`capabilities` is a property rather than the `ClassVar` shown in §9.2 because one CLI class serves
both the interactive REPL and `--json`, and the declaration must tell the truth in both modes
(§9.1 S3). Everything else is the §9.2 shape unchanged.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass
from enum import StrEnum
from typing import ClassVar

from pydantic import BaseModel, ConfigDict, Field

from hermes.agent.approval import ApprovalOutcome
from hermes.core.events import AgentEvent, ApprovalRequested


class SurfaceCapabilities(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    streaming: bool = True
    clarify: bool = True
    approval: bool = True
    rich_markdown: bool = True
    max_message_chars: int = Field(default=4096, ge=1)
    interactive: bool = True


class InboundEvent(StrEnum):
    USER_MESSAGE = "user_message"
    APPROVE = "approve"
    APPROVE_ALWAYS = "approve_always"
    DENY = "deny"
    INTERRUPT = "interrupt"
    CLOSE = "close"


@dataclass(frozen=True, slots=True)
class Inbound:
    kind: InboundEvent
    text: str = ""
    call_id: str | None = None


@dataclass(frozen=True, slots=True)
class ClarifyRequest:
    """One question a surface must carry. `question_id` correlates the answer with the asker."""

    question: str
    options: tuple[str, ...] = ()
    question_id: str | None = None


@dataclass(frozen=True, slots=True)
class ClarifyAnswer:
    """Outcome of a clarify. `source` names the surface that supplied (or withheld) the answer."""

    answered: bool
    text: str = ""
    source: str = "surface"


class Surface(ABC):
    name: ClassVar[str]

    @property
    @abstractmethod
    def capabilities(self) -> SurfaceCapabilities:
        """What this instance can actually do; `clarify`/`approval` are false when it cannot ask."""

    @property
    def interactive(self) -> bool:
        """Convenience for wiring: whether this surface can ask anything at all."""
        return self.capabilities.interactive

    @abstractmethod
    async def start(self, session_id: str) -> None:
        """Attach to one session. Idempotent, and legal to call after `close()` (§9.1 S5)."""

    @abstractmethod
    def render(self, event: AgentEvent) -> None:
        """Display one event. Synchronous by contract: rendering must never block the loop."""

    @abstractmethod
    def events(self) -> AsyncIterator[Inbound]:
        """Inbound commands, for surfaces the user drives through the surface itself."""

    @abstractmethod
    async def request_clarify(self, request: ClarifyRequest) -> ClarifyAnswer:
        """Ask one question. An ask that cannot be delivered resolves to unanswered."""

    @abstractmethod
    async def request_approval(self, request: ApprovalRequested) -> ApprovalOutcome:
        """Answer one approval request. Non-interactive surfaces deny by default."""

    @abstractmethod
    async def close(self) -> None:
        """Release queues, connections and pending questions. Idempotent."""

    async def approve(self, request: ApprovalRequested) -> ApprovalOutcome:
        """Loop-facing adapter: a surface that cannot ask denies without being consulted."""
        if not self.capabilities.approval:
            return ApprovalOutcome.DENIED
        return await self.request_approval(request)

    async def ask(self, question: str, options: tuple[str, ...]) -> str | None:
        """Tool-facing adapter: `None` means the user declined or the surface cannot ask."""
        if not self.capabilities.clarify:
            return None
        answer = await self.request_clarify(ClarifyRequest(question=question, options=options))
        return answer.text if answer.answered else None


class NullSurface(Surface):
    """A surface for work nobody watches: a fired cron job, a background run.

    It renders nothing, cannot ask, and denies approvals. That is the honest capability set for a
    job that runs while no operator is present; `AgentLoop` therefore never waits on a question.
    """

    name: ClassVar[str] = "null"

    @property
    def capabilities(self) -> SurfaceCapabilities:
        return SurfaceCapabilities(
            streaming=False,
            clarify=False,
            approval=False,
            rich_markdown=False,
            interactive=False,
        )

    async def start(self, session_id: str) -> None:
        return

    def render(self, event: AgentEvent) -> None:
        return

    async def events(self) -> AsyncIterator[Inbound]:
        empty: tuple[Inbound, ...] = ()
        for item in empty:
            yield item

    async def request_clarify(self, request: ClarifyRequest) -> ClarifyAnswer:
        return ClarifyAnswer(answered=False, source="null")

    async def request_approval(self, request: ApprovalRequested) -> ApprovalOutcome:
        return ApprovalOutcome.DENIED

    async def close(self) -> None:
        return

"""Gateway surfaces: one chat channel, driven by polling a `GatewayClient`.

The surface is the same shape as the CLI and HTTP ones (PLAN.md §9.2): it renders events and answers
questions. Where HTTP returns a pending id, a gateway reads the *next message in the channel* as the
answer (M6 decision 8). A clarify is any reply; `/skip` answers with nothing. An approval is `y`,
`a` or `n`; an unrelated reply re-prompts once, then counts as a denial.

`render` stays synchronous, so outbound text goes through a queue drained by one task. That keeps a
slow platform call off the model stream, exactly as the HTTP surface's bounded queues do for itself.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass

from hermes.agent.approval import ApprovalOutcome
from hermes.core import ids
from hermes.core.events import (
    AgentEvent,
    ApprovalRequested,
    ContextOverflow,
    Error,
    Interrupted,
    SessionEnded,
    TextCompleted,
    ToolFailed,
)
from hermes.surfaces.base import (
    ClarifyAnswer,
    ClarifyRequest,
    Inbound,
    InboundEvent,
    Surface,
    SurfaceCapabilities,
)
from hermes.surfaces.gateways.client import GatewayClient, GatewayMessage

DEFAULT_ANSWER_TIMEOUT_S = 300.0
DEFAULT_POLL_TIMEOUT_S = 30.0


@dataclass
class _PendingClarify:
    channel_id: str
    question_id: str
    future: asyncio.Future[str | None]


@dataclass
class _PendingApproval:
    channel_id: str
    call_id: str
    future: asyncio.Future[ApprovalOutcome]
    prompted: bool = False


class GatewaySurface(Surface):
    """A surface bound to one channel.

    Subclasses decide the platform's text limits and formatting.
    """

    name = "gateway"
    max_message_chars = 4000
    rich_markdown = False

    def __init__(
        self,
        client: GatewayClient,
        *,
        channel_id: str,
        answer_timeout_s: float = DEFAULT_ANSWER_TIMEOUT_S,
        poll_timeout_s: float = DEFAULT_POLL_TIMEOUT_S,
    ) -> None:
        self._client = client
        self._channel_id = channel_id
        self._answer_timeout_s = answer_timeout_s
        self._poll_timeout_s = poll_timeout_s
        self._session_id = ""
        self._closed = True
        self._outbox: asyncio.Queue[str] = asyncio.Queue()
        self._pump: asyncio.Task[None] | None = None
        self._pending_clarify: _PendingClarify | None = None
        self._pending_approval: _PendingApproval | None = None
        self._capabilities = SurfaceCapabilities(
            streaming=False,
            clarify=True,
            approval=True,
            rich_markdown=self.rich_markdown,
            max_message_chars=self.max_message_chars,
        )

    @property
    def capabilities(self) -> SurfaceCapabilities:
        return self._capabilities

    @property
    def channel_id(self) -> str:
        return self._channel_id

    # ------------------------------------------------------------------ lifecycle

    async def start(self, session_id: str) -> None:
        self._session_id = session_id
        self._closed = False
        if self._pump is None or self._pump.done():
            self._pump = asyncio.create_task(self._drain_outbox())

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._pending_clarify is not None and not self._pending_clarify.future.done():
            self._pending_clarify.future.set_result(None)
        self._pending_clarify = None
        if self._pending_approval is not None and not self._pending_approval.future.done():
            self._pending_approval.future.set_result(ApprovalOutcome.DENIED)
        self._pending_approval = None
        if self._pump is not None:
            self._pump.cancel()
            await asyncio.gather(self._pump, return_exceptions=True)
            self._pump = None

    # ------------------------------------------------------------------ events out

    def render(self, event: AgentEvent) -> None:
        text = self.format_event(event)
        if text:
            for chunk in self.split(text):
                self._outbox.put_nowait(chunk)

    def format_event(self, event: AgentEvent) -> str | None:
        """The curated subset a chat channel wants. Deltas and bookkeeping are silent by design."""
        payload = event.payload
        if isinstance(payload, TextCompleted):
            return payload.text
        if isinstance(payload, ToolFailed):
            return f"tool {payload.name} failed ({payload.error_code}): {payload.message}"
        if isinstance(payload, Error):
            return f"error ({payload.code}): {payload.message}"
        if isinstance(payload, Interrupted):
            return f"interrupted during {payload.phase}"
        if isinstance(payload, ContextOverflow):
            return f"context overflow: {payload.requested_tokens} > {payload.budget_tokens}"
        if isinstance(payload, SessionEnded):
            return f"session ended: {payload.reason}"
        return None

    def split(self, text: str) -> list[str]:
        """Chunk to the platform's message limit, preferring a newline boundary."""
        limit = self.max_message_chars
        if len(text) <= limit:
            return [text]
        chunks: list[str] = []
        remaining = text
        while len(remaining) > limit:
            cut = remaining.rfind("\n", 0, limit)
            if cut <= 0:
                cut = limit
            chunks.append(remaining[:cut])
            remaining = remaining[cut:].lstrip("\n")
        if remaining:
            chunks.append(remaining)
        return chunks

    async def _drain_outbox(self) -> None:
        while True:
            text = await self._outbox.get()
            try:
                await self._client.send(self._channel_id, text)
            except OSError:
                # A chat channel going away is not a reason to kill the session.
                continue

    # ------------------------------------------------------------------ events in

    async def events(self) -> AsyncIterator[Inbound]:
        while not self._closed:
            try:
                messages = await self._client.poll(timeout_s=self._poll_timeout_s)
            except OSError:
                await asyncio.sleep(min(self._poll_timeout_s, 0.5))
                continue
            if not messages:
                await asyncio.sleep(0.01)
                continue
            for message in messages:
                if message.channel_id != self._channel_id:
                    continue
                if self._route_answer(message):
                    continue
                yield Inbound(kind=InboundEvent.USER_MESSAGE, text=message.text)

    def _route_answer(self, message: GatewayMessage) -> bool:
        """Consume a reply that belongs to a pending question; False means it is a new turn."""
        pending_clarify = self._pending_clarify
        if pending_clarify is not None and message.channel_id == pending_clarify.channel_id:
            answer = "" if message.text.strip() == "/skip" else message.text
            if not pending_clarify.future.done():
                pending_clarify.future.set_result(answer or None)
            return True

        pending_approval = self._pending_approval
        if pending_approval is None or message.channel_id != pending_approval.channel_id:
            return False
        outcome = _approval_outcome(message.text)
        if outcome is None:
            if not pending_approval.prompted:
                pending_approval.prompted = True
                self._outbox.put_nowait("Reply y (yes), a (always) or n (no).")
            elif not pending_approval.future.done():
                pending_approval.future.set_result(ApprovalOutcome.DENIED)
            return True
        if not pending_approval.future.done():
            pending_approval.future.set_result(outcome)
        return True

    # ------------------------------------------------------------------ questions

    async def request_clarify(self, request: ClarifyRequest) -> ClarifyAnswer:
        question_id = request.question_id or ids.new_call_id()
        future: asyncio.Future[str | None] = asyncio.get_running_loop().create_future()
        self._pending_clarify = _PendingClarify(
            channel_id=self._channel_id, question_id=question_id, future=future
        )
        prompt = request.question
        if request.options:
            prompt += "\n" + "\n".join(f"- {option}" for option in request.options)
        self._outbox.put_nowait(f"{prompt}\n(reply with your answer, or /skip)")
        try:
            answer = await asyncio.wait_for(future, timeout=self._answer_timeout_s)
        except TimeoutError:
            answer = None
        finally:
            self._pending_clarify = None
        if answer is None:
            return ClarifyAnswer(answered=False, source=self.name)
        return ClarifyAnswer(answered=True, text=answer, source=self.name)

    async def request_approval(self, request: ApprovalRequested) -> ApprovalOutcome:
        future: asyncio.Future[ApprovalOutcome] = asyncio.get_running_loop().create_future()
        self._pending_approval = _PendingApproval(
            channel_id=self._channel_id, call_id=request.call_id, future=future
        )
        self._outbox.put_nowait(
            f"approve {request.name}? {request.reason}\n{request.preview}\n"
            "reply y (yes), a (always) or n (no)"
        )
        try:
            return await asyncio.wait_for(future, timeout=self._answer_timeout_s)
        except TimeoutError:
            return ApprovalOutcome.DENIED
        finally:
            self._pending_approval = None


def _approval_outcome(text: str) -> ApprovalOutcome | None:
    lowered = text.strip().lower()
    if lowered in {"y", "yes", "approve"}:
        return ApprovalOutcome.APPROVED
    if lowered in {"a", "always"}:
        return ApprovalOutcome.APPROVED_ALWAYS
    if lowered in {"n", "no", "deny"}:
        return ApprovalOutcome.DENIED
    return None

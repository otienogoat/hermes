"""HTTP/WS surface: JSON events out, REST commands in.

`render` is synchronous by contract (§9.2), so it only serializes and appends to per-connection
bounded queues. The loop never awaits a socket. Pending clarify questions are surface frames rather
than new event types (M6 decision 5); approvals reuse `ApprovalRequested`, which the loop already
emits before it waits for an answer.

The surface holds no policy: it forwards events and resolves the two futures the loop's handlers
give it. Routing and session lifecycle live in the composition root.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import cast

from hermes.agent.approval import ApprovalOutcome
from hermes.core import ids
from hermes.core.events import AgentEvent, ApprovalRequested
from hermes.surfaces.base import (
    ClarifyAnswer,
    ClarifyRequest,
    Inbound,
    InboundEvent,
    Surface,
    SurfaceCapabilities,
)

Frame = dict[str, object]

DEFAULT_QUEUE_SIZE = 1024
CLOSE_POLL_S = 0.5


@dataclass(eq=False)
class Subscriber:
    """One websocket's outbound queue. `overflowed` is set by `render`, read by the sender."""

    queue: asyncio.Queue[Frame]
    overflowed: bool = False


class ApiServerSurface(Surface):
    name = "http"

    def __init__(
        self,
        *,
        capabilities: SurfaceCapabilities | None = None,
        queue_size: int = DEFAULT_QUEUE_SIZE,
    ) -> None:
        self._capabilities = capabilities or SurfaceCapabilities(max_message_chars=16_384)
        self._queue_size = queue_size
        self._session_id = ""
        self._closed = False
        self._abandoned = False
        self._subscribers: set[Subscriber] = set()
        self._pending_clarify: dict[str, asyncio.Future[ClarifyAnswer]] = {}
        self._pending_approval: dict[str, asyncio.Future[ApprovalOutcome]] = {}
        self._inbound: asyncio.Queue[Inbound] = asyncio.Queue()

    @property
    def capabilities(self) -> SurfaceCapabilities:
        return self._capabilities

    @property
    def session_id(self) -> str:
        return self._session_id

    async def start(self, session_id: str) -> None:
        self._session_id = session_id
        self._closed = False
        self._abandoned = False

    async def close(self) -> None:
        """Resolve everything the loop could still be waiting on, then close the queues."""
        if self._closed:
            return
        self._closed = True
        for future in tuple(self._pending_clarify.values()):
            if not future.done():
                future.set_result(ClarifyAnswer(answered=False, source="http"))
        self._pending_clarify.clear()
        for approval in tuple(self._pending_approval.values()):
            if not approval.done():
                approval.set_result(ApprovalOutcome.DENIED)
        self._pending_approval.clear()
        self._publish({"frame": "closed", "session_id": self._session_id})
        self._subscribers.clear()
        if not self._inbound.full():
            self._inbound.put_nowait(Inbound(kind=InboundEvent.CLOSE))

    # ------------------------------------------------------------------ events out

    def render(self, event: AgentEvent) -> None:
        self._publish(
            {
                "frame": "event",
                "type": event.type.value,
                "event": event.to_dict(),
            }
        )

    def publish_turn(self, *, active: bool) -> None:
        """Tell clients whether a turn is running, so a 409 is predictable, not a surprise."""
        self._publish(
            {"frame": "turn", "session_id": self._session_id, "active": active}
        )

    def subscribe(self) -> Subscriber:
        subscriber = Subscriber(queue=asyncio.Queue(maxsize=self._queue_size))
        self._subscribers.add(subscriber)
        # A reconnecting client can answer again; only an empty room after a disconnect denies.
        self._abandoned = False
        return subscriber

    def unsubscribe(self, subscriber: Subscriber) -> None:
        self._subscribers.discard(subscriber)

    def _publish(self, frame: Frame) -> None:
        for subscriber in tuple(self._subscribers):
            if subscriber.overflowed:
                continue
            try:
                subscriber.queue.put_nowait(frame)
            except asyncio.QueueFull:
                # A slow reader must not stall the loop or silently lose a middle frame: mark it
                # and let the sender close with 1013 so the client reconnects and replays.
                subscriber.overflowed = True

    # ------------------------------------------------------------------ events in

    def events(self) -> AsyncIterator[Inbound]:
        async def _drain() -> AsyncIterator[Inbound]:
            while True:
                item = await self._inbound.get()
                if item.kind is InboundEvent.CLOSE:
                    return
                yield item

        return _drain()

    def accept_message(self, text: str) -> None:
        """Record an inbound REST message for observers of `events()`.

        WS clients drive the loop through REST, so this queue is for surface tests and embedders,
        not a second command path.
        """
        if not self._inbound.full():
            self._inbound.put_nowait(Inbound(kind=InboundEvent.USER_MESSAGE, text=text))

    # ------------------------------------------------------------------ questions

    def has_subscribers(self) -> bool:
        return bool(self._subscribers)

    def abandon_questions(self) -> None:
        """A disconnected client cannot answer: unanswered clarify, denied approval (§9.5).

        The flag matters when the loop is between rendering an approval and registering its
        future: without it, the disconnect clears an empty map and the later request waits forever.
        """
        self._abandoned = True
        for future in tuple(self._pending_clarify.values()):
            if not future.done():
                future.set_result(ClarifyAnswer(answered=False, source="http"))
        self._pending_clarify.clear()
        for approval in tuple(self._pending_approval.values()):
            if not approval.done():
                approval.set_result(ApprovalOutcome.DENIED)
        self._pending_approval.clear()

    def _unanswerable(self) -> bool:
        """True when no client is present to answer a question this surface is about to ask."""
        return self._closed or (self._abandoned and not self._subscribers)

    async def request_clarify(self, request: ClarifyRequest) -> ClarifyAnswer:
        if not self._capabilities.clarify or self._unanswerable():
            return ClarifyAnswer(answered=False, source="http")
        question_id = request.question_id or ids.new_call_id()
        future: asyncio.Future[ClarifyAnswer] = asyncio.get_running_loop().create_future()
        self._pending_clarify[question_id] = future
        self._publish(
            {
                "frame": "clarify",
                "id": question_id,
                "session_id": self._session_id,
                "question": request.question,
                "options": list(request.options),
            }
        )
        try:
            return await future
        finally:
            self._pending_clarify.pop(question_id, None)

    def answer_clarify(self, text: str, *, question_id: str | None = None) -> bool:
        """Resolve the named question, or the only pending one. False when nothing is pending."""
        future = self._select_question(question_id)
        if future is None:
            return False
        if not future.done():
            future.set_result(ClarifyAnswer(answered=True, text=text, source="http"))
        self._publish(
            {
                "frame": "clarify_resolved",
                "id": question_id or "",
                "session_id": self._session_id,
                "answered": True,
            }
        )
        return True

    def _select_question(self, question_id: str | None) -> asyncio.Future[ClarifyAnswer] | None:
        if question_id is not None:
            return self._pending_clarify.get(question_id)
        if len(self._pending_clarify) == 1:
            return next(iter(self._pending_clarify.values()))
        return None

    async def request_approval(self, request: ApprovalRequested) -> ApprovalOutcome:
        if not self._capabilities.approval or self._unanswerable():
            return ApprovalOutcome.DENIED
        future: asyncio.Future[ApprovalOutcome] = asyncio.get_running_loop().create_future()
        self._pending_approval[request.call_id] = future
        try:
            return await future
        finally:
            self._pending_approval.pop(request.call_id, None)

    def resolve_approval(self, call_id: str, outcome: ApprovalOutcome) -> bool:
        future = self._pending_approval.get(call_id)
        if future is None or future.done():
            return False
        future.set_result(outcome)
        return True

    def pending_approvals(self) -> tuple[str, ...]:
        return tuple(self._pending_approval)


def frame_event(event: AgentEvent) -> Frame:
    """One event as a WS frame. Kept next to the surface so tests use the same shape."""
    return cast(Frame, {"frame": "event", "type": event.type.value, "event": event.to_dict()})

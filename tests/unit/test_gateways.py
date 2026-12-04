"""The gateway surface over a fake client: clarify, approval, chunking, silent event subset."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from datetime import UTC, datetime

from hermes.agent.approval import ApprovalOutcome
from hermes.core.events import (
    AgentEvent,
    ApprovalRequested,
    EventPayload,
    SessionEnded,
    TextCompleted,
    TextDelta,
)
from hermes.surfaces.base import ClarifyRequest
from hermes.surfaces.gateways.base import GatewaySurface
from hermes.surfaces.gateways.client import GatewayMessage
from hermes.surfaces.gateways.platforms import DiscordGateway, SlackGateway, TelegramGateway

NOW = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)


class FakeClient:
    """In-memory `GatewayClient`: pushes are queued, sends are recorded."""

    def __init__(self) -> None:
        self.queue: asyncio.Queue[GatewayMessage] = asyncio.Queue()
        self.sent: list[str] = []

    async def poll(self, *, timeout_s: float) -> list[GatewayMessage]:
        try:
            return [await asyncio.wait_for(self.queue.get(), timeout=timeout_s)]
        except TimeoutError:
            return []

    async def send(self, channel_id: str, text: str) -> None:
        self.sent.append(text)

    def push(self, text: str, channel: str = "chan") -> None:
        self.queue.put_nowait(
            GatewayMessage(channel_id=channel, user_id="user", text=text, message_id="m1")
        )


async def wait_for(predicate: Callable[[], bool], seconds: float = 2.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + seconds
    while not predicate():
        if loop.time() > deadline:
            raise AssertionError("condition not met in time")
        await asyncio.sleep(0.01)


async def consume(surface: GatewaySurface) -> None:
    async for _ in surface.events():
        pass


def event(payload: EventPayload) -> AgentEvent:
    return AgentEvent.create(session_id="ses_1", turn_id="trn_1", seq=1, ts=NOW, payload=payload)


async def test_clarify_is_answered_by_the_next_message() -> None:
    client = FakeClient()
    surface = DiscordGateway(client, channel_id="chan", answer_timeout_s=2)
    await surface.start("ses_1")
    consumer = asyncio.create_task(consume(surface))
    try:
        task = asyncio.create_task(
            surface.request_clarify(
                ClarifyRequest(question="Which colour?", options=("red", "blue"))
            )
        )
        await wait_for(lambda: any("Which colour?" in text for text in client.sent))
        client.push("blue")
        answer = await task
    finally:
        consumer.cancel()
        await asyncio.gather(consumer, return_exceptions=True)
        await surface.close()

    assert answer.answered is True
    assert answer.text == "blue"
    assert answer.source == "discord"


async def test_skip_answers_a_clarify_with_nothing() -> None:
    client = FakeClient()
    surface = TelegramGateway(client, channel_id="chan", answer_timeout_s=2)
    await surface.start("ses_1")
    consumer = asyncio.create_task(consume(surface))
    try:
        task = asyncio.create_task(surface.request_clarify(ClarifyRequest(question="Proceed?")))
        await wait_for(lambda: any("Proceed?" in text for text in client.sent))
        client.push("/skip")
        answer = await task
    finally:
        consumer.cancel()
        await asyncio.gather(consumer, return_exceptions=True)
        await surface.close()

    assert answer.answered is False


async def test_approval_maps_letters_and_reprompts_once() -> None:
    client = FakeClient()
    surface = SlackGateway(client, channel_id="chan", answer_timeout_s=2)
    await surface.start("ses_1")
    consumer = asyncio.create_task(consume(surface))
    request = ApprovalRequested(
        call_id="cal_1",
        name="terminal",
        reason="the tool can modify the system",
        preview="echo hi",
        options=("approve", "approve_always", "deny"),
    )
    try:
        task = asyncio.create_task(surface.request_approval(request))
        await wait_for(lambda: any("approve terminal" in text for text in client.sent))
        client.push("what?")
        await wait_for(lambda: any("Reply y" in text for text in client.sent))
        client.push("a")
        outcome = await task
    finally:
        consumer.cancel()
        await asyncio.gather(consumer, return_exceptions=True)
        await surface.close()

    assert outcome is ApprovalOutcome.APPROVED_ALWAYS


async def test_render_sends_completed_text_and_stays_silent_for_deltas() -> None:
    client = FakeClient()
    surface = TelegramGateway(client, channel_id="chan")
    await surface.start("ses_1")
    try:
        surface.render(event(TextDelta.create(text="par", index=0)))
        surface.render(event(TextCompleted(text="partial answer")))
        surface.render(
            event(
                SessionEnded(
                    reason="completed", iterations=1, duration_ms=5, total_tokens=3
                )
            )
        )
        await wait_for(lambda: len(client.sent) == 2)
    finally:
        await surface.close()

    assert client.sent == ["partial answer", "session ended: completed"]


async def test_each_platform_chunks_to_its_own_limit() -> None:
    for gateway, limit in (
        (TelegramGateway, 4096),
        (DiscordGateway, 2000),
        (SlackGateway, 4000),
    ):
        client = FakeClient()
        surface = gateway(client, channel_id="chan")
        assert surface.capabilities.max_message_chars == limit
        chunks = surface.split("x" * (limit * 2 + 5))
        assert all(len(chunk) <= limit for chunk in chunks)
        assert "".join(chunks) == "x" * (limit * 2 + 5)


async def test_messages_for_another_channel_are_ignored() -> None:
    client = FakeClient()
    surface = DiscordGateway(client, channel_id="chan")
    await surface.start("ses_1")
    opened: list[str] = []

    async def drive() -> None:
        async for inbound in surface.events():
            opened.append(inbound.text)

    consumer = asyncio.create_task(drive())
    try:
        client.push("elsewhere", channel="other")
        client.push("here", channel="chan")
        await wait_for(lambda: opened == ["here"])
    finally:
        consumer.cancel()
        await asyncio.gather(consumer, return_exceptions=True)
        await surface.close()

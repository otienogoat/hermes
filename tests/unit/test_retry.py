"""The single retry policy: R1-R6 from `llm/retry.py`."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence

import pytest

from hermes.core.clock import FakeClock
from hermes.core.events import FinishReason
from hermes.llm.errors import (
    AuthError,
    ConnectionError_,
    ProtocolError,
    RateLimitError,
    ServerError,
    TimeoutError_,
    TransportError,
)
from hermes.llm.retry import RetryPolicy, retry_stream
from hermes.llm.transport import Transport, TransportCapabilities
from hermes.llm.types import ChatRequest, StreamEvent, StreamKind


def request() -> ChatRequest:
    return ChatRequest(model="fake/echo", messages=())


class Step:
    """One attempt: either raise before the first chunk, or yield a fixed stream."""

    def __init__(self, *, error: TransportError | None = None, text: str = "") -> None:
        self.error = error
        self.text = text


class SequenceTransport(Transport):
    name = "sequence"
    capabilities = TransportCapabilities()

    def __init__(self, steps: Sequence[Step]) -> None:
        self._steps = list(steps)
        self.calls = 0

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        del request
        self.calls += 1
        if not self._steps:
            yield StreamEvent(kind=StreamKind.FINISH, finish_reason=FinishReason.STOP)
            return
        step = self._steps.pop(0)
        if step.error is not None:
            raise step.error
        if step.text:
            yield StreamEvent(kind=StreamKind.TEXT, text=step.text)
        yield StreamEvent(kind=StreamKind.FINISH, finish_reason=FinishReason.STOP)

    async def close(self) -> None:
        return None


class CancelTransport(Transport):
    name = "cancel"
    capabilities = TransportCapabilities()

    def __init__(self) -> None:
        self.calls = 0

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        del request
        self.calls += 1
        raise asyncio.CancelledError
        yield  # pragma: no cover - makes this an async generator

    async def close(self) -> None:
        return None


async def collect(transport: Transport, policy: RetryPolicy, clock: FakeClock) -> list[StreamEvent]:
    return [event async for event in retry_stream(transport, request(), policy=policy, clock=clock)]


def policy(**kwargs: float | int) -> RetryPolicy:
    defaults: dict[str, float | int] = {"max_attempts": 3, "base_delay_s": 0.5, "jitter": 0.0}
    defaults.update(kwargs)
    return RetryPolicy(**defaults)  # type: ignore[arg-type]


async def test_r1_no_retry_after_the_first_chunk() -> None:
    class AfterFirstChunk(Transport):
        name = "after"
        capabilities = TransportCapabilities()

        def __init__(self) -> None:
            self.calls = 0

        async def stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
            del request
            self.calls += 1
            yield StreamEvent(kind=StreamKind.TEXT, text="hello")
            yield StreamEvent(kind=StreamKind.ERROR, error=ServerError("dropped", status=500))

        async def close(self) -> None:
            return None

    transport = AfterFirstChunk()
    clock = FakeClock()
    events = await collect(transport, policy(), clock)
    assert [event.kind for event in events] == [StreamKind.TEXT, StreamKind.ERROR]
    assert transport.calls == 1
    assert clock.sleeps == []


async def test_r2_rate_limit_is_retried_then_succeeds() -> None:
    transport = SequenceTransport([Step(error=RateLimitError("slow", status=429)), Step(text="ok")])
    clock = FakeClock()
    events = await collect(transport, policy(), clock)
    assert transport.calls == 2
    assert events[0].kind is StreamKind.TEXT
    assert clock.sleeps == [0.5]


async def test_r2_server_and_connection_errors_are_retryable() -> None:
    errors = (ServerError("boom", status=503), ConnectionError_("reset"), TimeoutError_("late"))
    for error in errors:
        transport = SequenceTransport([Step(error=error), Step(text="ok")])
        events = await collect(transport, policy(), FakeClock())
        assert transport.calls == 2, error
        assert events[0].kind is StreamKind.TEXT


async def test_r3_terminal_status_is_not_retried() -> None:
    transport = SequenceTransport([Step(error=AuthError("no key", status=401))])
    events = await collect(transport, policy(), FakeClock())
    assert transport.calls == 1
    assert events[-1].kind is StreamKind.ERROR
    assert events[-1].error is not None
    assert events[-1].error.status == 401


async def test_r3_context_overflow_is_not_retried() -> None:
    error = TransportError("too long", status=400, retryable=False)
    transport = SequenceTransport([Step(error=error)])
    await collect(transport, policy(), FakeClock())
    assert transport.calls == 1


async def test_r3_protocol_error_retried_once_only() -> None:
    error = ProtocolError("bad json")
    transport = SequenceTransport([Step(error=error), Step(error=error)])
    await collect(transport, policy(), FakeClock())
    assert transport.calls == 2


async def test_r4_retry_after_wins_over_computed_delay() -> None:
    transport = SequenceTransport(
        [Step(error=RateLimitError("slow", status=429, retry_after_s=2.5)), Step(text="ok")]
    )
    clock = FakeClock()
    await collect(transport, policy(base_delay_s=10.0), clock)
    assert clock.sleeps == [2.5]


async def test_r4_absurd_retry_after_is_capped_by_policy() -> None:
    transport = SequenceTransport(
        [Step(error=RateLimitError("slow", status=429, retry_after_s=600)), Step(text="ok")]
    )
    clock = FakeClock()
    await collect(transport, policy(base_delay_s=1.0, max_delay_s=4.0), clock)
    assert clock.sleeps == [1.0]


async def test_r5_exhaustion_yields_an_error_and_does_not_raise() -> None:
    transport = SequenceTransport(
        [Step(error=ServerError("boom", status=500)) for _ in range(3)]
    )
    events = await collect(transport, policy(max_attempts=3), FakeClock())
    assert transport.calls == 3
    assert events[-1].kind is StreamKind.ERROR


async def test_r6_cancellation_propagates_and_is_not_retried() -> None:
    transport = CancelTransport()
    with pytest.raises(asyncio.CancelledError):
        await collect(transport, policy(), FakeClock())
    assert transport.calls == 1


def test_delay_is_exponential_and_capped() -> None:
    value = RetryPolicy(base_delay_s=1.0, max_delay_s=3.0, jitter=0.0)
    assert value.delay_for(1) == 1.0
    assert value.delay_for(2) == 2.0
    assert value.delay_for(3) == 3.0
    assert value.delay_for(10) == 3.0


def test_jitter_stays_within_declared_bounds() -> None:
    value = RetryPolicy(base_delay_s=10.0, max_delay_s=20.0, jitter=0.2)
    assert value.delay_for(1, rand=0.0) == pytest.approx(8.0)
    assert value.delay_for(1, rand=1.0) == pytest.approx(12.0)


def test_retryable_classification() -> None:
    value = RetryPolicy()
    assert value.is_retryable(RateLimitError("x"))
    assert value.is_retryable(ServerError("x"))
    assert value.is_retryable(TransportError("x", status=502))
    assert not value.is_retryable(TransportError("x", status=404))
    assert not value.is_retryable(AuthError("x", status=403))

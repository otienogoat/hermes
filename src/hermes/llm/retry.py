"""The single retry policy.

Rules, each tested:

R1  Retry only while nothing has been yielded.  Once a token reached the caller, a retry would
    duplicate it.
R2  429 / 5xx / timeout / connection-reset are retryable.
R3  400 / 401 / 403 / 404 / 422 / context-overflow are terminal.
R4  A sane ``Retry-After`` wins over the computed delay.
R5  Exhaustion yields ``StreamEvent(kind=ERROR)``; no exception escapes into the loop.
R6  Cancellation propagates and is never retried.
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass

from hermes.core.clock import Clock
from hermes.core.events import FinishReason
from hermes.llm.errors import (
    ConnectionError_,
    ProtocolError,
    RateLimitError,
    ServerError,
    TimeoutError_,
    TransportError,
)
from hermes.llm.transport import Transport
from hermes.llm.types import ChatRequest, StreamEvent, StreamKind

RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})
TERMINAL_STATUS = frozenset({400, 401, 403, 404, 405, 422})


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    max_attempts: int = 4
    base_delay_s: float = 1.0
    max_delay_s: float = 20.0
    jitter: float = 0.2

    def delay_for(self, attempt: int, *, rand: float | None = None) -> float:
        exponential = self.base_delay_s * float(2 ** max(0, attempt - 1))
        capped = min(exponential, self.max_delay_s)
        sample = random.random() if rand is None else rand
        return capped * (1.0 - self.jitter + 2.0 * self.jitter * sample)

    def is_retryable(self, error: TransportError, *, attempt: int = 1) -> bool:
        if error.status is not None and error.status in TERMINAL_STATUS:
            return False
        if isinstance(error, (RateLimitError, ServerError, TimeoutError_, ConnectionError_)):
            return True
        if isinstance(error, ProtocolError) and attempt == 1:
            return True
        if error.status is not None and error.status in RETRYABLE_STATUS:
            return True
        return error.retryable


async def retry_stream(
    transport: Transport,
    request: ChatRequest,
    *,
    policy: RetryPolicy,
    clock: Clock,
    on_retry: Callable[[int, TransportError, float], None] | None = None,
) -> AsyncIterator[StreamEvent]:
    attempt = 0
    while True:
        attempt += 1
        yielded = False
        try:
            async for event in transport.stream(request):
                yielded = True
                yield event
            return
        except asyncio.CancelledError:
            raise
        except TransportError as error:
            if yielded or not policy.is_retryable(error, attempt=attempt):
                yield StreamEvent(kind=StreamKind.ERROR, error=error)
                return
            if attempt >= policy.max_attempts:
                yield StreamEvent(kind=StreamKind.ERROR, error=error)
                return
            delay = _delay_for(error, policy, attempt)
            if on_retry is not None:
                on_retry(attempt, error, delay)
            await clock.sleep(delay)


def _delay_for(error: TransportError, policy: RetryPolicy, attempt: int) -> float:
    if error.retry_after_s is not None and 0 <= error.retry_after_s <= policy.max_delay_s:
        return error.retry_after_s
    return policy.delay_for(attempt)


def failed_finish(error: TransportError) -> StreamEvent:
    """Convenience for transport implementations: the terminal event for an unrecoverable error."""
    del error
    return StreamEvent(kind=StreamKind.FINISH, finish_reason=FinishReason.ERROR)

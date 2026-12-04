"""Gateway client protocol: the one seam between a chat platform and a surface.

A gateway never imports a vendor SDK. It is handed a `GatewayClient`, which turns a platform's
polling API and send call into two async methods over platform-neutral `GatewayMessage` values. That
is what makes the translation testable with a fake and keeps Telegram/Discord/Slack knowledge out of
the surface (PLAN.md §9.5, M6 decision 7).
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True, slots=True)
class GatewayMessage:
    """One inbound chat message, already normalised across platforms."""

    channel_id: str
    user_id: str
    text: str
    message_id: str = ""


class GatewayClient(Protocol):
    """Polling client. `poll` returns whatever arrived since the last call; no webhook listener."""

    async def poll(self, *, timeout_s: float) -> Sequence[GatewayMessage]: ...

    async def send(self, channel_id: str, text: str) -> None: ...


PollFn = Callable[[float], Awaitable[Sequence[GatewayMessage]]]
SendFn = Callable[[str, str], Awaitable[None]]


class CallbackGatewayClient:
    """A `GatewayClient` over two callables.

    Real clients wrap stdlib HTTP calls in these; tests wrap an in-memory queue. The surface code is
    identical either way, which is the point of the protocol.
    """

    def __init__(self, *, poll: PollFn, send: SendFn) -> None:
        self._poll = poll
        self._send = send

    async def poll(self, *, timeout_s: float) -> Sequence[GatewayMessage]:
        return await self._poll(timeout_s)

    async def send(self, channel_id: str, text: str) -> None:
        await self._send(channel_id, text)

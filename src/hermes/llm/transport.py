"""Transport ABC and declared capabilities.

Contract (PLAN.md §4.2): ``stream()`` may raise `TransportError` only before its first yield.
After that, failures arrive as ``StreamEvent(kind=ERROR)``, because `llm/retry.py` is only allowed
to retry work that has not reached the user.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import ClassVar, Literal, Self

from hermes.llm.types import ChatRequest, StreamEvent

PromptCache = Literal["none", "prefix", "auto"]


@dataclass(frozen=True, slots=True)
class TransportCapabilities:
    native_tools: bool = True
    parallel_tool_calls: bool = False
    streaming: bool = True
    json_mode: bool = False
    reasoning: bool = False
    prompt_cache: PromptCache = "none"
    max_context: int = 128_000
    max_output: int = 8_192
    tokenizer: str = "heuristic"


class Transport(ABC):
    name: ClassVar[str]
    capabilities: ClassVar[TransportCapabilities]

    @abstractmethod
    def stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        """Yield provider-neutral events for one turn."""

    @abstractmethod
    async def close(self) -> None: ...

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

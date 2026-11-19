"""Scripted transport for tests and for the CLI's offline mode.

Failure modes from the reference project are expressible as scripts: a retryable error before the
first chunk, an error after one chunk (must not retry), malformed JSON arguments, a call to an
unknown tool, and a truncated tool call. No network, no clock, no randomness.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass, field

from hermes.core import ids
from hermes.core.events import FinishReason
from hermes.llm.errors import TransportError
from hermes.llm.transport import Transport, TransportCapabilities
from hermes.llm.types import (
    ChatRequest,
    StreamEvent,
    StreamKind,
    UsageStats,
)

MAX_CHUNKS_PER_TURN = 4096


@dataclass(frozen=True, slots=True)
class ScriptedCall:
    name: str
    arguments: Mapping[str, object] = field(default_factory=dict)
    call_id: str | None = None
    raw_arguments: str | None = None
    truncated: bool = False


@dataclass(frozen=True, slots=True)
class TurnScript:
    text: str = ""
    reasoning: str = ""
    tool_calls: tuple[ScriptedCall, ...] = ()
    finish_reason: FinishReason | None = None
    error: TransportError | None = None
    error_after_first_chunk: bool = False
    usage: UsageStats | None = None
    chunk_size: int = 8


class FakeTransport(Transport):
    name = "fake"
    capabilities = TransportCapabilities(
        native_tools=True,
        parallel_tool_calls=False,
        streaming=True,
        json_mode=False,
        reasoning=True,
        prompt_cache="none",
        max_context=1_000_000,
        max_output=32_000,
        tokenizer="heuristic",
    )

    def __init__(self, script: Sequence[TurnScript], *, default_text: str = "") -> None:
        self._script = tuple(script)
        self._default_text = default_text
        self._cursor = 0
        self._requests: list[ChatRequest] = []
        self.closed = False

    def requests(self) -> tuple[ChatRequest, ...]:
        return tuple(self._requests)

    def _next(self) -> TurnScript:
        if self._cursor < len(self._script):
            script = self._script[self._cursor]
            self._cursor += 1
            return script
        return TurnScript(text=self._default_text)

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        self._requests.append(request)
        script = self._next()
        if script.error is not None and not script.error_after_first_chunk:
            raise script.error

        for index, chunk in enumerate(_chunks(script.text, script.chunk_size)):
            yield StreamEvent(kind=StreamKind.TEXT, index=index, text=chunk)
            if script.error is not None and script.error_after_first_chunk:
                yield StreamEvent(kind=StreamKind.ERROR, error=script.error)
                return

        for reasoning_index, chunk in enumerate(_chunks(script.reasoning, script.chunk_size)):
            yield StreamEvent(kind=StreamKind.REASONING, index=reasoning_index, text=chunk)

        for index, call in enumerate(script.tool_calls):
            call_id = call.call_id or ids.new_call_id()
            yield StreamEvent(
                kind=StreamKind.TOOL_CALL_START, index=index, call_id=call_id, name=call.name
            )
            raw = call.raw_arguments if call.raw_arguments is not None else _dump(call.arguments)
            for fragment in _chunks(raw, max(1, script.chunk_size)):
                yield StreamEvent(
                    kind=StreamKind.TOOL_CALL_ARGS, index=index, call_id=call_id,
                    args_fragment=fragment,
                )
            if not call.truncated:
                yield StreamEvent(
                    kind=StreamKind.TOOL_CALL_END, index=index, call_id=call_id, name=call.name
                )

        usage = script.usage or UsageStats(
            prompt_tokens=_estimate(request),
            completion_tokens=max(1, (len(script.text) + len(script.reasoning)) // 4),
        )
        yield StreamEvent(kind=StreamKind.USAGE, usage=usage)

        finish = script.finish_reason
        if finish is None:
            finish = FinishReason.TOOL_CALLS if script.tool_calls else FinishReason.STOP
        yield StreamEvent(kind=StreamKind.FINISH, finish_reason=finish)

    async def close(self) -> None:
        self.closed = True


# --------------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------------


def _chunks(text: str, size: int) -> list[str]:
    if not text:
        return []
    step = max(1, size)
    return [text[i : i + step] for i in range(0, min(len(text), step * MAX_CHUNKS_PER_TURN), step)]


def _dump(arguments: Mapping[str, object]) -> str:
    return json.dumps(dict(arguments), ensure_ascii=False)


def _estimate(request: ChatRequest) -> int:
    chars = sum(len(message.text()) for message in request.messages)
    return max(1, chars // 4)

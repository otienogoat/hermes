"""Stream accumulation and text-mode tool parsing.

`StreamAccumulator` is the only place raw stream fragments become a turn: it concatenates text,
assembles tool-call arguments by index, and decides whether an unparsable call is *malformed* or
*truncated*. Both are reported, never repaired (PLAN.md §A0.5): guessing a missing brace produces
silently wrong arguments, which is worse than one extra turn.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field

from hermes.core import ids
from hermes.core.events import FinishReason
from hermes.llm.errors import TransportError
from hermes.llm.types import StreamEvent, StreamKind, UsageStats

_TOOL_FENCE = re.compile(r"```tool[ \t]*\r?\n(?P<body>.*?)```", re.DOTALL)


@dataclass(frozen=True, slots=True)
class ParsedCall:
    call_id: str
    name: str
    raw_arguments: str
    arguments: Mapping[str, object]
    parse_error: str | None = None


@dataclass(frozen=True, slots=True)
class AccumulatedTurn:
    text: str
    reasoning: str
    calls: tuple[ParsedCall, ...]
    finish_reason: FinishReason
    usage: UsageStats | None
    error: TransportError | None


@dataclass(slots=True)
class _CallBuffer:
    call_id: str = ""
    name: str = ""
    fragments: list[str] = field(default_factory=list)
    ended: bool = False


class StreamAccumulator:
    def __init__(self) -> None:
        self._text: list[str] = []
        self._reasoning: list[str] = []
        self._calls: dict[int, _CallBuffer] = {}
        self._finish: FinishReason | None = None
        self._usage: UsageStats | None = None
        self._error: TransportError | None = None

    @property
    def text(self) -> str:
        return "".join(self._text)

    @property
    def reasoning(self) -> str:
        return "".join(self._reasoning)

    def consume(self, event: StreamEvent) -> None:
        match event.kind:
            case StreamKind.TEXT:
                self._text.append(event.text)
            case StreamKind.REASONING:
                self._reasoning.append(event.text)
            case StreamKind.TOOL_CALL_START:
                buffer = self._calls.setdefault(event.index, _CallBuffer())
                buffer.call_id = event.call_id or buffer.call_id or ids.new_call_id()
                buffer.name = event.name or buffer.name
            case StreamKind.TOOL_CALL_ARGS:
                buffer = self._calls.setdefault(event.index, _CallBuffer())
                if not buffer.call_id:
                    buffer.call_id = event.call_id or ids.new_call_id()
                buffer.fragments.append(event.args_fragment)
            case StreamKind.TOOL_CALL_END:
                buffer = self._calls.setdefault(event.index, _CallBuffer())
                buffer.ended = True
                if event.call_id and not buffer.call_id:
                    buffer.call_id = event.call_id
                if event.name and not buffer.name:
                    buffer.name = event.name
            case StreamKind.USAGE:
                self._usage = event.usage
            case StreamKind.FINISH:
                self._finish = event.finish_reason
            case StreamKind.ERROR:
                self._error = event.error

    def finish(self) -> AccumulatedTurn:
        finish_reason = self._finish or (
            FinishReason.TOOL_CALLS if self._calls else FinishReason.STOP
        )
        calls: list[ParsedCall] = []
        for index in sorted(self._calls):
            buffer = self._calls[index]
            raw = "".join(buffer.fragments)
            arguments, parse_error = _parse_arguments(raw)
            if not buffer.ended:
                parse_error = "truncated tool arguments"
            calls.append(
                ParsedCall(
                    call_id=buffer.call_id or ids.new_call_id(),
                    name=buffer.name,
                    raw_arguments=raw,
                    arguments=arguments,
                    parse_error=parse_error,
                )
            )
        return AccumulatedTurn(
            text=self.text,
            reasoning=self.reasoning,
            calls=tuple(calls),
            finish_reason=finish_reason,
            usage=self._usage,
            error=self._error,
        )


def _parse_arguments(raw: str) -> tuple[Mapping[str, object], str | None]:
    if not raw.strip():
        return {}, "empty arguments"
    try:
        decoded = json.loads(raw)
    except json.JSONDecodeError as exc:
        return {}, f"invalid json: {exc.msg}"
    if not isinstance(decoded, dict):
        return {}, "arguments must be a JSON object"
    return decoded, None


class TextToolParser:
    """Extracts exactly one fenced ``tool`` block from a text-mode reply (§A0.5).

    One call per turn: small models handle multi-call text protocols badly, and the loop's
    iteration budget absorbs the extra turn. Trailing prose is ignored.
    """

    def parse(self, text: str) -> ParsedCall | None:
        match = _TOOL_FENCE.search(text)
        if match is None:
            return None
        body = match.group("body").strip()
        arguments, parse_error = _parse_arguments(body)
        name = arguments.get("name")
        tool_name = name if isinstance(name, str) else ""
        raw_arguments = arguments.get("arguments")
        raw = json.dumps(raw_arguments, ensure_ascii=False) if raw_arguments is not None else "{}"
        call_arguments: Mapping[str, object] = (
            raw_arguments if isinstance(raw_arguments, Mapping) else {}
        )
        if not tool_name:
            parse_error = "text tool block is missing a name"
        return ParsedCall(
            call_id=ids.new_call_id(),
            name=tool_name,
            raw_arguments=raw,
            arguments=call_arguments,
            parse_error=parse_error,
        )

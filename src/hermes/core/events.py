"""The event model: one envelope, one frozen payload per event type.

Design note (AGENTS.md Rule 2, PLAN.md §3): the reference project emits ``{"type": str, "data":
dict[str, Any]}``. That makes an event log unvalidatable and a consumer unable to be exhaustive.
Here the payload is a frozen dataclass whose class is registered against a closed `EventType` enum,
and the envelope carries only routing and ordering.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, fields
from datetime import datetime
from enum import StrEnum
from typing import ClassVar, cast

from hermes.core import ids
from hermes.core.result import Err, Ok, Result
from hermes.core.text import one_line

# --------------------------------------------------------------------------------------------------
# Enums shared with the LLM layer
# --------------------------------------------------------------------------------------------------


class FinishReason(StrEnum):
    """Why a provider stopped. Defined in `core` so `llm/` can import it without a cycle."""

    STOP = "stop"
    LENGTH = "length"
    TOOL_CALLS = "tool_calls"
    CONTENT_FILTER = "content_filter"
    ERROR = "error"


class EventType(StrEnum):
    SESSION_STARTED = "session.started"
    SESSION_RESUMED = "session.resumed"
    SESSION_ENDED = "session.ended"
    TURN_STARTED = "turn.started"
    TURN_FINISHED = "turn.finished"
    REASONING_DELTA = "model.reasoning_delta"
    TEXT_DELTA = "model.text_delta"
    TEXT_COMPLETED = "model.text_completed"
    TOOL_CALL_READY = "model.tool_call_ready"
    TOOL_STARTED = "tool.started"
    TOOL_PROGRESS = "tool.progress"
    TOOL_RESULT = "tool.result"
    TOOL_FAILED = "tool.failed"
    TOOL_DENIED = "tool.denied"
    USAGE = "budget.usage"
    CONTEXT_COMPACTED = "context.compacted"
    CONTEXT_OVERFLOW = "context.overflow"
    APPROVAL_REQUESTED = "control.approval_requested"
    INTERRUPTED = "control.interrupted"
    ERROR = "error"


# --------------------------------------------------------------------------------------------------
# Payload base and helpers
# --------------------------------------------------------------------------------------------------


def _jsonify(value: object) -> object:
    match value:
        case None | bool() | int() | float() | str():
            return value
        case StrEnum():
            return str(value)
        case datetime():
            return value.isoformat()
        case Mapping():
            return {str(k): _jsonify(v) for k, v in value.items()}
        case tuple() | list():
            return [_jsonify(item) for item in value]
        case _:
            return str(value)


def _coerce(value: object, annotation: object) -> object:
    """Turn JSON lists back into tuples for fields annotated as tuples."""
    origin = getattr(annotation, "__origin__", None)
    if origin is tuple and isinstance(value, list):
        return tuple(value)
    return value


@dataclass(frozen=True, slots=True)
class EventPayload:
    """Base for every payload. Subclasses declare ``type: ClassVar[EventType]``."""

    type: ClassVar[EventType]

    def to_dict(self) -> dict[str, object]:
        return {f.name: _jsonify(getattr(self, f.name)) for f in fields(self)}

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> EventPayload:
        from typing import get_type_hints  # local: avoids import cost on the hot path

        hints = get_type_hints(cls)
        kwargs: dict[str, object] = {}
        for f in fields(cls):
            if f.name in data:
                kwargs[f.name] = _coerce(data[f.name], hints.get(f.name))
        return cls(**kwargs)


def _as_mapping(value: object) -> Mapping[str, object]:
    return cast("Mapping[str, object]", value) if isinstance(value, Mapping) else {}


# --------------------------------------------------------------------------------------------------
# Payloads
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SessionStarted(EventPayload):
    model: str
    surface: str
    cwd: str
    config_hash: str
    type: ClassVar[EventType] = EventType.SESSION_STARTED

    @classmethod
    def create(
        cls, *, model: str, surface: str, cwd: str, config_hash: str
    ) -> SessionStarted:
        return cls(model=model, surface=surface, cwd=cwd, config_hash=config_hash)


@dataclass(frozen=True, slots=True)
class SessionResumed(EventPayload):
    messages: int
    last_seq: int
    compressed_from: str | None = None
    type: ClassVar[EventType] = EventType.SESSION_RESUMED


@dataclass(frozen=True, slots=True)
class SessionEnded(EventPayload):
    reason: str
    iterations: int
    duration_ms: int
    total_tokens: int
    type: ClassVar[EventType] = EventType.SESSION_ENDED


@dataclass(frozen=True, slots=True)
class TurnStarted(EventPayload):
    iteration: int
    message_count: int
    tool_count: int
    prompt_tokens_estimate: int
    type: ClassVar[EventType] = EventType.TURN_STARTED

    @classmethod
    def create(
        cls, *, iteration: int, message_count: int, tool_count: int, prompt_tokens_estimate: int
    ) -> TurnStarted:
        return cls(
            iteration=iteration,
            message_count=message_count,
            tool_count=tool_count,
            prompt_tokens_estimate=prompt_tokens_estimate,
        )


@dataclass(frozen=True, slots=True)
class TurnFinished(EventPayload):
    finish_reason: FinishReason
    output_tokens: int
    type: ClassVar[EventType] = EventType.TURN_FINISHED


@dataclass(frozen=True, slots=True)
class ReasoningDelta(EventPayload):
    text: str
    index: int
    type: ClassVar[EventType] = EventType.REASONING_DELTA


@dataclass(frozen=True, slots=True)
class TextDelta(EventPayload):
    text: str
    index: int
    type: ClassVar[EventType] = EventType.TEXT_DELTA

    @classmethod
    def create(cls, *, text: str, index: int) -> TextDelta:
        return cls(text=text, index=index)


@dataclass(frozen=True, slots=True)
class TextCompleted(EventPayload):
    text: str
    type: ClassVar[EventType] = EventType.TEXT_COMPLETED


@dataclass(frozen=True, slots=True)
class ToolCallReady(EventPayload):
    call_id: str
    name: str
    arguments: Mapping[str, object]
    raw_arguments: str
    parse_error: str | None
    type: ClassVar[EventType] = EventType.TOOL_CALL_READY

    @classmethod
    def create(
        cls, *, call_id: str, name: str, raw_arguments: str, parse_error: str | None = None,
        arguments: Mapping[str, object] | None = None,
    ) -> ToolCallReady:
        return cls(
            call_id=call_id,
            name=name,
            arguments=dict(arguments or {}),
            raw_arguments=raw_arguments,
            parse_error=parse_error,
        )


@dataclass(frozen=True, slots=True)
class ToolStarted(EventPayload):
    call_id: str
    name: str
    arguments_preview: str
    type: ClassVar[EventType] = EventType.TOOL_STARTED

    @classmethod
    def create(cls, *, call_id: str, name: str, arguments_preview: str) -> ToolStarted:
        return cls(call_id=call_id, name=name, arguments_preview=one_line(arguments_preview))


@dataclass(frozen=True, slots=True)
class ToolProgress(EventPayload):
    call_id: str
    message: str
    fraction: float | None = None
    type: ClassVar[EventType] = EventType.TOOL_PROGRESS


@dataclass(frozen=True, slots=True)
class ToolResult(EventPayload):
    call_id: str
    name: str
    ok: bool
    content: str
    truncated: bool
    duration_ms: int
    artifacts: tuple[str, ...] = ()
    type: ClassVar[EventType] = EventType.TOOL_RESULT


@dataclass(frozen=True, slots=True)
class ToolFailed(EventPayload):
    call_id: str
    name: str
    error_code: str
    message: str
    retryable: bool
    type: ClassVar[EventType] = EventType.TOOL_FAILED


@dataclass(frozen=True, slots=True)
class ToolDenied(EventPayload):
    call_id: str
    name: str
    reason: str
    type: ClassVar[EventType] = EventType.TOOL_DENIED


@dataclass(frozen=True, slots=True)
class Usage(EventPayload):
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    cost_usd: float | None
    source: str
    type: ClassVar[EventType] = EventType.USAGE


@dataclass(frozen=True, slots=True)
class ContextCompacted(EventPayload):
    strategy: str
    messages_before: int
    messages_after: int
    tokens_before: int
    tokens_after: int
    child_session_id: str
    type: ClassVar[EventType] = EventType.CONTEXT_COMPACTED


@dataclass(frozen=True, slots=True)
class ContextOverflow(EventPayload):
    budget_tokens: int
    requested_tokens: int
    action: str
    type: ClassVar[EventType] = EventType.CONTEXT_OVERFLOW


@dataclass(frozen=True, slots=True)
class ApprovalRequested(EventPayload):
    call_id: str
    name: str
    reason: str
    preview: str
    options: tuple[str, ...]
    timeout_s: float | None = None
    type: ClassVar[EventType] = EventType.APPROVAL_REQUESTED


@dataclass(frozen=True, slots=True)
class Interrupted(EventPayload):
    by: str
    phase: str
    type: ClassVar[EventType] = EventType.INTERRUPTED


@dataclass(frozen=True, slots=True)
class Error(EventPayload):
    code: str
    message: str
    retryable: bool
    detail: str | None = None
    type: ClassVar[EventType] = EventType.ERROR


PAYLOADS: dict[EventType, type[EventPayload]] = {
    EventType.SESSION_STARTED: SessionStarted,
    EventType.SESSION_RESUMED: SessionResumed,
    EventType.SESSION_ENDED: SessionEnded,
    EventType.TURN_STARTED: TurnStarted,
    EventType.TURN_FINISHED: TurnFinished,
    EventType.REASONING_DELTA: ReasoningDelta,
    EventType.TEXT_DELTA: TextDelta,
    EventType.TEXT_COMPLETED: TextCompleted,
    EventType.TOOL_CALL_READY: ToolCallReady,
    EventType.TOOL_STARTED: ToolStarted,
    EventType.TOOL_PROGRESS: ToolProgress,
    EventType.TOOL_RESULT: ToolResult,
    EventType.TOOL_FAILED: ToolFailed,
    EventType.TOOL_DENIED: ToolDenied,
    EventType.USAGE: Usage,
    EventType.CONTEXT_COMPACTED: ContextCompacted,
    EventType.CONTEXT_OVERFLOW: ContextOverflow,
    EventType.APPROVAL_REQUESTED: ApprovalRequested,
    EventType.INTERRUPTED: Interrupted,
    EventType.ERROR: Error,
}


def validate_payload_registry() -> None:
    """Import-time check: a missing or mismatched entry fails at import, not at runtime."""
    if set(PAYLOADS) != set(EventType):
        missing = sorted(t.value for t in set(EventType) - set(PAYLOADS))
        extra = sorted(t.value for t in set(PAYLOADS) - set(EventType))
        raise RuntimeError(f"payload registry mismatch: missing={missing} extra={extra}")
    for event_type, payload_cls in PAYLOADS.items():
        if payload_cls.type is not event_type:
            raise RuntimeError(f"{payload_cls.__name__}.type is not {event_type.value}")


validate_payload_registry()


# --------------------------------------------------------------------------------------------------
# Envelope
# --------------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class EventDecodeError:
    code: str
    message: str


@dataclass(frozen=True, slots=True)
class AgentEvent:
    event_id: str
    session_id: str
    turn_id: str | None
    seq: int
    ts: datetime
    type: EventType
    payload: EventPayload

    @classmethod
    def create(
        cls, *, session_id: str, turn_id: str | None, seq: int, ts: datetime,
        payload: EventPayload, event_id: str | None = None,
    ) -> AgentEvent:
        if seq < 1:
            raise ValueError("seq is 1-based")
        return cls(
            event_id=event_id or ids.new_event_id(),
            session_id=session_id,
            turn_id=turn_id,
            seq=seq,
            ts=ts,
            type=payload.type,
            payload=payload,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "event_id": self.event_id,
            "session_id": self.session_id,
            "turn_id": self.turn_id,
            "seq": self.seq,
            "ts": self.ts.isoformat(),
            "type": self.type.value,
            "payload": self.payload.to_dict(),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, separators=(",", ":"))

    @classmethod
    def from_json(cls, raw: str) -> Result[AgentEvent, EventDecodeError]:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            return Err(EventDecodeError("invalid_json", str(exc)))
        if not isinstance(data, dict):
            return Err(EventDecodeError("invalid_envelope", "event must be a JSON object"))
        try:
            event_type = EventType(data["type"])
        except (KeyError, ValueError) as exc:
            return Err(EventDecodeError("unknown_type", str(exc)))
        payload_cls = PAYLOADS[event_type]
        try:
            payload = payload_cls.from_dict(_as_mapping(data.get("payload", {})))
            event = cls(
                event_id=str(data["event_id"]),
                session_id=str(data["session_id"]),
                turn_id=str(data["turn_id"]) if data.get("turn_id") else None,
                seq=int(data["seq"]),
                ts=datetime.fromisoformat(str(data["ts"])),
                type=event_type,
                payload=payload,
            )
        except (KeyError, TypeError, ValueError) as exc:
            return Err(EventDecodeError("invalid_payload", str(exc)))
        return Ok(event)

    def describe(self) -> str:
        p = self.payload
        match p:
            case SessionStarted():
                return f"session {self.session_id} started on {p.model} ({p.surface})"
            case SessionResumed():
                return f"resumed with {p.messages} messages"
            case SessionEnded():
                return f"session ended: {p.reason} after {p.iterations} turn(s)"
            case TurnStarted():
                return f"turn {p.iteration} ({p.message_count} msgs, {p.tool_count} tools)"
            case TurnFinished():
                return f"turn finished: {p.finish_reason}, {p.output_tokens} tokens"
            case ReasoningDelta():
                return f"reasoning +{len(p.text)} chars"
            case TextDelta():
                return f"text +{len(p.text)} chars"
            case TextCompleted():
                return f"text complete ({len(p.text)} chars)"
            case ToolCallReady():
                bad = f" (unparsable: {p.parse_error})" if p.parse_error else ""
                return f"call {p.name}{bad}"
            case ToolStarted():
                return f"\u2192 {p.name}({p.arguments_preview})"
            case ToolProgress():
                return f"tool progress: {p.message}"
            case ToolResult():
                mark = "ok" if p.ok else "failed"
                return f"\u2713 {p.name} {mark} in {p.duration_ms} ms"
            case ToolFailed():
                return f"\u2717 {p.name}: {p.error_code}: {p.message}"
            case ToolDenied():
                return f"\u2298 {p.name} denied: {p.reason}"
            case Usage():
                return f"usage: {p.prompt_tokens}+{p.completion_tokens} tokens ({p.source})"
            case ContextCompacted():
                return f"compacted {p.messages_before}\u2192{p.messages_after} messages"
            case ContextOverflow():
                return f"context overflow: {p.requested_tokens}/{p.budget_tokens} ({p.action})"
            case ApprovalRequested():
                return f"approval needed for {p.name}: {p.reason}"
            case Interrupted():
                return f"interrupted by {p.by} during {p.phase}"
            case Error():
                return f"error {p.code}: {p.message}"
        return self.type.value

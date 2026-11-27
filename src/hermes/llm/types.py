"""Request and stream types for the transport boundary.

The conversation vocabulary (`Role`, `Message`, `ContentBlock`, `ToolSchema`) lives in
`core/messages.py`; this module holds only what a transport consumes and produces. It imports from
`core/` and does not re-export, so `context/`, `session/` and `tools/` never need to import `llm/`
(PLAN.md §1.1, §4.1). Nothing provider-specific may appear here either: the agent builds a
`ChatRequest`, a transport turns it into bytes, and `StreamEvent` comes back.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal

from hermes.core.events import FinishReason
from hermes.core.messages import Message, ToolSchema
from hermes.llm.errors import TransportError

__all__ = [
    "ChatRequest",
    "StreamEvent",
    "StreamKind",
    "ToolChoice",
    "UsageStats",
]

ToolChoice = Literal["auto", "none", "required"]
ResponseFormat = Literal["text", "json_object"]


@dataclass(frozen=True, slots=True)
class ChatRequest:
    model: str
    messages: tuple[Message, ...]
    tools: tuple[ToolSchema, ...] = ()
    tool_choice: ToolChoice = "auto"
    temperature: float = 0.2
    top_p: float | None = None
    max_output_tokens: int = 4096
    seed: int | None = None
    stop: tuple[str, ...] = ()
    response_format: ResponseFormat = "text"
    stream: bool = True
    metadata: Mapping[str, str] = field(default_factory=dict)

    def signature(self) -> str:
        """Stable digest of the parts that define agent behaviour, for logs and test assertions."""
        payload = {
            "model": self.model,
            "tools": [schema.name for schema in self.tools],
            "messages": [m.to_dict() for m in self.messages],
            "tool_choice": self.tool_choice,
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":"))


class StreamKind(StrEnum):
    TEXT = "text"
    REASONING = "reasoning"
    TOOL_CALL_START = "tool_call_start"
    TOOL_CALL_ARGS = "tool_call_args"
    TOOL_CALL_END = "tool_call_end"
    USAGE = "usage"
    FINISH = "finish"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class UsageStats:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    cost_usd: float | None = None
    source: str = "provider"


@dataclass(frozen=True, slots=True)
class StreamEvent:
    kind: StreamKind
    index: int = 0
    text: str = ""
    call_id: str | None = None
    name: str | None = None
    args_fragment: str = ""
    usage: UsageStats | None = None
    finish_reason: FinishReason | None = None
    error: TransportError | None = None

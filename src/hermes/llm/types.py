"""Provider-neutral request/response types.

Nothing provider-specific may appear above `llm/`: the agent builds a `ChatRequest`, a transport
turns it into bytes, and `StreamEvent` comes back. Messages are lists of blocks rather than
``content: str | None`` plus ``tool_calls``, which is what makes tool-call pairing survive
compaction and replay (PLAN.md §4.1, §10).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import ClassVar, Literal

from hermes.core.events import FinishReason
from hermes.llm.errors import TransportError

__all__ = [
    "BlockKind",
    "ChatRequest",
    "ContentBlock",
    "FinishReason",
    "Message",
    "Role",
    "StreamEvent",
    "StreamKind",
    "TextBlock",
    "ToolCallBlock",
    "ToolChoice",
    "ToolResultBlock",
    "ToolSchema",
    "UsageStats",
]

ToolChoice = Literal["auto", "none", "required"]
ResponseFormat = Literal["text", "json_object"]


class Role(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class BlockKind(StrEnum):
    TEXT = "text"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    IMAGE = "image"


@dataclass(frozen=True, slots=True)
class TextBlock:
    text: str
    kind: ClassVar[BlockKind] = BlockKind.TEXT


@dataclass(frozen=True, slots=True)
class ToolCallBlock:
    call_id: str
    name: str
    arguments: Mapping[str, object]
    raw_arguments: str
    kind: ClassVar[BlockKind] = BlockKind.TOOL_CALL


@dataclass(frozen=True, slots=True)
class ToolResultBlock:
    call_id: str
    name: str
    content: str
    ok: bool
    kind: ClassVar[BlockKind] = BlockKind.TOOL_RESULT


ContentBlock = TextBlock | ToolCallBlock | ToolResultBlock


@dataclass(frozen=True, slots=True)
class Message:
    role: Role
    blocks: tuple[ContentBlock, ...] = ()
    name: str | None = None

    @classmethod
    def user(cls, text: str) -> Message:
        return cls(role=Role.USER, blocks=(TextBlock(text=text),))

    @classmethod
    def system(cls, text: str) -> Message:
        return cls(role=Role.SYSTEM, blocks=(TextBlock(text=text),))

    @classmethod
    def assistant(cls, blocks: Sequence[ContentBlock]) -> Message:
        return cls(role=Role.ASSISTANT, blocks=tuple(blocks))

    @classmethod
    def tool_result(cls, block: ToolResultBlock) -> Message:
        return cls(role=Role.TOOL, blocks=(block,), name=block.name)

    def text(self) -> str:
        """Concatenated user-visible text: text blocks and tool-result content."""
        parts: list[str] = []
        for block in self.blocks:
            if isinstance(block, TextBlock):
                parts.append(block.text)
            elif isinstance(block, ToolResultBlock):
                parts.append(block.content)
        return "".join(parts)

    def tool_calls(self) -> tuple[ToolCallBlock, ...]:
        return tuple(block for block in self.blocks if isinstance(block, ToolCallBlock))

    def to_dict(self) -> dict[str, object]:
        blocks: list[dict[str, object]] = []
        for block in self.blocks:
            match block:
                case TextBlock():
                    blocks.append({"kind": block.kind.value, "text": block.text})
                case ToolCallBlock():
                    blocks.append(
                        {
                            "kind": block.kind.value,
                            "call_id": block.call_id,
                            "name": block.name,
                            "arguments": dict(block.arguments),
                            "raw_arguments": block.raw_arguments,
                        }
                    )
                case ToolResultBlock():
                    blocks.append(
                        {
                            "kind": block.kind.value,
                            "call_id": block.call_id,
                            "name": block.name,
                            "content": block.content,
                            "ok": block.ok,
                        }
                    )
        return {"role": self.role.value, "name": self.name, "blocks": blocks}


@dataclass(frozen=True, slots=True)
class ToolSchema:
    name: str
    description: str
    parameters: Mapping[str, object]
    strict: bool = True

    def to_dict(self) -> dict[str, object]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": dict(self.parameters),
                "strict": self.strict,
            },
        }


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

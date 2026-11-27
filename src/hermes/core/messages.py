"""Conversation vocabulary shared by every layer.

`Message`, `ContentBlock` and `ToolSchema` are what `context/` assembles, what `session/` persists,
and what `llm/` converts into provider bytes. They live in `core/` because the layer map forbids
`context/`, `session/` and `tools/` from importing `llm/` (PLAN.md §1.1, §4.1).

Messages are lists of blocks rather than ``content: str | None`` plus ``tool_calls``, which is what
makes tool-call pairing survive compaction and replay (PLAN.md §4.1, §10).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import ClassVar

__all__ = [
    "BlockKind",
    "ContentBlock",
    "Message",
    "Role",
    "TextBlock",
    "ToolCallBlock",
    "ToolResultBlock",
    "ToolSchema",
]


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

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> Message:
        """Inverse of `to_dict`; a corrupt row raises `ValueError`, never a silent empty message."""
        raw_blocks = data.get("blocks", ())
        if not isinstance(raw_blocks, (list, tuple)):
            raise ValueError("message blocks must be a list")
        name = data.get("name")
        return cls(
            role=Role(str(data["role"])),
            blocks=tuple(_block_from_dict(item) for item in raw_blocks),
            name=str(name) if name is not None else None,
        )


def _block_from_dict(item: object) -> ContentBlock:
    if not isinstance(item, Mapping):
        raise ValueError("content block must be a mapping")
    kind = BlockKind(str(item["kind"]))
    if kind is BlockKind.TEXT:
        return TextBlock(text=str(item["text"]))
    if kind is BlockKind.TOOL_CALL:
        arguments = item.get("arguments", {})
        if not isinstance(arguments, Mapping):
            raise ValueError("tool-call arguments must be a mapping")
        return ToolCallBlock(
            call_id=str(item["call_id"]),
            name=str(item["name"]),
            arguments=dict(arguments),
            raw_arguments=str(item.get("raw_arguments", "")),
        )
    if kind is BlockKind.TOOL_RESULT:
        return ToolResultBlock(
            call_id=str(item["call_id"]),
            name=str(item["name"]),
            content=str(item["content"]),
            ok=bool(item["ok"]),
        )
    raise ValueError(f"unsupported content block: {kind.value}")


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

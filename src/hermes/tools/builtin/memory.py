"""`memory`: durable notes that outlive the session that wrote them.

The database is the store; `MEMORY.md` / `USER.md` / `SOUL.md` are re-rendered after every
successful write, so the projection is never the thing a writer edits (PLAN.md §0.5).
`ToolContext.memory_dir` is `None` when `memory.project` is off, which is how the tool learns not to
touch the filesystem.

Write is approval-gated at the tool level (`ApprovalKind.DESTRUCTIVE`), per PLAN.md §6.1 row 10: a
read-only profile is an approval policy, not a second tool.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from hermes.memory.render import write_projections
from hermes.memory.store import MemoryDoc, MemoryStore
from hermes.tools.base import Tool, ToolContext
from hermes.tools.registry import register
from hermes.tools.spec import ApprovalKind, ToolErrorCode, ToolFailure, ToolOutput, ToolSpec

KEY_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
MAX_VALUE_BYTES = 8 * 1024
PREVIEW_CHARS = 80


class MemoryArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["read", "write", "list"] = Field(
        description="'read' one key, 'write' one key, or 'list' the document's keys."
    )
    doc: Literal["memory", "user", "soul"] = Field(
        default="memory",
        description="Which document: 'memory' for facts, 'user' for preferences, 'soul' for style.",
    )
    key: str | None = Field(
        default=None,
        description="Stable slug such as 'build-command'. Required for 'read' and 'write'.",
    )
    value: str | None = Field(
        default=None,
        description="Text to store, replacing any previous value. Required for 'write'.",
    )


@register
class Memory(Tool):
    spec = ToolSpec(
        name="memory",
        summary="Read, write, or list durable notes that survive across sessions.",
        description=(
            "Long-term memory. Use it for facts worth keeping after this session ends: how to "
            "build the project, a decision and its reason, a user preference. Read before "
            "assuming; write a short value under a stable key so a later session can find it."
        ),
        parameters=MemoryArgs,
        approval=ApprovalKind.DESTRUCTIVE,
        timeout_s=15.0,
        max_output_bytes=16 * 1024,
        idempotent=False,
        tags=frozenset({"memory"}),
    )

    async def run(self, ctx: ToolContext, args: BaseModel) -> ToolOutput:
        if not isinstance(args, MemoryArgs):
            return _invalid("expected MemoryArgs")
        store = ctx.memory
        if store is None:
            return ToolOutput.failed(
                ToolFailure(
                    ToolErrorCode.UNAVAILABLE,
                    "durable memory is not configured for this run",
                    hint="the session store must be open; run `hermes doctor`",
                )
            )

        doc = MemoryDoc(args.doc)
        match args.action:
            case "list":
                return ToolOutput.success(await _list(store, doc))
            case "read":
                return await _read(store, doc, args.key)
            case "write":
                return await _write(store, ctx.memory_dir, doc, args.key, args.value)


async def _list(store: MemoryStore, doc: MemoryDoc) -> str:
    entries = await store.entries(doc)
    if not entries:
        return f"{doc.value}: no entries yet. Use action='write' with a key and value."
    plural = "entry" if len(entries) == 1 else "entries"
    lines = [f"{doc.value}: {len(entries)} {plural}"]
    for entry in entries:
        first_line = entry.value.strip().splitlines()[0] if entry.value.strip() else ""
        lines.append(f"- {entry.key}: {first_line[:PREVIEW_CHARS]}")
    return "\n".join(lines)


async def _read(store: MemoryStore, doc: MemoryDoc, key: str | None) -> ToolOutput:
    if key is None:
        return _invalid("action 'read' requires key")
    if not KEY_RE.match(key):
        return _invalid(f"invalid key {key!r}: use lowercase letters, digits, '.', '_' or '-'")
    entry = await store.get(doc, key)
    if entry is None:
        return ToolOutput.failed(
            ToolFailure(
                ToolErrorCode.NOT_FOUND,
                f"{doc.value}/{key} is not stored",
                hint="use action='list' to see the keys that exist",
            )
        )
    return ToolOutput.success(entry.value)


async def _write(
    store: MemoryStore,
    memory_dir: Path | None,
    doc: MemoryDoc,
    key: str | None,
    value: str | None,
) -> ToolOutput:
    if key is None:
        return _invalid("action 'write' requires key")
    if value is None:
        return _invalid("action 'write' requires value")
    if not KEY_RE.match(key):
        return _invalid(f"invalid key {key!r}: use lowercase letters, digits, '.', '_' or '-'")
    size = len(value.encode("utf-8"))
    if size > MAX_VALUE_BYTES:
        return _invalid(f"value is {size} bytes; the limit is {MAX_VALUE_BYTES}")

    entry = await store.put(doc, key, value)
    lines = [f"stored {doc.value}/{entry.key} ({size} bytes)"]
    if memory_dir is not None:
        written = await write_projections(store, memory_dir)
        lines.append("projected: " + ", ".join(path.name for path in written))
    return ToolOutput.success("\n".join(lines))


def _invalid(message: str) -> ToolOutput:
    return ToolOutput.failed(ToolFailure(ToolErrorCode.INVALID_ARGUMENTS, message))

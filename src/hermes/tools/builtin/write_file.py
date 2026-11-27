"""`write_file`: create a file, or replace one when the caller says so.

Creating is the common case and the safe one: an existing path is refused unless `overwrite=true`,
because silently clobbering a file is the destructive action this tool's approval exists to expose.
Edits to an existing file belong in `apply_patch`, which produces a minimal diff.

Content is written with `newline=""`: Python must not translate `\\n` to `\\r\\n` on Windows, or a
model that writes LF would silently change every line of the file.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from hermes.core.result import Err
from hermes.tools.base import Tool, ToolContext
from hermes.tools.registry import register
from hermes.tools.spec import (
    ApprovalKind,
    ToolErrorCode,
    ToolFailure,
    ToolOutput,
    ToolSpec,
)


class WriteFileArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(description="Path to write, relative to the project root.")
    content: str = Field(description="Full file contents.")
    overwrite: bool = Field(
        default=False,
        description="Replace the file if it already exists. Refused otherwise.",
    )


@register
class WriteFile(Tool):
    spec = ToolSpec(
        name="write_file",
        summary="Create a file; replace it only with overwrite=true.",
        description=(
            "Writes UTF-8 text to a path inside the project root, creating parent directories. "
            "An existing file is refused unless overwrite is true; prefer apply_patch for edits so "
            "the diff stays minimal. Line endings in content are preserved exactly."
        ),
        parameters=WriteFileArgs,
        approval=ApprovalKind.DESTRUCTIVE,
        subject="path",
        timeout_s=30.0,
        max_output_bytes=8 * 1024,
        idempotent=False,
        concurrency_safe=False,
        tags=frozenset({"fs", "write"}),
    )

    async def run(self, ctx: ToolContext, args: BaseModel) -> ToolOutput:
        if not isinstance(args, WriteFileArgs):
            return ToolOutput.failed(
                ToolFailure(ToolErrorCode.INVALID_ARGUMENTS, "expected WriteFileArgs")
            )

        resolved = ctx.resolve_path(args.path, mode="write")
        if isinstance(resolved, Err):
            return ToolOutput.failed(resolved.error)
        target = resolved.value

        if target.exists() and not args.overwrite:
            return ToolOutput.failed(
                ToolFailure(
                    ToolErrorCode.INVALID_ARGUMENTS,
                    f"file already exists: {args.path}",
                    hint="use apply_patch for an edit, or pass overwrite=true",
                )
            )
        if target.exists() and target.is_dir():
            return ToolOutput.failed(
                ToolFailure(
                    ToolErrorCode.INVALID_ARGUMENTS,
                    f"path is a directory: {args.path}",
                )
            )

        existed = target.exists()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(args.content, encoding="utf-8", newline="")

        size = len(args.content.encode("utf-8"))
        ends_with_newline = args.content.endswith("\n")
        lines = args.content.count("\n") + (0 if ends_with_newline or not args.content else 1)
        verb = "overwrote" if existed else "wrote"
        return ToolOutput.success(
            f"{verb} {args.path} ({size} bytes, {lines} lines)",
            metadata={"path": args.path, "bytes": str(size), "lines": str(lines)},
        )

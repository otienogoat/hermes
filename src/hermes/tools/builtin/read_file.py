"""`read_file`: the baseline reader.

Mistake 5 and the truncation half of Mistake 6: the reference version returns the whole file and
joins user input onto a root. Here the path travels through `ctx.resolve_path` and the output is
capped by the spec.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from hermes.core.result import Err
from hermes.core.text import truncate_bytes
from hermes.tools.base import Tool, ToolContext
from hermes.tools.registry import register
from hermes.tools.spec import ToolErrorCode, ToolFailure, ToolOutput, ToolSpec

MAX_LINES = 4000


class ReadFileArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(description="Path to the file, relative to the project root.")
    start_line: int | None = Field(
        default=None, ge=1, description="First line to return (1-based)."
    )
    end_line: int | None = Field(
        default=None, ge=1, description="Last line to return (inclusive)."
    )


@register
class ReadFile(Tool):
    spec = ToolSpec(
        name="read_file",
        summary="Read a text file with line numbers.",
        description=(
            "Reads a UTF-8 text file from inside the project root and returns it with 1-based line "
            "numbers, so later edits can cite exact lines. Use start_line/end_line for large files."
        ),
        parameters=ReadFileArgs,
        timeout_s=10.0,
        max_output_bytes=64 * 1024,
        idempotent=True,
        tags=frozenset({"fs", "read"}),
    )

    async def run(self, ctx: ToolContext, args: BaseModel) -> ToolOutput:
        if not isinstance(args, ReadFileArgs):
            return ToolOutput.failed(
                ToolFailure(ToolErrorCode.INVALID_ARGUMENTS, "expected ReadFileArgs")
            )
        resolved = ctx.resolve_path(args.path, mode="read")
        if isinstance(resolved, Err):
            return ToolOutput.failed(resolved.error)
        path = resolved.value

        if not path.exists():
            return ToolOutput.failed(
                ToolFailure(ToolErrorCode.NOT_FOUND, f"file not found: {args.path}")
            )
        if path.is_dir():
            return ToolOutput.failed(
                ToolFailure(
                    ToolErrorCode.INVALID_ARGUMENTS,
                    f"{args.path} is a directory",
                    hint="use list_dir",
                )
            )
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            return ToolOutput.failed(
                ToolFailure(ToolErrorCode.TOOL_CRASHED, f"cannot read {args.path}: {exc}")
            )

        lines = text.splitlines()
        if not lines:
            return ToolOutput.success(f"{args.path}: (empty file)")

        start = max(1, args.start_line or 1)
        end = min(len(lines), args.end_line or len(lines))
        if start > end:
            return ToolOutput.failed(
                ToolFailure(
                    ToolErrorCode.INVALID_ARGUMENTS,
                    f"start_line {start} is after end_line {end}",
                )
            )
        end = min(end, start + MAX_LINES - 1)
        body = "\n".join(
            f"{number:>6}\t{lines[number - 1]}" for number in range(start, end + 1)
        )
        content, truncated = truncate_bytes(body, self.spec.max_output_bytes)
        header = f"{args.path} (lines {start}-{end} of {len(lines)})"
        return ToolOutput.success(f"{header}\n{content}", truncated=truncated)

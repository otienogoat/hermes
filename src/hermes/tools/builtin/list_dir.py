"""`list_dir`: shallow, bounded directory listing.

Discovery is cheaper than `search_files` when the agent does not yet know a filename. Two bounds
keep it from becoming a context bomb: `depth` (default 1, max 3) and `limit` entries, with an
explicit "more" marker so the model knows the listing was cut rather than complete.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from hermes.core.result import Err
from hermes.core.text import truncate_bytes
from hermes.tools.base import Tool, ToolContext
from hermes.tools.registry import register
from hermes.tools.spec import ToolErrorCode, ToolFailure, ToolOutput, ToolSpec

MAX_DEPTH = 3


class ListDirArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(default=".", description="Directory to list, relative to the project root.")
    depth: int = Field(default=1, ge=1, le=MAX_DEPTH, description="How many levels to descend.")
    include_hidden: bool = Field(
        default=False, description="Include dotfiles and dot-directories."
    )
    limit: int = Field(
        default=200, ge=1, le=2000, description="Maximum entries to return."
    )


@register
class ListDir(Tool):
    spec = ToolSpec(
        name="list_dir",
        summary="List a directory, one level at a time.",
        description=(
            "Lists entries under a directory inside the project root. Directories end with `/`. "
            "Hidden entries are skipped unless include_hidden is true. Use depth to descend, and "
            "search_files when you already know what text you are looking for."
        ),
        parameters=ListDirArgs,
        timeout_s=10.0,
        max_output_bytes=32 * 1024,
        idempotent=True,
        concurrency_safe=True,
        tags=frozenset({"fs", "read"}),
    )

    async def run(self, ctx: ToolContext, args: BaseModel) -> ToolOutput:
        if not isinstance(args, ListDirArgs):
            return ToolOutput.failed(
                ToolFailure(ToolErrorCode.INVALID_ARGUMENTS, "expected ListDirArgs")
            )
        resolved = ctx.resolve_path(args.path, mode="read")
        if isinstance(resolved, Err):
            return ToolOutput.failed(resolved.error)
        root = resolved.value

        if not root.exists():
            return ToolOutput.failed(
                ToolFailure(ToolErrorCode.NOT_FOUND, f"directory not found: {args.path}")
            )
        if not root.is_dir():
            return ToolOutput.failed(
                ToolFailure(
                    ToolErrorCode.INVALID_ARGUMENTS,
                    f"{args.path} is a file",
                    hint="use read_file",
                )
            )

        entries, truncated = self._collect(root, args)
        if not entries:
            return ToolOutput.success(f"{args.path}: (empty directory)")

        body, cut = truncate_bytes("\n".join(entries), self.spec.max_output_bytes)
        header = f"{args.path} ({len(entries)} entries"
        header += ", truncated)" if truncated or cut else ")"
        return ToolOutput.success(
            f"{header}\n{body}",
            truncated=truncated or cut,
            metadata={"entries": str(len(entries))},
        )

    def _collect(self, root: Path, args: ListDirArgs) -> tuple[list[str], bool]:
        found: list[str] = []
        for relative, is_dir in self._walk(
            root, depth=args.depth, include_hidden=args.include_hidden
        ):
            if len(found) >= args.limit:
                return found, True
            found.append(relative + "/" if is_dir else relative)
        return found, False

    def _walk(
        self, root: Path, *, depth: int, include_hidden: bool
    ) -> Iterator[tuple[str, bool]]:
        """Breadth-first so a `limit` cut keeps the shallow entries, which are the useful ones.

        Directories are tracked as `(absolute, relative_prefix)` pairs, so no path is ever
        reconstructed from user input — the sandbox already approved `root`.
        """
        level: list[tuple[str, str]] = [(str(root), "")]
        for _ in range(depth):
            next_level: list[tuple[str, str]] = []
            for directory, prefix in level:
                try:
                    with os.scandir(directory) as scan:
                        children = sorted(scan, key=lambda item: item.name)
                except OSError:
                    continue
                for child in children:
                    if not include_hidden and child.name.startswith("."):
                        continue
                    relative = f"{prefix}{child.name}"
                    is_dir = child.is_dir()
                    yield relative, is_dir
                    if is_dir:
                        next_level.append((child.path, f"{relative}/"))
            level = next_level

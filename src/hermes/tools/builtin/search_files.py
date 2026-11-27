"""`search_files`: content search with the documented `path:line:text` hit shape.

The backend is a capability decision, not a tool decision: `rg` when present, the Python scan
otherwise (PLAN.md §11.5 case 12). The tool therefore declares no required binary — a missing `rg`
degrades speed, never availability.
"""

from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict, Field

from hermes.core.result import Err
from hermes.core.text import truncate_bytes
from hermes.tools.base import Tool, ToolContext
from hermes.tools.registry import register
from hermes.tools.search import SearchQuery, select_backend
from hermes.tools.spec import ToolErrorCode, ToolFailure, ToolOutput, ToolSpec


class SearchFilesArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pattern: str = Field(description="Regular expression (or literal text with fixed_strings).")
    path: str = Field(default=".", description="Directory to search, relative to the project root.")
    glob: str | None = Field(
        default=None, description="Only files matching this glob, e.g. '*.py'."
    )
    case_sensitive: bool = Field(default=False, description="Match case exactly.")
    fixed_strings: bool = Field(
        default=False, description="Treat pattern as literal text instead of a regex."
    )
    max_results: int = Field(
        default=100, ge=1, le=1000, description="Maximum hits before truncation."
    )


@register
class SearchFiles(Tool):
    spec = ToolSpec(
        name="search_files",
        summary="Search file contents and return path:line:text.",
        description=(
            "Searches text files inside the project root and returns one hit per line as "
            "path:line:text. Uses ripgrep when installed and an equivalent Python scan otherwise. "
            "Use glob to narrow by filename and fixed_strings for literal text."
        ),
        parameters=SearchFilesArgs,
        timeout_s=30.0,
        max_output_bytes=64 * 1024,
        idempotent=True,
        concurrency_safe=True,
        tags=frozenset({"fs", "read", "search"}),
    )

    async def run(self, ctx: ToolContext, args: BaseModel) -> ToolOutput:
        if not isinstance(args, SearchFilesArgs):
            return ToolOutput.failed(
                ToolFailure(ToolErrorCode.INVALID_ARGUMENTS, "expected SearchFilesArgs")
            )
        if not args.fixed_strings and not self._valid_regex(args.pattern):
            return ToolOutput.failed(
                ToolFailure(
                    ToolErrorCode.INVALID_ARGUMENTS,
                    f"invalid regular expression: {args.pattern}",
                    hint="escape the pattern or pass fixed_strings=true",
                )
            )

        resolved = ctx.resolve_path(args.path, mode="read")
        if isinstance(resolved, Err):
            return ToolOutput.failed(resolved.error)
        root = resolved.value
        if not root.is_dir():
            return ToolOutput.failed(
                ToolFailure(ToolErrorCode.NOT_FOUND, f"not a directory: {args.path}")
            )

        backend = select_backend(ctx.config.search_backend)
        result = await backend.search(
            SearchQuery(
                pattern=args.pattern,
                root=root,
                glob=args.glob,
                case_sensitive=args.case_sensitive,
                fixed_strings=args.fixed_strings,
                max_results=args.max_results,
            )
        )
        if not result.hits:
            return ToolOutput.success(
                f"no matches for {args.pattern!r} under {args.path}",
                metadata={"backend": backend.name},
            )

        body, cut = truncate_bytes(
            "\n".join(hit.render() for hit in result.hits), self.spec.max_output_bytes
        )
        header = f"{len(result.hits)} matches under {args.path} ({backend.name}"
        header += ", truncated)" if result.truncated or cut else ")"
        return ToolOutput.success(
            f"{header}\n{body}",
            truncated=result.truncated or cut,
            metadata={"backend": backend.name, "hits": str(len(result.hits))},
        )

    @staticmethod
    def _valid_regex(pattern: str) -> bool:
        try:
            re.compile(pattern)
        except re.error:
            return False
        return True

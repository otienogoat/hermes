"""`session_search`: the agent's recall over everything it has already said and done.

The index is written by `session/sqlite.py` as messages and events arrive, so a search is a query,
never a scan of the transcript. The tool talks to `SessionRecall` (`core/recall.py`) because
`tools/` may not import `session/`.

A miss is a successful call with zero hits, not a failure: "I have not discussed that" is an answer,
and a model that gets `not_found` tends to retry with the same query.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from hermes.tools.base import Tool, ToolContext
from hermes.tools.registry import register
from hermes.tools.spec import ApprovalKind, ToolErrorCode, ToolFailure, ToolOutput, ToolSpec

MAX_LIMIT = 20


class SessionSearchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        min_length=1,
        max_length=200,
        description="Words to look for. All words must appear; punctuation is ignored.",
    )
    limit: int = Field(
        default=5,
        ge=1,
        le=MAX_LIMIT,
        description=f"Maximum hits to return (1-{MAX_LIMIT}).",
    )


@register
class SessionSearch(Tool):
    spec = ToolSpec(
        name="session_search",
        summary="Search past sessions for something already said or done.",
        description=(
            "Full-text search over every recorded message and tool result, across all sessions. "
            "Use it when the user refers to earlier work ('the fix we made last week') or before "
            "asking a question that may already have an answer."
        ),
        parameters=SessionSearchArgs,
        approval=ApprovalKind.NEVER,
        timeout_s=10.0,
        max_output_bytes=16 * 1024,
        concurrency_safe=True,
        idempotent=True,
        tags=frozenset({"memory"}),
    )

    async def run(self, ctx: ToolContext, args: BaseModel) -> ToolOutput:
        if not isinstance(args, SessionSearchArgs):
            return ToolOutput.failed(
                ToolFailure(ToolErrorCode.INVALID_ARGUMENTS, "expected SessionSearchArgs")
            )
        recall = ctx.recall
        if recall is None:
            return ToolOutput.failed(
                ToolFailure(
                    ToolErrorCode.UNAVAILABLE,
                    "session history is not searchable in this run",
                    hint="the session store must be open; run `hermes doctor`",
                )
            )

        hits = await recall.search(args.query, limit=args.limit)
        if not hits:
            return ToolOutput.success(f"no matches for {args.query!r}")
        lines = [f"{len(hits)} match(es) for {args.query!r}"]
        lines.extend(hit.render() for hit in hits)
        return ToolOutput.success("\n".join(lines))

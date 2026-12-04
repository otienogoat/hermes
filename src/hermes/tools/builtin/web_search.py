"""`web_search`: find pages, then read them with `web_fetch`.

The provider is configuration (`tools.web.search_provider`), and the resolver removes this tool on
a `tier: local` profile (PLAN.md §6.1 row 13): a local model that cannot call a hosted provider
should not be handed a schema it can never use. When the provider is `none`, the call itself
returns `unavailable` with the config key that fixes it.
"""

from __future__ import annotations

import asyncio

from pydantic import BaseModel, ConfigDict, Field

from hermes.core.result import Err
from hermes.tools.base import Tool, ToolContext
from hermes.tools.registry import register
from hermes.tools.spec import ApprovalKind, ToolErrorCode, ToolFailure, ToolOutput, ToolSpec
from hermes.tools.web.search import search_web

MAX_LIMIT = 10


class WebSearchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        min_length=1,
        max_length=300,
        description="What to search for. Prefer a few precise words over a sentence.",
    )
    limit: int = Field(
        default=5,
        ge=1,
        le=MAX_LIMIT,
        description=f"Maximum results to return (1-{MAX_LIMIT}).",
    )


@register
class WebSearch(Tool):
    spec = ToolSpec(
        name="web_search",
        summary="Search the web and return titles, URLs, and snippets.",
        description=(
            "Searches the configured provider and returns up to `limit` results as title, URL, "
            "and snippet. Use web_fetch to read a result. A search with no hits is a successful "
            "empty result, not an error."
        ),
        parameters=WebSearchArgs,
        approval=ApprovalKind.NETWORK,
        subject="query",
        timeout_s=30.0,
        max_output_bytes=16 * 1024,
        concurrency_safe=True,
        idempotent=True,
        tags=frozenset({"web", "search", "network"}),
    )

    async def run(self, ctx: ToolContext, args: BaseModel) -> ToolOutput:
        if not isinstance(args, WebSearchArgs):
            return ToolOutput.failed(
                ToolFailure(ToolErrorCode.INVALID_ARGUMENTS, "expected WebSearchArgs")
            )

        config = ctx.config.web
        result = await asyncio.to_thread(
            search_web,
            args.query,
            provider=config.search_provider,
            endpoint=config.search_endpoint,
            limit=args.limit,
            timeout_s=min(config.fetch_timeout_s, self.spec.timeout_s),
            max_bytes=config.max_fetch_bytes,
            user_agent=config.user_agent,
        )
        if isinstance(result, Err):
            return ToolOutput.failed(result.error)

        hits = result.value
        if not hits:
            return ToolOutput.success(f"no results for {args.query!r}")
        lines = [f"{len(hits)} result(s) for {args.query!r}"]
        for index, hit in enumerate(hits, start=1):
            lines.append(f"{index}. {hit.render()}")
        return ToolOutput.success(
            "\n\n".join(lines),
            metadata={"results": str(len(hits)), "provider": config.search_provider},
        )

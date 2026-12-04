"""The dynamic MCP bridge: `tool_search`, `tool_describe`, `tool_call` (PLAN.md §6.2).

A dynamic tool is never in the request's `tools` field: on a small window that alone would spend
the whole schema budget. The model searches for a name, reads one schema, then calls it. That is
worse per call and better per token, which is the correct trade at 8k.

With no server configured every tool returns `unavailable` and says so (M6 decision 11); the tools
exist so the model is never surprised by an empty catalogue, but they never invent a result.
"""

from __future__ import annotations

import json

from pydantic import BaseModel, ConfigDict, Field

from hermes.core.mcp import McpBridge
from hermes.tools.base import Tool, ToolContext
from hermes.tools.registry import register
from hermes.tools.spec import (
    ApprovalKind,
    ToolErrorCode,
    ToolFailure,
    ToolOutput,
    ToolSpec,
)

UNAVAILABLE_MESSAGE = (
    "no MCP server is configured or enabled; add one under mcp.servers and allow its name in "
    "plugins.allow"
)


class ToolSearchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(default="", max_length=200, description="Substring of a name or summary.")
    limit: int = Field(default=20, ge=1, le=100)


class ToolDescribeArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=200, description="Qualified name, server/tool.")


class ToolCallArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=200, description="Qualified name, server/tool.")
    arguments: dict[str, object] = Field(
        default_factory=dict, description="Arguments object for the remote tool."
    )


def _bridge(ctx: ToolContext) -> McpBridge | None:
    return ctx.mcp


@register
class ToolSearchTool(Tool):
    spec = ToolSpec(
        name="tool_search",
        summary="Search the tools exposed by configured MCP servers.",
        description=(
            "Returns qualified names (`server/tool`) and one-line summaries for MCP tools that "
            "match the query. Follow with tool_describe to read a schema, then tool_call to run "
            "it. Dynamic tools are not in your normal tool list, so search first if unsure."
        ),
        parameters=ToolSearchArgs,
        approval=ApprovalKind.NEVER,
        timeout_s=15.0,
        concurrency_safe=True,
        idempotent=True,
        tags=frozenset({"mcp", "discovery"}),
    )

    async def run(self, ctx: ToolContext, args: BaseModel) -> ToolOutput:
        if not isinstance(args, ToolSearchArgs):
            return ToolOutput.failed(
                ToolFailure(ToolErrorCode.INVALID_ARGUMENTS, "expected ToolSearchArgs")
            )
        bridge = _bridge(ctx)
        if bridge is None:
            return ToolOutput.failed(ToolFailure(ToolErrorCode.UNAVAILABLE, UNAVAILABLE_MESSAGE))
        matches = await bridge.search(args.query, limit=args.limit)
        if not matches:
            return ToolOutput.success("no MCP tool matched")
        lines = [f"{info.name} — {info.summary}" for info in matches]
        return ToolOutput.success("\n".join(lines))


@register
class ToolDescribeTool(Tool):
    spec = ToolSpec(
        name="tool_describe",
        summary="Read the JSON schema of one MCP tool.",
        description=(
            "Given a qualified `server/tool` name from tool_search, return its summary and input "
            "schema so the arguments can be built correctly. Read-only."
        ),
        parameters=ToolDescribeArgs,
        approval=ApprovalKind.NEVER,
        timeout_s=15.0,
        concurrency_safe=True,
        idempotent=True,
        tags=frozenset({"mcp", "discovery"}),
    )

    async def run(self, ctx: ToolContext, args: BaseModel) -> ToolOutput:
        if not isinstance(args, ToolDescribeArgs):
            return ToolOutput.failed(
                ToolFailure(ToolErrorCode.INVALID_ARGUMENTS, "expected ToolDescribeArgs")
            )
        bridge = _bridge(ctx)
        if bridge is None:
            return ToolOutput.failed(ToolFailure(ToolErrorCode.UNAVAILABLE, UNAVAILABLE_MESSAGE))
        info = await bridge.describe(args.name)
        if info is None:
            return ToolOutput.failed(
                ToolFailure(
                    ToolErrorCode.NOT_FOUND,
                    f"unknown MCP tool: {args.name}",
                    hint="call tool_search first",
                )
            )
        body = {
            "name": info.name,
            "server": info.server,
            "summary": info.summary,
            "input_schema": dict(info.schema),
        }
        return ToolOutput.success(json.dumps(body, ensure_ascii=False, indent=2))


@register
class ToolCallTool(Tool):
    spec = ToolSpec(
        name="tool_call",
        summary="Call one MCP tool by qualified name.",
        description=(
            "Runs `server/tool` with an arguments object. An MCP server is untrusted code, so this "
            "is a destructive action that may need approval. The result is the server's text "
            "content, or its error message; this tool never raises."
        ),
        parameters=ToolCallArgs,
        approval=ApprovalKind.DESTRUCTIVE,
        timeout_s=60.0,
        subject="name",
        tags=frozenset({"mcp"}),
    )

    async def run(self, ctx: ToolContext, args: BaseModel) -> ToolOutput:
        if not isinstance(args, ToolCallArgs):
            return ToolOutput.failed(
                ToolFailure(ToolErrorCode.INVALID_ARGUMENTS, "expected ToolCallArgs")
            )
        bridge = _bridge(ctx)
        if bridge is None:
            return ToolOutput.failed(ToolFailure(ToolErrorCode.UNAVAILABLE, UNAVAILABLE_MESSAGE))
        result = await bridge.call(args.name, args.arguments)
        if not result.ok:
            return ToolOutput.failed(
                ToolFailure(ToolErrorCode.TOOL_CRASHED, result.content, hint="server reported")
            )
        return ToolOutput.success(result.content)

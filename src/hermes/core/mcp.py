"""The MCP bridge vocabulary, shared by `tools/` and `agent/` without importing each other.

`tools/mcp.py` implements this protocol over a stdio JSON-RPC transport; `tools/base.py` carries it
on `ToolContext`; the loop only passes it through. A dynamic tool is never in the request's `tools`
field (PLAN.md §6.2): the model reaches it through `tool_search` / `tool_describe` / `tool_call`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True, slots=True)
class McpToolInfo:
    """One tool advertised by one server. `name` is qualified as `server/tool`."""

    server: str
    name: str
    summary: str
    schema: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class McpCallResult:
    ok: bool
    content: str


class McpBridge(Protocol):
    """What the three dynamic tools need; `None` on `ToolContext` means no server is configured."""

    async def search(self, query: str, *, limit: int = 20) -> tuple[McpToolInfo, ...]: ...

    async def describe(self, name: str) -> McpToolInfo | None: ...

    async def call(self, name: str, arguments: Mapping[str, object]) -> McpCallResult: ...

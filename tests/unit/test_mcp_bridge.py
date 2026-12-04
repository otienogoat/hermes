"""The MCP JSON-RPC proxy, driven by a scripted transport (PLAN.md §6.2, M6 decision 11)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from hermes.config.models import ToolConfig
from hermes.core.clock import FakeClock
from hermes.core.logging import NullLogger
from hermes.tools.base import ToolContext
from hermes.tools.builtin.mcp_bridge import (
    ToolCallArgs,
    ToolCallTool,
    ToolDescribeArgs,
    ToolDescribeTool,
    ToolSearchArgs,
    ToolSearchTool,
)
from hermes.tools.mcp import McpManager, McpServer
from hermes.tools.sandbox import RootedPathPolicy
from hermes.tools.spec import ToolErrorCode

TOOLS = [
    {
        "name": "read_note",
        "description": "Read a note by name.",
        "inputSchema": {"type": "object", "properties": {"name": {"type": "string"}}},
    },
    {
        "name": "write_note",
        "description": "Write a note.",
        "inputSchema": {"type": "object", "properties": {"name": {"type": "string"}}},
    },
    {
        "name": "explode",
        "description": "Always returns an error.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


class ScriptedTransport:
    """A `JsonRpcTransport` that answers from a dict and records every call."""

    def __init__(self, *, tools: list[dict[str, object]] | None = None) -> None:
        self.tools = TOOLS if tools is None else tools
        self.calls: list[tuple[str, Mapping[str, object]]] = []
        self.notifications: list[str] = []
        self.started = False
        self.closed = False
        self.fail_start = False

    async def start(self) -> None:
        if self.fail_start:
            raise OSError("cannot spawn")
        self.started = True

    async def request(
        self, method: str, params: Mapping[str, object]
    ) -> Mapping[str, object]:
        self.calls.append((method, params))
        if method == "initialize":
            return {"protocolVersion": "2024-11-05", "capabilities": {}}
        if method == "tools/list":
            return {"tools": self.tools}
        if method == "tools/call":
            name = params.get("name")
            if name == "read_note":
                return {"content": [{"type": "text", "text": "the note body"}]}
            if name == "explode":
                return {
                    "isError": True,
                    "content": [{"type": "text", "text": "server said no"}],
                }
            return {"content": [{"type": "text", "text": "ok"}]}
        return {}

    async def notify(self, method: str, params: Mapping[str, object]) -> None:
        self.notifications.append(method)

    async def close(self) -> None:
        self.closed = True


def context(root: Path, *, mcp: McpManager | None) -> ToolContext:
    return ToolContext(
        cwd=root,
        sandbox=RootedPathPolicy(root),
        session_id="ses_test",
        turn_id=None,
        call_id="cal_test",
        logger=NullLogger(),
        clock=FakeClock(),
        config=ToolConfig(),
        mcp=mcp,
    )


async def manager() -> tuple[McpManager, ScriptedTransport]:
    transport = ScriptedTransport()
    manager_ = McpManager([McpServer("demo", transport)])
    await manager_.start()
    return manager_, transport


async def test_handshake_lists_then_qualifies_names(tmp_path: Path) -> None:
    bridge, transport = await manager()
    try:
        methods = [method for method, _ in transport.calls]
        assert methods == ["initialize", "tools/list"]
        assert "notifications/initialized" in transport.notifications
        found = await bridge.search("note")
        assert [info.name for info in found] == ["demo/read_note", "demo/write_note"]
        note = await bridge.describe("demo/read_note")
        assert note is not None
        assert note.schema["type"] == "object"
    finally:
        await bridge.close()


async def test_calls_extract_text_and_report_errors(tmp_path: Path) -> None:
    bridge, _ = await manager()
    try:
        ok = await bridge.call("demo/read_note", {"name": "a"})
        assert ok.ok is True
        assert ok.content == "the note body"
        failed = await bridge.call("demo/explode", {})
        assert failed.ok is False
        assert failed.content == "server said no"
        unknown = await bridge.call("demo/missing", {})
        assert unknown.ok is False
        assert "unknown MCP tool" in unknown.content
    finally:
        await bridge.close()


async def test_search_without_a_query_returns_everything(tmp_path: Path) -> None:
    bridge, _ = await manager()
    try:
        assert len(await bridge.search("")) == 3
        assert await bridge.search("write") != ()
        assert await bridge.search("nothing-matches") == ()
    finally:
        await bridge.close()


async def test_a_server_that_will_not_start_is_a_problem(tmp_path: Path) -> None:
    transport = ScriptedTransport()
    transport.fail_start = True
    bridge = McpManager([McpServer("broken", transport)])
    await bridge.start()
    try:
        assert bridge.problems() == ("broken: cannot spawn",)
        assert bridge._tools == {}
    finally:
        await bridge.close()


async def test_tools_report_unavailable_with_no_bridge(tmp_path: Path) -> None:
    ctx = context(tmp_path, mcp=None)
    for tool, args in (
        (ToolSearchTool(), ToolSearchArgs(query="x")),
        (ToolDescribeTool(), ToolDescribeArgs(name="demo/read_note")),
        (ToolCallTool(), ToolCallArgs(name="demo/read_note")),
    ):
        output = await tool.run(ctx, args)
        assert output.ok is False
        assert output.failure is not None
        assert output.failure.code == ToolErrorCode.UNAVAILABLE
        assert "no MCP server" in output.content


async def test_search_describe_and_call_through_the_tools(tmp_path: Path) -> None:
    bridge, _ = await manager()
    ctx = context(tmp_path, mcp=bridge)
    try:
        found = await ToolSearchTool().run(ctx, ToolSearchArgs(query="read"))
        assert found.ok is True
        assert "demo/read_note" in found.content

        described = await ToolDescribeTool().run(
            ctx, ToolDescribeArgs(name="demo/read_note")
        )
        assert described.ok is True
        assert '"demo/read_note"' in described.content
        assert "Read a note by name." in described.content

        called = await ToolCallTool().run(
            ctx, ToolCallArgs(name="demo/read_note", arguments={"name": "a"})
        )
        assert called.ok is True
        assert called.content == "the note body"

        failed = await ToolCallTool().run(ctx, ToolCallArgs(name="demo/explode"))
        assert failed.ok is False
        assert failed.failure is not None
        assert failed.failure.code == ToolErrorCode.TOOL_CRASHED
        assert "server said no" in failed.content
    finally:
        await bridge.close()


async def test_describe_of_an_unknown_tool_is_not_found(tmp_path: Path) -> None:
    bridge, _ = await manager()
    ctx = context(tmp_path, mcp=bridge)
    try:
        output = await ToolDescribeTool().run(
            ctx, ToolDescribeArgs(name="demo/missing")
        )
        assert output.ok is False
        assert output.failure is not None
        assert output.failure.code == ToolErrorCode.NOT_FOUND
    finally:
        await bridge.close()


async def test_close_is_idempotent_and_reaps_the_transport() -> None:
    transport = ScriptedTransport()
    bridge = McpManager([McpServer("demo", transport)])
    await bridge.start()
    await bridge.close()
    await bridge.close()
    assert transport.closed is True
    assert await bridge.search("") == ()

"""M6 acceptance: one session through two surfaces, a gateway round-trip, plugins, MCP.

The four scenarios are exactly the ones PLAN.md §12 names in "Done when": CLI and HTTP produce
the same event sequence; a chat gateway answers a clarify and the answer reaches the model; an
allowlisted plugin appears while an unlisted one does not, and `--no-plugins` removes both; an MCP
server's tool is discoverable and callable without ever entering the request's `tools` field.
"""

from __future__ import annotations

import asyncio
import io
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from rich.console import Console

from hermes.agent.approval import ApprovalPolicy
from hermes.config.models import Config
from hermes.core.events import ToolResult
from hermes.core.result import Ok
from hermes.llm.fake import FakeTransport, ScriptedCall, TurnScript
from hermes.main import Harness, build_harness
from hermes.surfaces.base import InboundEvent, Surface
from hermes.surfaces.cli.surface import CliSurface
from hermes.surfaces.gateways.client import GatewayMessage
from hermes.surfaces.gateways.platforms import DiscordGateway
from hermes.surfaces.http.surface import ApiServerSurface
from hermes.tools.catalog import FakeProbe, ToolCatalog
from hermes.tools.mcp import McpManager, McpServer
from tests.helpers import build_harness as build_loop_harness
from tests.helpers import config_for, expect_ok, wide_profile


async def run_surface(
    harness: Harness, surface: Surface, *, session_id: str, message: str
) -> list[str]:
    """Drive one scripted turn and return the event types the surface rendered."""
    runtime = await harness.new_runtime(surface, session_id=session_id)
    await runtime.loop.send(session_id, message)
    seen: list[str] = []
    async for event in runtime.loop.run(session_id):
        seen.append(event.type.value)
        runtime.surface.render(event)
    await runtime.close()
    return seen


def test_cli_and_http_render_the_same_event_sequence(tmp_path: Path) -> None:
    config = config_for(tmp_path)

    async def run() -> tuple[list[str], list[str]]:
        cli_transport = FakeTransport([TurnScript(text="hello")])
        cli_built = await build_harness(
            config, cwd=tmp_path, profile_name="fake", transport=cli_transport
        )
        assert isinstance(cli_built, Ok), cli_built
        console = Console(file=io.StringIO(), width=100, force_terminal=False, no_color=True)
        cli = CliSurface(console, interactive=False)
        cli_types = await run_surface(
            cli_built.value, cli, session_id="ses_cli", message="say hello"
        )
        await cli_built.value.close()

        http_transport = FakeTransport([TurnScript(text="hello")])
        http_built = await build_harness(
            config, cwd=tmp_path, profile_name="fake", transport=http_transport
        )
        assert isinstance(http_built, Ok), http_built
        http = ApiServerSurface()
        subscriber = http.subscribe()
        runtime = await http_built.value.new_runtime(http, session_id="ses_http")
        await runtime.loop.send("ses_http", "say hello")
        async for event in runtime.loop.run("ses_http"):
            http.render(event)
        await runtime.close()

        http_types: list[str] = []
        while not subscriber.queue.empty():
            frame = subscriber.queue.get_nowait()
            if frame.get("frame") == "event":
                http_types.append(str(frame["type"]))
        await http_built.value.close()
        return cli_types, http_types

    cli_types, http_types = asyncio.run(run())
    assert cli_types == http_types
    assert cli_types[0] == "session.started"
    assert cli_types[-1] == "session.ended"


class FakeChatClient:
    """In-memory `GatewayClient`: pushed messages are polled, sends are recorded."""

    def __init__(self) -> None:
        self.queue: asyncio.Queue[GatewayMessage] = asyncio.Queue()
        self.sent: list[str] = []

    async def poll(self, *, timeout_s: float) -> Sequence[GatewayMessage]:
        try:
            return [await asyncio.wait_for(self.queue.get(), timeout=timeout_s)]
        except TimeoutError:
            return []

    async def send(self, channel_id: str, text: str) -> None:
        self.sent.append(text)

    def push(self, text: str) -> None:
        self.queue.put_nowait(
            GatewayMessage(channel_id="chan", user_id="user", text=text)
        )


async def wait_until(predicate: Callable[[], bool], *, seconds: float = 5.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + seconds
    while not predicate():
        if loop.time() > deadline:
            raise AssertionError("condition not met in time")
        await asyncio.sleep(0.01)


def test_gateway_clarify_answer_reaches_the_model(tmp_path: Path) -> None:
    transport = FakeTransport(
        [
            TurnScript(
                tool_calls=(
                    ScriptedCall(
                        name="clarify",
                        arguments={"question": "Which colour?", "options": ["red", "blue"]},
                    ),
                )
            ),
            TurnScript(text="blue it is"),
        ]
    )

    async def run() -> None:
        built = await build_harness(
            config_for(tmp_path), cwd=tmp_path, profile_name="fake", transport=transport
        )
        assert isinstance(built, Ok), built
        harness = built.value
        client = FakeChatClient()
        gateway = DiscordGateway(
            client, channel_id="chan", answer_timeout_s=5, poll_timeout_s=0.05
        )
        runtime = await harness.new_runtime(gateway, session_id="ses_gw")
        inbound_messages: asyncio.Queue[str] = asyncio.Queue()

        async def read_inbound() -> None:
            async for inbound in gateway.events():
                if inbound.kind is InboundEvent.USER_MESSAGE:
                    inbound_messages.put_nowait(inbound.text)

        async def pump_turns() -> None:
            while True:
                text = await inbound_messages.get()
                await runtime.loop.send("ses_gw", text)
                async for event in runtime.loop.run("ses_gw"):
                    gateway.render(event)

        reader = asyncio.create_task(read_inbound())
        pump = asyncio.create_task(pump_turns())
        try:
            client.push("pick a colour")
            await wait_until(lambda: any("Which colour?" in text for text in client.sent))
            client.push("blue")
            await wait_until(lambda: any("blue it is" in text for text in client.sent))
        finally:
            reader.cancel()
            pump.cancel()
            await asyncio.gather(reader, pump, return_exceptions=True)
        await runtime.close()
        await harness.close()

        last_request = transport.requests()[-1]
        assert "USER_ANSWER: blue" in last_request.messages[-1].text()

    asyncio.run(run())


PLUGIN_SOURCE = '''\
from pydantic import BaseModel, ConfigDict

from hermes.tools.base import Tool, ToolContext
from hermes.tools.spec import ToolOutput, ToolSpec


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Ping(Tool):
    plugin = True
    spec = ToolSpec(
        name="{tool_name}", summary="Ping.", description="Returns pong.", parameters=Args
    )

    async def run(self, ctx: ToolContext, args: BaseModel) -> ToolOutput:
        return ToolOutput.success("pong")


TOOLS = [Ping]
'''


def write_plugin(root: Path, name: str, tool_name: str) -> None:
    folder = root / name
    folder.mkdir(parents=True)
    (folder / f"plugin_{name}.py").write_text(
        PLUGIN_SOURCE.format(tool_name=tool_name), encoding="utf-8"
    )
    manifest = (
        "spec_version: 1\n"
        f"name: {name}\n"
        "version: 0.1.0\n"
        f'entry_point: "plugin_{name}:TOOLS"\n'
    )
    (folder / "plugin.yaml").write_text(manifest, encoding="utf-8")


def test_plugin_allowlist_and_no_plugins(tmp_path: Path) -> None:
    root = tmp_path / "plugins"
    write_plugin(root, "alpha", "alpha_ping")
    write_plugin(root, "beta", "beta_ping")
    probe = FakeProbe(binaries=("powershell", "bash"))

    catalog = expect_ok(
        ToolCatalog.discover(probe, plugin_allowlist=("alpha",), plugin_dirs=(root,))
    )
    assert catalog.get("alpha_ping") is not None
    assert catalog.get("beta_ping") is None

    disabled = expect_ok(
        ToolCatalog.discover(
            probe, plugin_allowlist=("alpha",), plugin_dirs=(root,), no_plugins=True
        )
    )
    assert disabled.get("alpha_ping") is None
    assert disabled.get("beta_ping") is None


class NoteTransport:
    """The scripted MCP server: one read-only tool that returns a fixed body."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def start(self) -> None:
        return None

    async def request(
        self, method: str, params: Mapping[str, object]
    ) -> Mapping[str, object]:
        self.calls.append(method)
        if method == "tools/list":
            return {
                "tools": [
                    {
                        "name": "read_note",
                        "description": "Read a note.",
                        "inputSchema": {"type": "object", "properties": {}},
                    }
                ]
            }
        if method == "tools/call":
            return {"content": [{"type": "text", "text": "the note body"}]}
        return {}

    async def notify(self, method: str, params: Mapping[str, object]) -> None:
        return None

    async def close(self) -> None:
        return None


def full_config(tmp_path: Path) -> Config:
    config = config_for(tmp_path)
    agent = config.agent.model_copy(update={"preset": "full"})
    return config.model_copy(update={"agent": agent})


def test_mcp_tool_is_discoverable_and_never_in_the_schema(tmp_path: Path) -> None:
    script = [
        TurnScript(
            tool_calls=(ScriptedCall(name="tool_search", arguments={"query": "note"}),)
        ),
        TurnScript(
            tool_calls=(
                ScriptedCall(
                    name="tool_call",
                    arguments={"name": "demo/read_note", "arguments": {"name": "a"}},
                ),
            )
        ),
        TurnScript(text="done"),
    ]

    async def run() -> None:
        bridge = McpManager([McpServer("demo", NoteTransport())])
        await bridge.start()
        try:
            harness = build_loop_harness(
                tmp_path,
                script,
                config=full_config(tmp_path),
                # 100k, not the 65k default: FULL grew with M7's `cronjob_manage`, and at 65k the
                # rank cap drops `tool_search`/`tool_describe` before the MCP round-trip starts.
                profile=wide_profile(100_000),
                approval=ApprovalPolicy(default="allow"),
                mcp=bridge,
            )
            events = await harness.send("find and read the note")
        finally:
            await bridge.close()

        results = [
            event.payload for event in events if isinstance(event.payload, ToolResult)
        ]
        assert any("demo/read_note" in result.content for result in results)
        assert any(result.content == "the note body" for result in results)

        for request in harness.transport.requests():
            names = {schema.name for schema in request.tools}
            assert "demo/read_note" not in names
            assert {"tool_search", "tool_call"} <= names

    asyncio.run(run())

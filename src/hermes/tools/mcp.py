"""The MCP client: line-delimited JSON-RPC over a subprocess's stdio (PLAN.md §6.2).

Three layers keep the network-shaped part testable without a subprocess:

- `JsonRpcTransport` is the seam. `StdioJsonRpc` speaks to a real server; a test supplies a
  scripted one.
- `McpServer` owns the handshake and the two calls (`tools/list`, `tools/call`).
- `McpManager` aggregates servers behind the `McpBridge` protocol the three dynamic tools consume.

Nothing here is on the request's `tools` field. A dynamic tool is discovered at runtime and reached
through `tool_call`, so an 8k model pays one schema row, not N (M6 decision 11).
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping, Sequence
from typing import Protocol

from hermes.core.mcp import McpBridge, McpCallResult, McpToolInfo

PROTOCOL_VERSION = "2024-11-05"


class JsonRpcTransport(Protocol):
    async def start(self) -> None: ...

    async def request(self, method: str, params: Mapping[str, object]) -> Mapping[str, object]: ...

    async def notify(self, method: str, params: Mapping[str, object]) -> None: ...

    async def close(self) -> None: ...


class StdioJsonRpc:
    """One JSON-RPC connection to a server process. Lazy: `start()` spawns, `close()` reaps."""

    def __init__(
        self, command: str, args: Sequence[str] = (), *, timeout_s: float = 30.0
    ) -> None:
        self._command = command
        self._args = tuple(args)
        self._timeout_s = timeout_s
        self._process: asyncio.subprocess.Process | None = None
        self._lock = asyncio.Lock()
        self._next_id = 0

    async def start(self) -> None:
        if self._process is not None:
            return
        self._process = await asyncio.create_subprocess_exec(
            self._command,
            *self._args,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )

    async def request(
        self, method: str, params: Mapping[str, object]
    ) -> Mapping[str, object]:
        process = self._require()
        async with self._lock:
            self._next_id += 1
            payload = {
                "jsonrpc": "2.0",
                "id": self._next_id,
                "method": method,
                "params": dict(params),
            }
            assert process.stdin is not None
            assert process.stdout is not None
            process.stdin.write((json.dumps(payload) + "\n").encode("utf-8"))
            await process.stdin.drain()
            line = await asyncio.wait_for(process.stdout.readline(), self._timeout_s)
            if not line:
                raise RuntimeError("MCP server closed its stdout")
            response = json.loads(line)
            if "error" in response:
                raise RuntimeError(f"MCP error for {method}: {response['error']}")
            result = response.get("result", {})
            if not isinstance(result, dict):
                raise RuntimeError(f"MCP {method} returned a non-object result")
            return result

    async def notify(self, method: str, params: Mapping[str, object]) -> None:
        process = self._require()
        async with self._lock:
            assert process.stdin is not None
            payload = {"jsonrpc": "2.0", "method": method, "params": dict(params)}
            process.stdin.write((json.dumps(payload) + "\n").encode("utf-8"))
            await process.stdin.drain()

    async def close(self) -> None:
        process, self._process = self._process, None
        if process is None:
            return
        if process.stdin is not None:
            process.stdin.close()
        try:
            await asyncio.wait_for(process.wait(), timeout=5.0)
        except TimeoutError:
            process.kill()
            await process.wait()

    def _require(self) -> asyncio.subprocess.Process:
        if self._process is None:
            raise RuntimeError("StdioJsonRpc.start() has not been called")
        return self._process


class McpServer:
    """One initialized server: handshake once, then list and call tools."""

    def __init__(self, name: str, transport: JsonRpcTransport) -> None:
        self.name = name
        self._transport = transport

    async def start(self) -> None:
        await self._transport.start()
        await self._transport.request(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "hermes", "version": "0.1"},
            },
        )
        await self._transport.notify("notifications/initialized", {})

    async def list_tools(self) -> tuple[Mapping[str, object], ...]:
        result = await self._transport.request("tools/list", {})
        tools = result.get("tools", [])
        if not isinstance(tools, list):
            return ()
        return tuple(tool for tool in tools if isinstance(tool, dict))

    async def call(
        self, name: str, arguments: Mapping[str, object]
    ) -> McpCallResult:
        result = await self._transport.request(
            "tools/call", {"name": name, "arguments": dict(arguments)}
        )
        return _call_result(result)

    async def close(self) -> None:
        await self._transport.close()


class McpManager(McpBridge):
    """All configured servers behind one bridge. Failures are problems, not exceptions."""

    def __init__(self, servers: Sequence[McpServer]) -> None:
        self._servers = tuple(servers)
        self._tools: dict[str, tuple[McpServer, str, McpToolInfo]] = {}
        self._problems: tuple[str, ...] = ()

    async def start(self) -> None:
        problems: list[str] = []
        for server in self._servers:
            try:
                await server.start()
                raw_tools = await server.list_tools()
            except (OSError, RuntimeError, ValueError, TimeoutError) as exc:
                problems.append(f"{server.name}: {exc}")
                await server.close()
                continue
            for raw in raw_tools:
                remote = raw.get("name")
                if not isinstance(remote, str) or not remote:
                    continue
                qualified = f"{server.name}/{remote}"
                summary = str(raw.get("description") or remote)[:80]
                schema = raw.get("inputSchema")
                info = McpToolInfo(
                    server=server.name,
                    name=qualified,
                    summary=summary,
                    schema=schema if isinstance(schema, dict) else {},
                )
                self._tools[qualified] = (server, remote, info)
        self._problems = tuple(problems)

    def problems(self) -> tuple[str, ...]:
        return self._problems

    async def search(self, query: str, *, limit: int = 20) -> tuple[McpToolInfo, ...]:
        needle = query.strip().lower()
        matches = [
            info
            for name, (_, _, info) in sorted(self._tools.items())
            if not needle or needle in name.lower() or needle in info.summary.lower()
        ]
        return tuple(matches[:limit])

    async def describe(self, name: str) -> McpToolInfo | None:
        entry = self._tools.get(name)
        return None if entry is None else entry[2]

    async def call(self, name: str, arguments: Mapping[str, object]) -> McpCallResult:
        entry = self._tools.get(name)
        if entry is None:
            return McpCallResult(ok=False, content=f"unknown MCP tool: {name}")
        server, remote, _ = entry
        try:
            return await server.call(remote, arguments)
        except (OSError, RuntimeError, ValueError, TimeoutError) as exc:
            return McpCallResult(ok=False, content=f"{name}: {exc}")

    async def close(self) -> None:
        for server in self._servers:
            await server.close()
        self._tools.clear()


def _call_result(result: Mapping[str, object]) -> McpCallResult:
    is_error = bool(result.get("isError", False))
    blocks = result.get("content")
    texts: list[str] = []
    if isinstance(blocks, list):
        for block in blocks:
            if (
                isinstance(block, dict)
                and block.get("type") == "text"
                and isinstance(block.get("text"), str)
            ):
                texts.append(block["text"])
    content = "\n".join(texts) if texts else json.dumps(dict(result), ensure_ascii=False)
    return McpCallResult(ok=not is_error, content=content)

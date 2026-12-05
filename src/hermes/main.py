"""Composition root: the only place where objects are wired together.

Nothing here decides agent behaviour; it reads configuration, constructs collaborators, and hands
them to `AgentLoop`. That is why `hermes doctor` and `hermes chat` cannot disagree about how the
system is assembled (AGENTS.md Rule 7).
"""

from __future__ import annotations

import asyncio
import ctypes
import json
import os
import platform
import shutil
import subprocess
import sys
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

import click
from rich import box
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from hermes.agent.approval import ApprovalOutcome, ApprovalPolicy
from hermes.agent.loop import AgentLoop, ApprovalHandler, ClarifyHandler
from hermes.agent.scheduler import Scheduler
from hermes.agent.stop import Budget, StopReason
from hermes.config.defaults import DEFAULT_CONFIG_PATH, DEFAULT_CONFIG_YAML
from hermes.config.loader import api_key_for, environment, load_config
from hermes.config.models import Config, LLMProfile
from hermes.context.compact import ForkChildStrategy
from hermes.context.manager import ContextManager
from hermes.context.prompt import SystemPromptBuilder
from hermes.core import ids
from hermes.core.clock import Clock, SystemClock
from hermes.core.cron import CronFireResult, CronJob
from hermes.core.delegation import (
    SUMMARY_LIMIT,
    DelegateFn,
    DelegationOutcome,
    DelegationRequest,
)
from hermes.core.errors import BuildProblem
from hermes.core.events import AgentEvent, ApprovalRequested, SessionEnded, TextCompleted
from hermes.core.logging import Logger, configure_logging, get_logger
from hermes.core.messages import Message
from hermes.core.result import Err, Ok, Result
from hermes.core.tokens import TokenCounter
from hermes.llm.fake import FakeTransport
from hermes.llm.limits import effective_context, effective_max_output, validate_profile
from hermes.llm.openai_chat import OpenAIChatTransport
from hermes.llm.openrouter import OpenRouterTransport
from hermes.llm.retry import RetryPolicy
from hermes.llm.tokens import build_counter
from hermes.llm.transport import Transport
from hermes.memory.sqlite import MemoryStoreError, SqliteMemoryStore
from hermes.session.sqlite import SessionStoreError, SqliteSessionStore
from hermes.session.store import EventLog, SessionMeta, SessionStore
from hermes.surfaces.base import NullSurface, Surface
from hermes.surfaces.cli.console import make_console
from hermes.surfaces.cli.surface import CliSurface, event_line
from hermes.surfaces.http.server import ServiceSession, create_app
from hermes.surfaces.http.surface import ApiServerSurface
from hermes.tools.catalog import SystemProbe, ToolCatalog
from hermes.tools.code.factory import code_label
from hermes.tools.mcp import McpManager, McpServer, StdioJsonRpc
from hermes.tools.presets import ToolPreset
from hermes.tools.resolver import ToolsetResolver
from hermes.tools.sandbox import RootedPathPolicy, policy_problems
from hermes.tools.spec import SchemaDetail
from hermes.tools.terminal.factory import backend_label
from hermes.tools.terminal.local import probe_shell_version

FAKE_REPLY = "(fake transport) The offline event pipeline is connected; no model call was made."

# Exit codes are part of the contract (PLAN.md §5.7): a script distinguishes "you asked wrong" from
# "the run failed" from "a human interrupted", so they cannot be inlined as literals at call sites.
EXIT_OK = 0
EXIT_FAILURE = 1
EXIT_USAGE = 2
EXIT_INTERRUPTED = 130


def project_root(cwd: Path) -> Path:
    """Resolve the project root outside the event loop: `Path.resolve` touches the filesystem."""
    return cwd.expanduser().resolve()


@dataclass(frozen=True, slots=True)
class Harness:
    """Collaborators shared by every session in one process (PLAN.md §9.3).

    `new_runtime` is the only place outside a delegate that constructs an `AgentLoop`, so a
    multi-session server and the CLI cannot drift into two wiring paths.
    """

    config: Config
    profile: LLMProfile
    transport: Transport
    catalog: ToolCatalog
    context: ContextManager
    resolver: ToolsetResolver
    store: SqliteSessionStore
    memory: SqliteMemoryStore
    memory_dir: Path | None
    clock: Clock
    sandbox: RootedPathPolicy
    counter: TokenCounter
    context_window: int
    retry_policy: RetryPolicy
    logger: Logger
    delegate: DelegateFn
    mcp: McpManager | None = None

    async def new_runtime(self, surface: Surface, *, session_id: str | None = None) -> Runtime:
        """Attach one surface to one session; the loop owns only that session's mutable state."""
        sid = session_id or ids.new_session_id()
        await surface.start(sid)
        loop = AgentLoop(
            transport=self.transport,
            profile=self.profile,
            catalog=self.catalog,
            context=self.context,
            resolver=self.resolver,
            sessions=self.store,
            events=self.store,
            approval=ApprovalPolicy(
                default="ask" if surface.capabilities.approval else "deny"
            ),
            budget=Budget.from_config(self.config.agent),
            clock=self.clock,
            logger=self.logger,
            config=self.config.agent,
            tool_config=self.config.tools,
            sandbox=self.sandbox,
            retry_policy=self.retry_policy,
            context_window=self.context_window,
            counter=self.counter,
            compaction=ForkChildStrategy(),
            surface_name=surface.name,
            config_hash=self.config.config_hash(),
            approval_handler=approval_handler_for(surface),
            clarify_handler=clarify_handler_for(surface),
            receipts=self.store,
            cron=self.store,
            memory=self.memory,
            memory_dir=self.memory_dir,
            recall=self.store,
            delegate=self.delegate,
            mcp=self.mcp,
        )
        return Runtime(loop=loop, surface=surface, harness=self, session_id=sid)

    async def close(self) -> None:
        """Release the shared database connections (Rule 9). Idempotent at the store layer."""
        try:
            if self.mcp is not None:
                await self.mcp.close()
        finally:
            try:
                await self.store.close()
            finally:
                await self.memory.close()


@dataclass(frozen=True, slots=True)
class Runtime:
    loop: AgentLoop
    surface: Surface
    harness: Harness
    session_id: str
    owns_harness: bool = False

    @property
    def config(self) -> Config:
        return self.harness.config

    @property
    def profile(self) -> LLMProfile:
        return self.harness.profile

    @property
    def context_window(self) -> int:
        return self.harness.context_window

    @property
    def store(self) -> SqliteSessionStore:
        return self.harness.store

    @property
    def memory(self) -> SqliteMemoryStore:
        return self.harness.memory

    async def close(self) -> None:
        """Close this session's process trees and surface; close the harness only if we own it."""
        try:
            await self.loop.close()
        finally:
            try:
                await self.surface.close()
            finally:
                if self.owns_harness:
                    await self.harness.close()


async def fire_cron_job(harness: Harness, job: CronJob) -> CronFireResult:
    """Run one fired job's prompt in a fresh child session and return its id.

    The child is parented to the session that created the job, so `hermes sessions list` shows the
    provenance. `NullSurface` cannot approve, so a destructive tool in a cron prompt is denied
    rather than silently run while nobody is watching.
    """
    child_id = ids.new_session_id()
    await harness.store.create(
        SessionMeta(
            session_id=child_id,
            model=harness.profile.model,
            cwd=str(harness.sandbox.root),
            created_at=harness.clock.now(),
            parent_session_id=job.session_id,
        )
    )
    runtime = await harness.new_runtime(NullSurface(), session_id=child_id)
    try:
        await runtime.loop.send(child_id, job.prompt)
        async for _event in runtime.loop.run(child_id):
            pass
    finally:
        await runtime.close()
    return CronFireResult(child_session_id=child_id)


def make_transport(
    profile: LLMProfile, *, api_key: str = "", timeout_s: float = 120.0
) -> Result[Transport, BuildProblem]:
    """Build the transport for a profile.

    The API key is passed in; this function never reads the environment (Rule 8). The fake
    transport keeps `hermes chat --profile fake` and the tests offline.
    """
    match profile.transport:
        case "fake":
            return Ok(FakeTransport((), default_text=FAKE_REPLY))
        case "openrouter":
            return Ok(
                OpenRouterTransport(
                    api_key=api_key,
                    model=profile.model,
                    base_url=profile.base_url,
                    timeout_s=timeout_s,
                )
            )
        case "openai":
            return Ok(
                OpenAIChatTransport(
                    api_key=api_key,
                    model=profile.model,
                    base_url=profile.base_url,
                    timeout_s=timeout_s,
                )
            )
        case _:
            return Err(
                BuildProblem(
                    code="transport_not_implemented",
                    message=(
                        f"the {profile.transport!r} transport is not built yet; use "
                        "`openrouter`, `openai`, or `fake`"
                    ),
                    hint="run `hermes chat --profile fake` for the offline pipeline",
                )
            )


def discover_catalog(
    config: Config, *, no_plugins: bool = False
) -> Result[ToolCatalog, BuildProblem]:
    """One discovery path for `chat`, `doctor`, and `tools` (AGENTS.md Rule 7).

    Discovery is synchronous and side-effect-free beyond `shutil.which` probes, so every command can
    call it without a second wiring path that could disagree about plugin policy.
    """
    result = ToolCatalog.discover(
        SystemProbe(environment()),
        plugin_allowlist=() if no_plugins else config.plugins.allow,
        no_plugins=no_plugins or config.plugins.no_plugins,
        plugin_dirs=config.plugins.dirs,
    )
    if isinstance(result, Err):
        return Err(
            BuildProblem(
                code="tool_catalog_invalid",
                message=result.error.render(),
                hint="a builtin tool spec is malformed; this is a bug, not a config error",
            )
        )
    return Ok(result.value)


def build_mcp_manager(config: Config, *, no_plugins: bool) -> McpManager | None:
    """Build the bridge for allowlisted servers, or `None` when none are configured.

    A server runs only when its name is in `plugins.allow` and `--no-plugins` is off: an MCP server
    is untrusted code producing tool calls, so it gets the same trust boundary as a plugin
    (M6 decision 11). `start()` records failures as problems instead of raising.
    """
    if no_plugins or config.plugins.no_plugins:
        return None
    allow = set(config.plugins.allow)
    servers = tuple(
        McpServer(
            server.name,
            StdioJsonRpc(server.command, server.args, timeout_s=server.timeout_s),
        )
        for server in config.mcp.servers
        if server.name in allow
    )
    return McpManager(servers) if servers else None


async def build_harness(
    config: Config,
    *,
    cwd: Path,
    profile_name: str | None = None,
    no_plugins: bool = False,
    clock: Clock | None = None,
    transport: Transport | None = None,
) -> Result[Harness, BuildProblem]:
    """Open the long-lived collaborators once: transport, catalog, stores, sandbox, prompt.

    Everything here is per process, not per session (PLAN.md §9.3). `build` and `hermes serve` both
    call this, and only `Harness.new_runtime` constructs a loop.
    """
    profile_key = profile_name or config.llm.default_profile
    chosen = config.llm.profiles.get(profile_key)
    if chosen is None:
        return Err(
            BuildProblem(
                code="unknown_profile",
                message=f"profile {profile_key!r} is not defined",
                hint=f"available profiles: {', '.join(sorted(config.llm.profiles))}",
            )
        )

    key_result = api_key_for(chosen)
    if transport is None:
        if isinstance(key_result, Err):
            return Err(
                BuildProblem(
                    code=key_result.error.code,
                    message=key_result.error.message,
                    hint=key_result.error.hint,
                )
            )
        transport_result = make_transport(
            chosen, api_key=key_result.value, timeout_s=config.agent.request_timeout_s
        )
        if isinstance(transport_result, Err):
            return Err(transport_result.error)
        transport = transport_result.value

    profile_problems = validate_profile(chosen, transport.capabilities)
    if profile_problems:
        return Err(
            BuildProblem(
                code="invalid_profile",
                message="; ".join(problem.render() for problem in profile_problems),
                hint=f"edit llm.profiles.{profile_key} in config.yaml",
            )
        )

    catalog_result = discover_catalog(config, no_plugins=no_plugins)
    if isinstance(catalog_result, Err):
        return Err(catalog_result.error)
    catalog = catalog_result.value

    root = project_root(cwd)
    sandbox = RootedPathPolicy(root, allow_outside_read=())
    sandbox_problems = policy_problems(sandbox, writable=True)
    if sandbox_problems:
        return Err(
            BuildProblem(
                code="invalid_project_root",
                message="; ".join(problem.render() for problem in sandbox_problems),
                hint="point --cwd at an existing directory",
            )
        )

    clock = clock or SystemClock()
    store = SqliteSessionStore(config.session.db_path.expanduser(), clock=clock)
    try:
        await store.start()
    except SessionStoreError as exc:
        return Err(
            BuildProblem(
                code="session_store_unavailable",
                message=f"cannot open session database {config.session.db_path}: {exc}",
                hint="check session.db_path in config.yaml and that the directory is writable",
            )
        )
    memory = SqliteMemoryStore(config.session.db_path.expanduser(), clock=clock)
    try:
        await memory.start()
    except MemoryStoreError as exc:
        await store.close()
        return Err(
            BuildProblem(
                code="memory_store_unavailable",
                message=f"cannot open the memory database {config.session.db_path}: {exc}",
                hint="check session.db_path in config.yaml and that the directory is writable",
            )
        )
    memory_dir = config.memory.dir.expanduser() if config.memory.project else None
    counter = build_counter(chosen.tokenizer, hf_model=chosen.hf_model)
    window = effective_context(chosen, transport.capabilities)
    detail: SchemaDetail = "full" if window >= 16_000 else "summary"
    resolver = ToolsetResolver(catalog, counter, schema_share=0.2, detail=detail)
    context = ContextManager(
        counter=counter,
        prompt=SystemPromptBuilder(),
        cwd=root,
        clock=clock,
        shell=config.tools.shell,
    )
    logger: Logger = get_logger("agent")
    retry_policy = RetryPolicy(
        max_attempts=config.llm.retry.max_attempts,
        base_delay_s=config.llm.retry.base_delay_s,
        max_delay_s=config.llm.retry.max_delay_s,
        jitter=config.llm.retry.jitter,
    )
    delegate = make_delegate(
        config=config,
        transport=transport,
        profile=chosen,
        catalog=catalog,
        context=context,
        resolver=resolver,
        sessions=store,
        events=store,
        retry_policy=retry_policy,
        counter=counter,
        window=window,
        clock=clock,
        logger=logger,
        sandbox=sandbox,
    )
    mcp = build_mcp_manager(config, no_plugins=no_plugins)
    if mcp is not None:
        await mcp.start()
    return Ok(
        Harness(
            config=config,
            profile=chosen,
            transport=transport,
            catalog=catalog,
            context=context,
            resolver=resolver,
            store=store,
            memory=memory,
            memory_dir=memory_dir,
            clock=clock,
            sandbox=sandbox,
            counter=counter,
            context_window=window,
            retry_policy=retry_policy,
            logger=logger,
            delegate=delegate,
            mcp=mcp,
        )
    )


async def build(
    config: Config,
    *,
    cwd: Path,
    profile_name: str | None = None,
    interactive: bool,
    no_plugins: bool = False,
    session_id: str | None = None,
    clock: Clock | None = None,
    output_json: bool | None = None,
    surface: Surface | None = None,
) -> Result[Runtime, BuildProblem]:
    """One harness plus one CLI-shaped session, the shape every existing caller expects."""
    harness_result = await build_harness(
        config,
        cwd=cwd,
        profile_name=profile_name,
        no_plugins=no_plugins,
        clock=clock,
    )
    if isinstance(harness_result, Err):
        return Err(harness_result.error)
    harness = harness_result.value

    emit_json = config.surface.json_output if output_json is None else output_json
    chosen_surface = surface or CliSurface(
        show_reasoning=config.surface.show_reasoning,
        interactive=interactive and not emit_json,
        output_json=emit_json,
    )
    runtime = await harness.new_runtime(chosen_surface, session_id=session_id)
    return Ok(
        Runtime(
            loop=runtime.loop,
            surface=runtime.surface,
            harness=harness,
            session_id=runtime.session_id,
            owns_harness=True,
        )
    )


def make_delegate(
    *,
    config: Config,
    transport: Transport,
    profile: LLMProfile,
    catalog: ToolCatalog,
    context: ContextManager,
    resolver: ToolsetResolver,
    sessions: SessionStore,
    events: EventLog,
    retry_policy: RetryPolicy,
    counter: TokenCounter,
    window: int,
    clock: Clock,
    logger: Logger,
    sandbox: RootedPathPolicy,
) -> DelegateFn:
    """Build the nested-run function the `delegate` tool receives (PLAN.md §6.1 row 14).

    Depth 1 is structural: the child is constructed without `delegate`, so it has no way to recurse.
    Read-only is structural too: the child's preset is `readonly` regardless of the parent's choice,
    and its approval policy is `deny`, so even a model that hallucinates a write cannot get one.
    """
    child_agent = config.agent.model_copy(update={"preset": ToolPreset.READONLY.value})

    async def delegate(request: DelegationRequest) -> DelegationOutcome:
        child_id = ids.new_session_id()
        await sessions.create(
            SessionMeta(
                session_id=child_id,
                model=profile.model,
                cwd=str(sandbox.root),
                created_at=clock.now(),
                parent_session_id=request.parent_session_id,
            )
        )
        child = AgentLoop(
            transport=transport,
            profile=profile,
            catalog=catalog,
            context=context,
            resolver=resolver,
            sessions=sessions,
            events=events,
            approval=ApprovalPolicy(default="deny"),
            budget=Budget(
                max_iterations=request.max_iterations,
                max_total_tokens=config.agent.max_total_tokens,
                # The tool call's own timeout is the outer bound; the child stops first so it can
                # report why instead of being cut off mid-turn.
                max_wall_clock_s=min(config.agent.max_wall_clock_s, 540.0),
                max_output_bytes=config.agent.max_output_bytes,
            ),
            clock=clock,
            logger=logger,
            config=child_agent,
            tool_config=config.tools,
            sandbox=sandbox,
            retry_policy=retry_policy,
            context_window=window,
            counter=counter,
            compaction=ForkChildStrategy(),
            surface_name="delegate",
            config_hash=config.config_hash(),
        )

        summary = ""
        stop = StopReason.COMPLETED.value
        iterations = 0
        tokens = 0
        try:
            await child.send(child_id, request.task)
            async for event in child.run(child_id):
                payload = event.payload
                if isinstance(payload, TextCompleted) and payload.text.strip():
                    summary = payload.text
                elif isinstance(payload, SessionEnded):
                    stop = payload.reason
                    iterations = payload.iterations
                    tokens = payload.total_tokens
        finally:
            await child.close()
        return DelegationOutcome(
            session_id=child_id,
            ok=stop == StopReason.COMPLETED.value,
            stop_reason=stop,
            summary=summary[:SUMMARY_LIMIT],
            iterations=iterations,
            tokens=tokens,
        )

    return delegate


def approval_handler_for(surface: Surface) -> ApprovalHandler | None:
    """Delegate approval to the surface, but only when the surface can actually ask."""
    if not surface.capabilities.approval:
        return None

    async def approve(request: ApprovalRequested) -> ApprovalOutcome:
        return await surface.approve(request)

    return approve


def clarify_handler_for(surface: Surface) -> ClarifyHandler | None:
    if not surface.capabilities.clarify:
        return None
    return surface.ask


@dataclass
class HttpSession:
    """One served session. `session_id` and `surface` are the `SessionService` contract."""

    session_id: str
    surface: ApiServerSurface
    runtime: Runtime
    task: asyncio.Task[None] | None = None


class SessionHub:
    """Multi-session serving over one harness (PLAN.md §9.3).

    One `AgentLoop` per session, because clarify/approval routing and `approved_always` are loop
    state; everything expensive (transport, catalog, stores) is shared. This is the composition
    root's implementation of `SessionService`, which keeps routing out of `surfaces/`.
    """

    def __init__(self, harness: Harness) -> None:
        self._harness = harness
        self._sessions: dict[str, HttpSession] = {}

    def get(self, session_id: str) -> HttpSession | None:
        return self._sessions.get(session_id)

    async def create(
        self, *, session_id: str | None = None, message: str | None = None
    ) -> HttpSession:
        if session_id is not None and session_id in self._sessions:
            raise ValueError(f"session {session_id} is already active")
        surface = ApiServerSurface()
        runtime = await self._harness.new_runtime(surface, session_id=session_id)
        handle = HttpSession(
            session_id=runtime.session_id, surface=surface, runtime=runtime
        )
        self._sessions[handle.session_id] = handle
        if message is not None:
            await self._start_turn(handle, message)
        return handle

    async def send(self, handle: ServiceSession, text: str) -> bool:
        if not isinstance(handle, HttpSession):
            raise TypeError("SessionHub only serves sessions it created")
        return await self._start_turn(handle, text)

    def interrupt(self, handle: ServiceSession) -> None:
        if not isinstance(handle, HttpSession):
            raise TypeError("SessionHub only serves sessions it created")
        handle.runtime.loop.interrupt(handle.session_id)

    async def last_seq(self, session_id: str) -> int:
        return await self._harness.store.last_seq(session_id)

    def read_events(
        self, session_id: str, *, after_seq: int = 0
    ) -> AsyncIterator[AgentEvent]:
        async def _read() -> AsyncIterator[AgentEvent]:
            async for event in self._harness.store.read(session_id, after_seq=after_seq):
                yield event

        return _read()

    async def close(self) -> None:
        for handle in tuple(self._sessions.values()):
            await self._close_handle(handle)
        self._sessions.clear()
        await self._harness.close()

    async def _close_handle(self, handle: HttpSession) -> None:
        task = handle.task
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await handle.runtime.close()

    async def _start_turn(self, handle: HttpSession, text: str) -> bool:
        if handle.task is not None and not handle.task.done():
            return False
        await handle.runtime.loop.send(handle.session_id, text)
        handle.surface.publish_turn(active=True)
        handle.task = asyncio.create_task(self._pump(handle))
        return True

    async def _pump(self, handle: HttpSession) -> None:
        try:
            async for event in handle.runtime.loop.run(handle.session_id):
                handle.surface.render(event)
        finally:
            handle.surface.publish_turn(active=False)


# ----------------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------------


@click.group()
@click.option(
    "--log-level",
    type=click.Choice(["debug", "info", "warning", "error"], case_sensitive=False),
    default="warning",
    show_default=True,
    help="Diagnostics go to stderr; user output goes to the surface.",
)
def main(log_level: str) -> None:
    """A local-first coding agent: one event loop, typed events, tools as data."""
    configure_logging(level=log_level)


@main.command()
@click.option("--config", "config_path", type=click.Path(path_type=Path), default=None)
@click.option("--profile", "profile_name", default=None, help="LLM profile from config.yaml.")
@click.option("--message", "-m", default=None, help="One prompt, then exit.")
@click.option("--session", "session_id", default=None, help="Resume an existing session id.")
@click.option("--no-plugins", is_flag=True, help="Ignore plugins.allow for this run.")
@click.option("--json", "output_json", is_flag=True, help="Emit one JSON event per line.")
@click.option("--cwd", "cwd", type=click.Path(path_type=Path), default=None)
def chat(
    config_path: Path | None,
    profile_name: str | None,
    message: str | None,
    session_id: str | None,
    no_plugins: bool,
    output_json: bool,
    cwd: Path | None,
) -> None:
    """Talk to the agent in the terminal."""
    try:
        code = asyncio.run(
            _chat(
                config_path=config_path,
                profile_name=profile_name,
                message=message,
                session_id=session_id,
                no_plugins=no_plugins,
                output_json=output_json,
                cwd=cwd or Path.cwd(),
            )
        )
    except KeyboardInterrupt:
        # Backstop: `_chat` converts Ctrl+C inside a turn; one arriving between awaits still has
        # to map to the documented code instead of a traceback (PLAN.md §5.7).
        code = EXIT_INTERRUPTED
    raise SystemExit(code)


async def _chat(
    *,
    config_path: Path | None,
    profile_name: str | None,
    message: str | None,
    session_id: str | None,
    no_plugins: bool,
    output_json: bool,
    cwd: Path,
) -> int:
    console = make_console()
    if output_json and message is None:
        click.echo("--json requires --message; the JSON surface is non-interactive", err=True)
        return EXIT_USAGE
    config_result = load_config(config_path)
    if isinstance(config_result, Err):
        console.print(f"[red]{config_result.error.render()}[/]")
        return EXIT_FAILURE

    built = await build(
        config_result.value,
        cwd=cwd,
        profile_name=profile_name,
        interactive=message is None,
        no_plugins=no_plugins,
        session_id=session_id,
        output_json=output_json or None,
    )
    if isinstance(built, Err):
        console.print(f"[red]{built.error.render()}[/]")
        return EXIT_FAILURE
    runtime = built.value

    try:
        if message is not None:
            await runtime.loop.send(runtime.session_id, message)
            return await _drain_or_interrupt(runtime, console)

        console.print("[dim]Type a message. `/exit` quits. Approval prompts answer y / n / a.[/]")
        while True:
            try:
                text = console.input("[bold]you[/] ").strip()
            except EOFError:
                console.print()
                return 0
            except KeyboardInterrupt:
                console.print()
                return EXIT_INTERRUPTED
            if not text:
                continue
            if text in {"/exit", "/quit", "exit", "quit"}:
                return 0
            await runtime.loop.send(runtime.session_id, text)
            code = await _drain_or_interrupt(runtime, console)
            if code != 0:
                return code
    finally:
        # Kill any background process tree a `process_manage` call left behind, then close SQLite
        # (Rule 9). `close()` is idempotent, so a double call is harmless.
        await runtime.close()


async def _drain_or_interrupt(runtime: Runtime, console: Console) -> int:
    """Render one turn; Ctrl+C becomes `INTERRUPTED(by="signal")` plus exit 130 (PLAN.md §5.7).

    The second drain matters: the loop persists the terminal events when it next runs, so aborting
    here would leave a session whose last event is a half-streamed delta.
    """
    try:
        await _drain(runtime)
    except KeyboardInterrupt:
        console.print()
        runtime.loop.interrupt(runtime.session_id, by="signal")
        await _drain(runtime)
        return EXIT_INTERRUPTED
    return 0


async def _drain(runtime: Runtime) -> None:
    async for event in runtime.loop.run(runtime.session_id):
        runtime.surface.render(event)


@main.command()
@click.option("--config", "config_path", type=click.Path(path_type=Path), default=None)
@click.option("--profile", "profile_name", default=None)
@click.option("--cwd", "cwd", type=click.Path(path_type=Path), default=None)
@click.option("--host", default="127.0.0.1", show_default=True)
@click.option("--port", default=8765, type=click.IntRange(1, 65535), show_default=True)
@click.option("--no-plugins", is_flag=True, help="Ignore plugins.allow for this run.")
def serve(
    config_path: Path | None,
    profile_name: str | None,
    cwd: Path | None,
    host: str,
    port: int,
    no_plugins: bool,
) -> None:
    """Serve sessions over HTTP and WebSocket. Localhost-only by default."""
    try:
        code = asyncio.run(
            _serve(
                config_path=config_path,
                profile_name=profile_name,
                cwd=cwd or Path.cwd(),
                host=host,
                port=port,
                no_plugins=no_plugins,
            )
        )
    except KeyboardInterrupt:
        code = EXIT_INTERRUPTED
    raise SystemExit(code)


async def _serve(
    *,
    config_path: Path | None,
    profile_name: str | None,
    cwd: Path,
    host: str,
    port: int,
    no_plugins: bool,
) -> int:
    import uvicorn  # local: `chat`, `doctor` and `tools` never pay for the server stack

    console = make_console()
    config_result = load_config(config_path)
    if isinstance(config_result, Err):
        console.print(f"[red]{config_result.error.render()}[/]")
        return EXIT_FAILURE
    built = await build_harness(
        config_result.value,
        cwd=cwd,
        profile_name=profile_name,
        no_plugins=no_plugins,
    )
    if isinstance(built, Err):
        console.print(f"[red]{built.error.render()}[/]")
        return EXIT_FAILURE

    hub = SessionHub(built.value)
    app = create_app(hub)
    if host not in {"127.0.0.1", "localhost", "::1"}:
        console.print(
            f"[yellow]warning: binding {escape(host)}; the API has no authentication[/]"
        )
    scheduler = Scheduler(
        store=built.value.store,
        fire=lambda job: fire_cron_job(built.value, job),
        clock=built.value.clock,
        logger=built.value.logger,
    )
    scheduler_task = asyncio.create_task(scheduler.run())
    console.print(f"[green]hermes serve[/] http://{escape(host)}:{port}")
    server = uvicorn.Server(
        uvicorn.Config(app, host=host, port=port, log_level="warning")
    )
    try:
        await server.serve()
    finally:
        scheduler_task.cancel()
        await asyncio.gather(scheduler_task, return_exceptions=True)
        await hub.close()
    return EXIT_OK


@main.command()
@click.option("--config", "config_path", type=click.Path(path_type=Path), default=None)
@click.option("--profile", "profile_name", default=None)
@click.option("--cwd", "cwd", type=click.Path(path_type=Path), default=None)
def doctor(config_path: Path | None, profile_name: str | None, cwd: Path | None) -> None:
    """Check configuration, tools, and the environment without calling a model."""
    raise SystemExit(_doctor(config_path, profile_name, cwd or Path.cwd()))


def _doctor(config_path: Path | None, profile_name: str | None, cwd: Path) -> int:
    console = make_console()
    table = Table(title="hermes doctor", show_header=True, header_style="bold")
    table.add_column("check")
    table.add_column("result")
    problems = 0

    config_result = load_config(config_path)
    if isinstance(config_result, Err):
        table.add_row("config", f"[red]{config_result.error.render()}[/]")
        console.print(table)
        return EXIT_FAILURE
    config = config_result.value
    table.add_row("config", "[green]ok[/]")

    chosen = config.llm.profiles.get(profile_name or config.llm.default_profile)
    if chosen is None:
        table.add_row("profile", f"[red]unknown: {profile_name}[/]")
        console.print(table)
        return EXIT_FAILURE

    transport_result = make_transport(chosen)
    caps = None
    if isinstance(transport_result, Err):
        table.add_row("transport", f"[yellow]{transport_result.error.message}[/]")
        problems += 1
    else:
        caps = transport_result.value.capabilities
        table.add_row(
            "transport",
            f"[green]{chosen.transport}[/] | context "
            f"{effective_context(chosen, caps)} | max output "
            f"{effective_max_output(chosen, caps)}",
        )

    profile_problems = [] if caps is None else validate_profile(chosen, caps)
    for problem in profile_problems:
        table.add_row("profile", f"[red]{problem.render()}[/]")
        problems += 1
    if caps is not None and not profile_problems:
        table.add_row("profile", f"[green]{chosen.model}[/]")

    if chosen.api_key_env is not None:
        key = api_key_for(chosen)
        if isinstance(key, Ok):
            table.add_row("api key", f"[green]set[/] ({escape(chosen.api_key_env)})")
        else:
            table.add_row(
                "api key",
                f"[yellow]{escape(key.error.message)}[/] "
                f"| fix: add {escape(chosen.api_key_env)}=... to .env",
            )

    catalog_result = discover_catalog(config)
    if isinstance(catalog_result, Err):
        table.add_row("tools", f"[red]{escape(catalog_result.error.render())}[/]")
        problems += 1
    else:
        catalog = catalog_result.value
        available = catalog.available()
        names = ", ".join(entry.spec.name for entry in available) or "(none)"
        table.add_row("tools", f"[green]{len(available)}[/] available: {escape(names)}")
        for entry in available:
            if entry.source != "plugin":
                continue
            table.add_row(
                "plugin",
                f"[green]{escape(entry.spec.name)}[/] | {escape(entry.origin or '?')} "
                f"| spec {escape(entry.spec.fingerprint())}",
            )
        for catalog_problem in catalog.problems():
            if catalog_problem.code.startswith("plugin"):
                table.add_row("plugin", f"[yellow]{escape(catalog_problem.render())}[/]")

    backend = config.tools.terminal.backend
    if backend == "local":
        problems += _doctor_local_shell(config, table)
    else:
        problems += _doctor_remote_client(config, table)
    _doctor_code_policy(config, table)

    page = _console_code_page()
    if page is None:
        table.add_row("code page", "[dim]no console attached[/]")
    else:
        note = "" if page == 65001 else " | child output is decoded as UTF-8"
        table.add_row("code page", f"{page}{note}")

    long_paths = _long_paths_enabled()
    if long_paths is None:
        table.add_row("long paths", "[dim]unknown[/]")
    elif long_paths:
        table.add_row("long paths", "[green]enabled[/]")
    else:
        table.add_row(
            "long paths",
            "[yellow]disabled[/] | paths at 260 characters are refused with path_too_long",
        )

    rg = shutil.which("rg")
    if rg is None:
        table.add_row(
            "ripgrep",
            "[yellow]missing[/] | fix: winget install --id BurntSushi.ripgrep.MSVC -e "
            "| search_files falls back to Python",
        )
    else:
        version = _binary_version(Path(rg))
        table.add_row(
            "ripgrep", f"[green]{escape(rg)}[/]" + (f" | {escape(version)}" if version else "")
        )

    for optional in ("ssh", "docker"):
        found = shutil.which(optional)
        detail = f"[green]{escape(found)}[/]" if found else "[dim]absent (optional backend)[/]"
        table.add_row(optional, detail)

    db_text, db_status = _database_status(config.session.db_path)
    colour = {"ok": "green", "warn": "yellow", "error": "red"}[db_status]
    table.add_row("database", f"[{colour}]{escape(db_text)}[/]")
    if db_status == "error":
        problems += 1

    counter = build_counter(chosen.tokenizer, hf_model=chosen.hf_model)
    tokenizer = (
        chosen.tokenizer
        if counter.name == chosen.tokenizer
        else f"{chosen.tokenizer} -> {counter.name}"
    )
    table.add_row("tokenizer", f"[green]{escape(tokenizer)}[/]")
    table.add_row("preset", escape(config.agent.preset))
    plugin_dirs = ", ".join(str(path) for path in config.plugins.dirs) or "(none)"
    table.add_row(
        "plugins",
        f"allow {len(config.plugins.allow)} | dirs: {escape(plugin_dirs)}",
    )

    sandbox = RootedPathPolicy(project_root(cwd))
    root_problems = policy_problems(sandbox, writable=True)
    for problem in root_problems:
        table.add_row("project root", f"[red]{problem.render()}[/]")
        problems += 1
    if not root_problems:
        table.add_row("project root", f"[green]{sandbox.root}[/]")

    table.add_row("python", f"{platform.python_version()} ({sys.executable})")
    table.add_row("platform", f"{platform.system()} {platform.release()}")

    console.print(table)
    return EXIT_OK if problems == 0 else EXIT_FAILURE


LONG_PATHS_KEY = r"SYSTEM\CurrentControlSet\Control\FileSystem"


def _shell_path(config: Config) -> Path | None:
    """Resolve `tools.shell` the same way the terminal backend will, so doctor cannot lie."""
    choice = config.tools.shell
    name = ("powershell" if os.name == "nt" else "bash") if choice == "auto" else choice
    found = shutil.which(name)
    return Path(found) if found else None


def _doctor_local_shell(config: Config, table: Table) -> int:
    """Report the local shell, returning 1 when it is missing."""
    shell = _shell_path(config)
    if shell is None:
        table.add_row(
            "shell",
            f"[red]{escape(config.tools.shell)} not found on PATH[/] "
            "| fix: install PowerShell 5.1 (powershell.exe is in System32 on Windows)",
        )
        return 1
    version = probe_shell_version(shell) if os.name == "nt" else None
    detail = f"[green]{escape(str(shell))}[/]"
    table.add_row("shell", detail + (f" | {escape(version)}" if version else ""))
    return 0


def _doctor_remote_client(config: Config, table: Table) -> int:
    """Report the configured SSH/Docker client, returning 1 when it is missing.

    Doctor asks the same question the tool's factory asks, so `hermes doctor` cannot say "ready"
    while every `terminal` call fails with `unavailable`.
    """
    client = "ssh" if config.tools.terminal.backend == "ssh" else "docker"
    label = backend_label(config.tools)
    found = shutil.which(client)
    if found is None:
        fix = (
            "install the OpenSSH client"
            if client == "ssh"
            else "install Docker Desktop, or set tools.terminal.backend: local"
        )
        table.add_row("terminal", f"[red]{escape(label)} | {client} not found[/] | fix: {fix}")
        return 1
    table.add_row("terminal", f"[green]{escape(label)}[/] | {escape(found)}")
    return 0


def _doctor_code_policy(config: Config, table: Table) -> None:
    """Report the `execute_code` policy; the subprocess runner is not a sandbox, say so."""
    selection = config.tools.code
    label = code_label(config.tools)
    if selection.backend == "subprocess":
        table.add_row(
            "code",
            "[yellow]subprocess[/] | defence in depth, not a sandbox "
            "| set tools.code.backend: docker for a real boundary",
        )
        return
    found = shutil.which("docker")
    if found is None:
        table.add_row(
            "code",
            f"[yellow]{escape(label)} | docker not found[/] "
            "| fix: install Docker Desktop, or set tools.code.backend: subprocess",
        )
        return
    table.add_row("code", f"[green]{escape(label)}[/] | {escape(found)}")


def _console_code_page() -> int | None:
    if os.name != "nt":
        return None
    windll = getattr(ctypes, "windll", None)
    if windll is None:
        return None
    try:
        return int(windll.kernel32.GetConsoleOutputCP())
    except (AttributeError, OSError):
        return None


def _long_paths_enabled() -> bool | None:
    if os.name != "nt":
        return None
    import winreg  # local: Windows-only module; its stub is empty on other platforms

    # `vars()` keeps the Windows-only members out of mypy's platform checks: typeshed exposes
    # them only when type-checking on Windows, and CI type-checks the same source on Linux too.
    registry = vars(winreg)
    try:
        open_key = registry["OpenKey"]
        machine = registry["HKEY_LOCAL_MACHINE"]
        query = registry["QueryValueEx"]
        with open_key(machine, LONG_PATHS_KEY) as key:
            value, _ = query(key, "LongPathsEnabled")
    except (KeyError, OSError):
        return None
    return bool(value)


def _binary_version(binary: Path) -> str | None:
    try:
        completed = subprocess.run(
            [str(binary), "--version"],
            capture_output=True,
            timeout=10.0,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    first = completed.stdout.decode("utf-8", errors="replace").strip().splitlines()
    return first[0] if first else None


def _database_status(db_path: Path) -> tuple[str, str]:
    """`(text, status)` where status is `ok`, `warn`, or `error`; never creates the file."""
    target = db_path.expanduser()
    parent = target.parent
    if not parent.exists():
        return (f"will be created at {target} on first run", "warn")
    if not os.access(parent, os.W_OK):
        return (f"{parent} is not writable | fix: choose session.db_path", "error")
    return (f"writable: {target}", "ok")


@main.command()
@click.option(
    "--path",
    "target",
    type=click.Path(path_type=Path),
    default=Path("config.yaml"),
    show_default=True,
)
@click.option("--force", is_flag=True, help="Overwrite an existing file.")
def init(target: Path, force: bool) -> None:
    """Write a starter config.yaml (the documented interface)."""
    console = make_console()
    if target.exists() and not force:
        console.print(f"[yellow]{target} already exists; pass --force to overwrite[/]")
        raise SystemExit(1)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(DEFAULT_CONFIG_YAML, encoding="utf-8")
    console.print(f"[green]wrote {target}[/]")
    console.print(f"[dim]default config path when none is found: {DEFAULT_CONFIG_PATH}[/]")


@main.command()
@click.option("--config", "config_path", type=click.Path(path_type=Path), default=None)
@click.option("--schema", "schema_for", default=None, help="Print one tool's JSON Schema and exit.")
@click.option("--json", "output_json", is_flag=True, help="Emit the catalogue as JSON.")
@click.option("--no-plugins", is_flag=True, help="Ignore plugins.allow for this run.")
def tools(
    config_path: Path | None, schema_for: str | None, output_json: bool, no_plugins: bool
) -> None:
    """List the tools the model can see, with approval kind and availability."""
    raise SystemExit(_tools(config_path, schema_for, output_json, no_plugins))


def _tools(
    config_path: Path | None, schema_for: str | None, output_json: bool, no_plugins: bool
) -> int:
    console = make_console()
    config_result = load_config(config_path)
    if isinstance(config_result, Err):
        console.print(f"[red]{escape(config_result.error.render())}[/]")
        return EXIT_FAILURE

    catalog_result = discover_catalog(config_result.value, no_plugins=no_plugins)
    if isinstance(catalog_result, Err):
        console.print(f"[red]{escape(catalog_result.error.render())}[/]")
        return EXIT_FAILURE
    catalog = catalog_result.value

    if schema_for is not None:
        if catalog.get(schema_for) is None:
            console.print(
                f"[red]unknown tool: {escape(schema_for)}[/] "
                f"| known: {escape(', '.join(sorted(catalog.names())))}"
            )
            return EXIT_FAILURE
        schemas = catalog.specs([schema_for], detail="full")
        console.print_json(json.dumps(schemas[0].to_dict(), ensure_ascii=False))
        return EXIT_OK

    entries = catalog.available()
    if output_json:
        payload = [
            {
                "name": entry.spec.name,
                "approval": entry.spec.approval.value,
                "available": entry.availability.ok,
                "reason": entry.availability.reason,
                "tags": sorted(entry.spec.tags),
                "spec_version": entry.spec.spec_version,
                "summary": entry.spec.summary,
            }
            for entry in entries
        ]
        console.print_json(json.dumps(payload, ensure_ascii=False))
        return EXIT_OK

    table = Table(title="hermes tools", show_header=True, header_style="bold")
    table.add_column("tool")
    table.add_column("approval")
    table.add_column("tags")
    table.add_column("summary")
    for entry in entries:
        table.add_row(
            escape(entry.spec.name),
            escape(entry.spec.approval.value),
            escape(", ".join(sorted(entry.spec.tags))),
            escape(entry.spec.summary),
        )
    console.print(table)

    for name in sorted(catalog.names()):
        unavailable_entry = catalog.get(name)
        if unavailable_entry is None or unavailable_entry.availability.ok:
            continue
        reason = unavailable_entry.availability.reason or "unavailable"
        console.print(f"[yellow]{escape(name)}: {escape(reason)}[/]")
    return EXIT_OK


@main.group()
def sessions() -> None:
    """Inspect, show, and replay recorded sessions."""


@sessions.command("list")
@click.option("--config", "config_path", type=click.Path(path_type=Path), default=None)
@click.option("--limit", type=int, default=20, show_default=True, help="Rows to show.")
def sessions_list(config_path: Path | None, limit: int) -> None:
    """Newest sessions first, with message and event counts."""
    raise SystemExit(
        _with_store(config_path, lambda store, console: _list_sessions(store, console, limit))
    )


@sessions.command("show")
@click.argument("session_id")
@click.option("--config", "config_path", type=click.Path(path_type=Path), default=None)
def sessions_show(config_path: Path | None, session_id: str) -> None:
    """Print one session's metadata and message transcript."""
    raise SystemExit(
        _with_store(config_path, lambda store, console: _show_session(store, console, session_id))
    )


@sessions.command("replay")
@click.argument("session_id")
@click.option("--config", "config_path", type=click.Path(path_type=Path), default=None)
@click.option(
    "--format",
    "fmt",
    type=click.Choice(["json", "text"]),
    default="json",
    show_default=True,
    help="json emits one event per line, byte-comparable with an event snapshot.",
)
def sessions_replay(config_path: Path | None, session_id: str, fmt: str) -> None:
    """Re-emit a recorded session's events, without calling a model."""
    raise SystemExit(
        _with_store(
            config_path, lambda store, console: _replay_session(store, console, session_id, fmt)
        )
    )


def _with_store(
    config_path: Path | None,
    work: Callable[[SqliteSessionStore, Console], Awaitable[int]],
) -> int:
    """Open the session database for a read-only command and always close it (Rule 9)."""
    console = make_console()
    config_result = load_config(config_path)
    if isinstance(config_result, Err):
        console.print(f"[red]{escape(config_result.error.render())}[/]")
        return EXIT_FAILURE
    db_path = config_result.value.session.db_path.expanduser()

    async def run() -> int:
        store = SqliteSessionStore(db_path, clock=SystemClock())
        try:
            await store.start()
        except SessionStoreError as exc:
            console.print(f"[red]cannot open {escape(str(db_path))}: {escape(str(exc))}[/]")
            return EXIT_FAILURE
        try:
            return await work(store, console)
        finally:
            await store.close()

    return asyncio.run(run())


async def _list_sessions(store: SqliteSessionStore, console: Console, limit: int) -> int:
    summaries = await store.list_sessions(limit=limit)
    if not summaries:
        console.print("[dim]no sessions recorded yet[/]")
        return EXIT_OK
    # Five columns, no cwd: an 80-column console must still show a full session id, and `show`
    # prints the working directory for the session you picked. Short headers keep it inside 80.
    table = Table(title="hermes sessions", show_header=True, header_style="bold",
                  box=box.SIMPLE_HEAD)
    table.add_column("session", no_wrap=True)
    table.add_column("created", no_wrap=True)
    table.add_column("model", no_wrap=True)
    table.add_column("msgs", justify="right")
    table.add_column("events", justify="right")
    for summary in summaries:
        meta = summary.meta
        table.add_row(
            escape(meta.session_id),
            meta.created_at.strftime("%Y-%m-%d %H:%M"),
            escape(meta.model),
            str(summary.message_count),
            str(summary.event_count),
        )
    console.print(table)
    return EXIT_OK


async def _show_session(store: SqliteSessionStore, console: Console, session_id: str) -> int:
    meta = await store.get(session_id)
    if meta is None:
        console.print(f"[red]unknown session: {escape(session_id)}[/]")
        return EXIT_FAILURE
    console.print(
        f"[bold]{escape(meta.session_id)}[/] "
        f"[dim]{escape(meta.model)} | {meta.created_at.isoformat()} | {escape(meta.cwd)}[/]"
    )
    if meta.parent_session_id is not None:
        console.print(f"[dim]parent: {escape(meta.parent_session_id)}[/]")

    messages = await store.messages(session_id)
    if not messages:
        console.print("[dim]no messages[/]")
    for message in messages:
        console.print(f"[cyan]{message.role.value}[/] {escape(_message_excerpt(message))}")
    return EXIT_OK


async def _replay_session(
    store: SqliteSessionStore, console: Console, session_id: str, fmt: str
) -> int:
    if not await store.exists(session_id):
        console.print(f"[red]unknown session: {escape(session_id)}[/]")
        return EXIT_FAILURE
    async for event in store.read(session_id):
        if fmt == "json":
            # No rich here: `--format json` has to be byte-comparable with an event snapshot.
            click.echo(event.to_json())
            continue
        line = event_line(event, show_reasoning=True)
        if line is not None:
            console.print(line)
    return EXIT_OK


def _message_excerpt(message: Message) -> str:
    parts = [message.text()]
    calls = message.tool_calls()
    if calls:
        parts.append("-> " + ", ".join(call.name for call in calls))
    text = " ".join(part for part in parts if part).replace("\n", " ")
    return text[:200] + ("..." if len(text) > 200 else "")


if __name__ == "__main__":
    main()

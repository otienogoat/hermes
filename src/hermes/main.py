"""Composition root: the only place where objects are wired together.

Nothing here decides agent behaviour; it reads configuration, constructs collaborators, and hands
them to `AgentLoop`. That is why `hermes doctor` and `hermes chat` cannot disagree about how the
system is assembled (AGENTS.md Rule 7).
"""

from __future__ import annotations

import asyncio
import platform
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import click
from rich.console import Console
from rich.table import Table

from hermes.agent.approval import ApprovalOutcome, ApprovalPolicy
from hermes.agent.loop import AgentLoop, ApprovalHandler, ClarifyHandler
from hermes.agent.stop import Budget
from hermes.config.defaults import DEFAULT_CONFIG_PATH, DEFAULT_CONFIG_YAML
from hermes.config.loader import api_key_for, environment, load_config
from hermes.config.models import Config, LLMProfile
from hermes.context.manager import ContextManager
from hermes.context.prompt import SystemPromptBuilder
from hermes.core import ids
from hermes.core.clock import Clock, SystemClock
from hermes.core.errors import BuildProblem
from hermes.core.events import ApprovalRequested
from hermes.core.logging import Logger, configure_logging, get_logger
from hermes.core.result import Err, Ok, Result
from hermes.llm.fake import FakeTransport
from hermes.llm.limits import effective_context, effective_max_output, validate_profile
from hermes.llm.retry import RetryPolicy
from hermes.llm.tokens import build_counter
from hermes.llm.transport import Transport
from hermes.session.store import InMemoryEventLog, InMemorySessionStore
from hermes.surfaces.cli.surface import CliSurface
from hermes.tools.catalog import SystemProbe, ToolCatalog
from hermes.tools.resolver import ToolsetResolver
from hermes.tools.sandbox import RootedPathPolicy, policy_problems
from hermes.tools.spec import SchemaDetail

FAKE_REPLY = "(fake transport) The offline event pipeline is connected; no model call was made."


def project_root(cwd: Path) -> Path:
    """Resolve the project root outside the event loop: `Path.resolve` touches the filesystem."""
    return cwd.expanduser().resolve()


@dataclass(frozen=True, slots=True)
class Runtime:
    loop: AgentLoop
    surface: CliSurface
    config: Config
    profile: LLMProfile
    context_window: int
    session_id: str


def make_transport(profile: LLMProfile) -> Result[Transport, BuildProblem]:
    """Build the transport for a profile.

    M1 ships the fake transport only, on purpose: the event model is reviewable without a network
    call. Every other transport fails here with an explicit code instead of silently degrading.
    """
    match profile.transport:
        case "fake":
            return Ok(FakeTransport((), default_text=FAKE_REPLY))
        case _:
            return Err(
                BuildProblem(
                    code="transport_not_implemented",
                    message=(
                        f"the {profile.transport!r} transport is not built yet; M1 ships the fake "
                        "transport so the event pipeline can be reviewed first"
                    ),
                    hint="run `hermes chat --profile fake`, or wait for the transport commit",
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
) -> Result[Runtime, BuildProblem]:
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

    transport_result = make_transport(chosen)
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

    catalog_result = ToolCatalog.discover(
        SystemProbe(environment()),
        plugin_allowlist=() if no_plugins else config.plugins.allow,
        no_plugins=no_plugins or config.plugins.no_plugins,
        plugin_dirs=config.plugins.dirs,
    )
    if isinstance(catalog_result, Err):
        return Err(
            BuildProblem(
                code="tool_catalog_invalid",
                message=catalog_result.error.render(),
                hint="a builtin tool spec is malformed; this is a bug, not a config error",
            )
        )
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
    counter = build_counter(chosen.tokenizer)
    window = effective_context(chosen, transport.capabilities)
    detail: SchemaDetail = "full" if window >= 16_000 else "summary"
    context = ContextManager(
        catalog=catalog,
        resolver=ToolsetResolver(catalog, counter, schema_share=0.2, detail=detail),
        counter=counter,
        prompt=SystemPromptBuilder(),
        profile=chosen,
        context_window=window,
        cwd=root,
        config=config.agent,
        clock=clock,
        shell=config.tools.shell,
    )

    surface = CliSurface(
        show_reasoning=config.surface.show_reasoning,
        interactive=interactive,
    )
    logger: Logger = get_logger("agent")
    loop = AgentLoop(
        transport=transport,
        profile=chosen,
        catalog=catalog,
        context=context,
        sessions=InMemorySessionStore(),
        events=InMemoryEventLog(clock=clock),
        approval=ApprovalPolicy(default="ask" if interactive else "deny"),
        budget=Budget.from_config(config.agent),
        clock=clock,
        logger=logger,
        config=config.agent,
        tool_config=config.tools,
        sandbox=sandbox,
        retry_policy=RetryPolicy(
            max_attempts=config.llm.retry.max_attempts,
            base_delay_s=config.llm.retry.base_delay_s,
            max_delay_s=config.llm.retry.max_delay_s,
            jitter=config.llm.retry.jitter,
        ),
        context_window=window,
        surface_name=surface.name,
        config_hash=config.config_hash(),
        approval_handler=approval_handler_for(surface),
        clarify_handler=clarify_handler_for(surface),
    )

    return Ok(
        Runtime(
            loop=loop,
            surface=surface,
            config=config,
            profile=chosen,
            context_window=window,
            session_id=session_id or ids.new_session_id(),
        )
    )


def approval_handler_for(surface: CliSurface) -> ApprovalHandler | None:
    """Delegate approval to the surface, but only when the surface can actually ask."""
    if not surface.interactive:
        return None

    async def approve(request: ApprovalRequested) -> ApprovalOutcome:
        return await surface.approve(request)

    return approve


def clarify_handler_for(surface: CliSurface) -> ClarifyHandler | None:
    if not surface.interactive:
        return None
    return surface.ask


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
@click.option("--cwd", "cwd", type=click.Path(path_type=Path), default=None)
def chat(
    config_path: Path | None,
    profile_name: str | None,
    message: str | None,
    session_id: str | None,
    no_plugins: bool,
    cwd: Path | None,
) -> None:
    """Talk to the agent in the terminal."""
    code = asyncio.run(
        _chat(
            config_path=config_path,
            profile_name=profile_name,
            message=message,
            session_id=session_id,
            no_plugins=no_plugins,
            cwd=cwd or Path.cwd(),
        )
    )
    raise SystemExit(code)


async def _chat(
    *,
    config_path: Path | None,
    profile_name: str | None,
    message: str | None,
    session_id: str | None,
    no_plugins: bool,
    cwd: Path,
) -> int:
    console = Console()
    config_result = load_config(config_path)
    if isinstance(config_result, Err):
        console.print(f"[red]{config_result.error.render()}[/]")
        return 2

    built = await build(
        config_result.value,
        cwd=cwd,
        profile_name=profile_name,
        interactive=message is None,
        no_plugins=no_plugins,
        session_id=session_id,
    )
    if isinstance(built, Err):
        console.print(f"[red]{built.error.render()}[/]")
        return 2
    runtime = built.value

    if message is not None:
        await runtime.loop.send(runtime.session_id, message)
        await _drain(runtime)
        return 0

    console.print("[dim]Type a message. `/exit` quits. Approval prompts answer y / n / a.[/]")
    while True:
        try:
            text = console.input("[bold]you[/] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print()
            return 0
        if not text:
            continue
        if text in {"/exit", "/quit", "exit", "quit"}:
            return 0
        await runtime.loop.send(runtime.session_id, text)
        try:
            await _drain(runtime)
        except KeyboardInterrupt:
            runtime.loop.interrupt(runtime.session_id)
            console.print("[yellow]interrupted[/]")


async def _drain(runtime: Runtime) -> None:
    async for event in runtime.loop.run(runtime.session_id):
        runtime.surface.render(event)


@main.command()
@click.option("--config", "config_path", type=click.Path(path_type=Path), default=None)
@click.option("--profile", "profile_name", default=None)
@click.option("--cwd", "cwd", type=click.Path(path_type=Path), default=None)
def doctor(config_path: Path | None, profile_name: str | None, cwd: Path | None) -> None:
    """Check configuration, tools, and the environment without calling a model."""
    raise SystemExit(_doctor(config_path, profile_name, cwd or Path.cwd()))


def _doctor(config_path: Path | None, profile_name: str | None, cwd: Path) -> int:
    console = Console()
    table = Table(title="hermes doctor", show_header=True, header_style="bold")
    table.add_column("check")
    table.add_column("result")
    problems = 0

    config_result = load_config(config_path)
    if isinstance(config_result, Err):
        table.add_row("config", f"[red]{config_result.error.render()}[/]")
        console.print(table)
        return 1
    config = config_result.value
    table.add_row("config", "[green]ok[/]")

    chosen = config.llm.profiles.get(profile_name or config.llm.default_profile)
    if chosen is None:
        table.add_row("profile", f"[red]unknown: {profile_name}[/]")
        console.print(table)
        return 1

    transport_result = make_transport(chosen)
    caps = None
    if isinstance(transport_result, Err):
        table.add_row("transport", f"[yellow]{transport_result.error.message}[/]")
        problems += 1
    else:
        caps = transport_result.value.capabilities
        table.add_row(
            "transport",
            f"[green]{chosen.transport}[/] · context "
            f"{effective_context(chosen, caps)} · max output "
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
        table.add_row(
            "api key",
            "[green]set[/]" if isinstance(key, Ok) else f"[yellow]{key.error.message}[/]",
        )

    catalog_result = ToolCatalog.discover(
        SystemProbe(environment()),
        plugin_allowlist=config.plugins.allow,
        no_plugins=config.plugins.no_plugins,
        plugin_dirs=config.plugins.dirs,
    )
    if isinstance(catalog_result, Err):
        table.add_row("tools", f"[red]{catalog_result.error.render()}[/]")
        problems += 1
    else:
        available = catalog_result.value.available()
        names = ", ".join(entry.spec.name for entry in available) or "(none)"
        table.add_row("tools", f"[green]{len(available)}[/] available: {names}")

    table.add_row(
        "ripgrep",
        "found" if shutil.which("rg") else "missing (winget install BurntSushi.ripgrep.MSVC)",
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
    return 0 if problems == 0 else 1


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
    console = Console()
    if target.exists() and not force:
        console.print(f"[yellow]{target} already exists; pass --force to overwrite[/]")
        raise SystemExit(1)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(DEFAULT_CONFIG_YAML, encoding="utf-8")
    console.print(f"[green]wrote {target}[/]")
    console.print(f"[dim]default config path when none is found: {DEFAULT_CONFIG_PATH}[/]")


if __name__ == "__main__":
    main()

"""Terminal surface built on `rich`.

Every event type has exactly one rendering case, or falls through to the documented default that
prints `AgentEvent.describe()`. That default is why a new payload is visible before its bespoke
rendering lands (AGENTS.md definition of done, item 4).

Markers are ASCII on purpose: the audited console code page is 437, so `OK`, `ERR` and `->` are
always legible where `✓` and `→` are not (AGENTS.md §3).
"""

from __future__ import annotations

from collections.abc import AsyncIterator

from rich.console import Console
from rich.markup import escape
from rich.text import Text

from hermes.agent.approval import ApprovalOutcome
from hermes.core.events import (
    AgentEvent,
    ApprovalRequested,
    ContextCompacted,
    ContextOverflow,
    Error,
    Interrupted,
    ReasoningDelta,
    SessionEnded,
    SessionStarted,
    TextCompleted,
    TextDelta,
    ToolCallReady,
    ToolDenied,
    ToolFailed,
    ToolProgress,
    ToolResult,
    ToolStarted,
    Usage,
)
from hermes.surfaces.base import (
    ClarifyAnswer,
    ClarifyRequest,
    Inbound,
    Surface,
    SurfaceCapabilities,
)
from hermes.surfaces.cli.console import make_console

MAX_ARGUMENT_PREVIEW = 120


def event_line(event: AgentEvent, *, show_reasoning: bool = False) -> str | None:
    """Return one line to print for an event, or `None` when it has no visible output."""
    payload = event.payload
    match payload:
        case TextDelta():
            return escape(payload.text)
        case TextCompleted():
            return None
        case ReasoningDelta():
            return f"[dim].. {escape(payload.text)}[/]" if show_reasoning else None
        case SessionStarted():
            return f"[bold]hermes[/] {escape(payload.model)} [dim]in {escape(payload.cwd)}[/]"
        case SessionEnded():
            seconds = payload.duration_ms / 1000
            return (
                f"[dim]done: {payload.reason} | {payload.iterations} turn(s) | "
                f"{payload.total_tokens} tokens | {seconds:.1f}s[/]"
            )
        case ToolCallReady():
            preview = escape(payload.raw_arguments[:MAX_ARGUMENT_PREVIEW])
            line = f"[cyan]-> {escape(payload.name)}[/] [dim]{preview}[/]"
            if payload.parse_error is not None:
                return f"{line} [red]({escape(payload.parse_error)})[/]"
            return line
        case ToolStarted():
            preview = escape(payload.arguments_preview)
            return f"[cyan]running {escape(payload.name)}[/] [dim]{preview}[/]"
        case ToolProgress():
            percent = "" if payload.fraction is None else f" {payload.fraction * 100:.0f}%"
            return f"[dim]{escape(payload.message)}{percent}[/]"
        case ToolResult():
            suffix = " (truncated)" if payload.truncated else ""
            return (
                f"[green]OK[/] [bold]{escape(payload.name)}[/] "
                f"[dim]{payload.duration_ms}ms{suffix}[/]"
            )
        case ToolFailed():
            return (
                f"[red]ERR {escape(payload.name)}[/] "
                f"[dim]{escape(payload.error_code)}: {escape(payload.message)}[/]"
            )
        case ToolDenied():
            return (
                f"[yellow]SKIP {escape(payload.name)}[/] "
                f"[dim]denied: {escape(payload.reason)}[/]"
            )
        case Usage():
            cost = f" | ${payload.cost_usd:.4f}" if payload.cost_usd is not None else ""
            return (
                f"[dim]tokens: {payload.prompt_tokens} in / "
                f"{payload.completion_tokens} out{cost}[/]"
            )
        case ContextCompacted():
            return (
                f"[magenta]compacted[/] [dim]{payload.messages_before} -> "
                f"{payload.messages_after} messages, {payload.tokens_before} -> "
                f"{payload.tokens_after} tokens[/]"
            )
        case ContextOverflow():
            return (
                f"[magenta]context overflow[/] [dim]{payload.requested_tokens} of "
                f"{payload.budget_tokens} tokens; action: {payload.action}[/]"
            )
        case Interrupted():
            return f"[yellow]interrupted[/] [dim]by {payload.by} during {payload.phase}[/]"
        case Error():
            return f"[red]error[/] [dim]{escape(payload.code)}: {escape(payload.message)}[/]"
        case _:
            return f"[dim]{escape(event.describe())}[/]"


class CliSurface(Surface):
    """Renders to a terminal.

    Non-interactive mode declares clarify/approval unavailable, as §9.1 S3 requires.
    """

    name = "cli"

    def __init__(
        self,
        console: Console | None = None,
        *,
        show_reasoning: bool = False,
        interactive: bool = True,
        output_json: bool = False,
    ) -> None:
        self._console = console or make_console()
        self._show_reasoning = show_reasoning
        self._output_json = output_json
        self._capabilities = SurfaceCapabilities(
            interactive=interactive,
            clarify=interactive,
            approval=interactive,
            # `--json` is a machine surface: the streaming and markdown flags describe what the
            # human renderer can do, and JSONL neither streams nor renders markdown.
            streaming=not output_json,
            rich_markdown=not output_json,
        )
        self._mid_line = False

    @property
    def console(self) -> Console:
        return self._console

    @property
    def capabilities(self) -> SurfaceCapabilities:
        return self._capabilities

    async def start(self, session_id: str) -> None:
        """Nothing to attach: the REPL owns the input loop and the console is already open."""
        del session_id

    async def close(self) -> None:
        """Nothing to release: the console is the process's, not the surface's."""

    def render(self, event: AgentEvent) -> None:
        if self._output_json:
            # One event per line and nothing else: `--json` is a machine surface, so it bypasses
            # rich's markup and soft wrapping entirely (PLAN.md §9.4).
            stream = self._console.file
            stream.write(event.to_json() + "\n")
            stream.flush()
            return
        line = event_line(event, show_reasoning=self._show_reasoning)
        if line is None:
            return
        if isinstance(event.payload, TextDelta):
            self._console.print(Text(line), end="", soft_wrap=True)
            self._mid_line = True
            return
        self._finish_line()
        self._console.print(Text.from_markup(line))

    def events(self) -> AsyncIterator[Inbound]:
        """The CLI's inbound loop is the command's REPL, not this method (M6 decision 1).

        An empty async iterator keeps the contract honest: nothing drives a terminal surface
        through `events()`, and pretending otherwise would add a queue no one reads.
        """
        empty: tuple[Inbound, ...] = ()

        async def _nothing() -> AsyncIterator[Inbound]:
            for item in empty:
                yield item

        return _nothing()

    async def request_approval(self, request: ApprovalRequested) -> ApprovalOutcome:
        if not self._capabilities.approval:
            return ApprovalOutcome.DENIED
        self._finish_line()
        self._console.print(f"[bold]approve[/] {escape(request.name)}? {escape(request.reason)}")
        self._console.print(f"[dim]{escape(request.preview)}[/]")
        answer = self._console.input("[bold]y[/]es / [bold]n[/]o / [bold]a[/]lways > ").strip()
        lowered = answer.lower()
        if lowered in {"y", "yes"}:
            return ApprovalOutcome.APPROVED
        if lowered in {"a", "always"}:
            return ApprovalOutcome.APPROVED_ALWAYS
        return ApprovalOutcome.DENIED

    async def request_clarify(self, request: ClarifyRequest) -> ClarifyAnswer:
        if not self._capabilities.clarify:
            return ClarifyAnswer(answered=False, source="cli")
        self._finish_line()
        self._console.print(f"[bold]?[/] {escape(request.question)}")
        for index, option in enumerate(request.options, start=1):
            self._console.print(f"  {index}. {escape(option)}")
        raw = self._console.input("[bold]>[/] ").strip()
        if not raw:
            return ClarifyAnswer(answered=False, source="cli")
        if raw.isdigit():
            position = int(raw)
            if 1 <= position <= len(request.options):
                chosen = request.options[position - 1]
                return ClarifyAnswer(answered=True, text=chosen, source="cli")
        return ClarifyAnswer(answered=True, text=raw, source="cli")

    def _finish_line(self) -> None:
        if self._mid_line:
            self._console.print()
            self._mid_line = False

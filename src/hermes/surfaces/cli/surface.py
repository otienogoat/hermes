"""Terminal surface built on `rich`.

Every event type has exactly one rendering case, or falls through to the documented default that
prints `AgentEvent.describe()`. That default is why a new payload is visible before its bespoke
rendering lands (AGENTS.md definition of done, item 4).

Markers are ASCII on purpose: the audited console code page is 437, so `OK`, `ERR` and `->` are
always legible where `✓` and `→` are not (AGENTS.md §3).
"""

from __future__ import annotations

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
from hermes.surfaces.base import Surface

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
    """Renders to a terminal. `interactive=False` turns every question into a denial."""

    name = "cli"

    def __init__(
        self,
        console: Console | None = None,
        *,
        show_reasoning: bool = False,
        interactive: bool = True,
        output_json: bool = False,
    ) -> None:
        self._console = console or Console()
        self._show_reasoning = show_reasoning
        self._interactive = interactive
        self._output_json = output_json
        self._mid_line = False

    @property
    def console(self) -> Console:
        return self._console

    @property
    def interactive(self) -> bool:
        return self._interactive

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

    async def approve(self, request: ApprovalRequested) -> ApprovalOutcome:
        if not self._interactive:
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

    async def ask(self, question: str, options: tuple[str, ...]) -> str | None:
        if not self._interactive:
            return None
        self._finish_line()
        self._console.print(f"[bold]?[/] {escape(question)}")
        for index, option in enumerate(options, start=1):
            self._console.print(f"  {index}. {escape(option)}")
        raw = self._console.input("[bold]>[/] ").strip()
        if not raw:
            return None
        if raw.isdigit():
            position = int(raw)
            if 1 <= position <= len(options):
                return options[position - 1]
        return raw

    def _finish_line(self) -> None:
        if self._mid_line:
            self._console.print()
            self._mid_line = False

"""`process_manage`: own a long-running command across tool calls.

`terminal` is one-shot by design; a server, a watch loop, or a slow test run needs a handle that
outlives the call. This tool exposes the backend's background session contract (`start` -> `poll` /
`wait` / `log` / `kill`) as four model-facing actions.

The backend lives in `ToolContext.state`, which is per session, so a `start` in one call is visible
to a `poll` in the next. `AgentLoop.close()` closes every backend it finds there, which is what
kills the process tree when the session ends (AGENTS.md Rule 9). Unit tests can pre-seed that key
with a fake backend, so the adapter is testable without spawning PowerShell.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field

from hermes.core import ids
from hermes.core.receipts import ProcessReceipt
from hermes.core.result import Err
from hermes.core.text import truncate_bytes
from hermes.tools.base import Tool, ToolContext
from hermes.tools.registry import register
from hermes.tools.spec import (
    ApprovalKind,
    Availability,
    ToolErrorCode,
    ToolFailure,
    ToolOutput,
    ToolSpec,
)
from hermes.tools.terminal.base import (
    TerminalBackend,
    TerminalResult,
    UnknownTerminalSession,
)
from hermes.tools.terminal.factory import build_backend

if TYPE_CHECKING:
    from hermes.tools.catalog import PrerequisiteProbe

BACKEND_STATE_KEY = "process_manage.backend"
"""Where the per-session backend lives in `ToolContext.state`; tests may pre-seed it."""

_BACKEND_PROBLEM_KEY = "process_manage.backend_problem"
"""Why the factory could not build a backend, so every later action repeats the real reason."""

RECEIPT_STATE_PREFIX = "process_manage.receipt."
"""`ToolContext.state` key prefix mapping a backend session to its pending receipt id."""

MAX_TIMEOUT_S = 110.0
ProcessAction = Literal["start", "poll", "wait", "log", "kill"]


class ProcessManageArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: ProcessAction = Field(
        description="start a command, or poll/wait/log/kill an existing session.",
    )
    command: str | None = Field(
        default=None,
        min_length=1,
        description="Command line to start. Required when action=start.",
    )
    session: str | None = Field(
        default=None,
        min_length=1,
        description="Session id returned by start. Required for poll/wait/log/kill.",
    )
    cwd: str = Field(
        default=".",
        description="Working directory for start, relative to the project root.",
    )
    timeout_s: float = Field(
        default=30.0,
        ge=0.1,
        le=MAX_TIMEOUT_S,
        description="Seconds wait blocks before killing the tree.",
    )


@register
class ProcessManage(Tool):
    spec = ToolSpec(
        name="process_manage",
        summary="Start, poll, wait for, read, or kill a long-running command.",
        description=(
            "Manages a background command across calls. action=start runs command and returns a "
            "session id; poll reports whether it finished; wait blocks up to timeout_s then kills "
            "the tree; log returns output so far; kill stops the tree. A non-zero exit is a normal "
            "result, not an error. Use terminal for commands that finish quickly."
        ),
        parameters=ProcessManageArgs,
        approval=ApprovalKind.DESTRUCTIVE,
        subject="command",
        timeout_s=120.0,
        max_output_bytes=64 * 1024,
        idempotent=False,
        concurrency_safe=False,
        tags=frozenset({"process", "exec"}),
    )

    def availability(self, probe: PrerequisiteProbe) -> Availability:
        # Default-backend probe only: the catalog is built before config reaches a tool. A
        # configured ssh/docker client that is missing surfaces from the factory at run time.
        required = "powershell" if probe.platform() == "windows" else "bash"
        if probe.has_binary(required):
            return Availability(ok=True)
        return Availability(
            ok=False,
            reason=f"missing binary: {required}",
            hint="install PowerShell 5.1 (Windows) or bash (POSIX)",
        )

    async def run(self, ctx: ToolContext, args: BaseModel) -> ToolOutput:
        if not isinstance(args, ProcessManageArgs):
            return ToolOutput.failed(
                ToolFailure(ToolErrorCode.INVALID_ARGUMENTS, "expected ProcessManageArgs")
            )

        if args.action == "start":
            return await self._start(ctx, args)
        if args.session is None:
            return ToolOutput.failed(
                ToolFailure(
                    ToolErrorCode.INVALID_ARGUMENTS,
                    f"action={args.action} requires a session id",
                )
            )

        backend = _backend(ctx)
        if backend is None:
            return _unavailable(ctx)
        try:
            return await self._manage(ctx, backend, args)
        except UnknownTerminalSession:
            return ToolOutput.failed(
                ToolFailure(
                    ToolErrorCode.NOT_FOUND,
                    f"unknown process session: {args.session}",
                    hint="use the id returned by action=start",
                )
            )

    async def _start(self, ctx: ToolContext, args: ProcessManageArgs) -> ToolOutput:
        if args.command is None:
            return ToolOutput.failed(
                ToolFailure(
                    ToolErrorCode.INVALID_ARGUMENTS,
                    "action=start requires a command",
                )
            )

        resolved = ctx.resolve_path(args.cwd, mode="exec")
        if isinstance(resolved, Err):
            return ToolOutput.failed(resolved.error)
        cwd = resolved.value
        if not cwd.is_dir():
            return ToolOutput.failed(
                ToolFailure(ToolErrorCode.NOT_FOUND, f"working directory not found: {args.cwd}")
            )

        backend = _backend(ctx)
        if backend is None:
            return _unavailable(ctx)
        try:
            session_id = await backend.start(args.command, cwd=cwd)
        except FileNotFoundError as exc:
            return ToolOutput.failed(
                ToolFailure(ToolErrorCode.UNAVAILABLE, f"shell could not start: {exc}")
            )
        except ValueError as exc:
            return ToolOutput.failed(
                ToolFailure(ToolErrorCode.INVALID_ARGUMENTS, str(exc))
            )

        await _record_started(ctx, session_id, args.command, cwd)
        return ToolOutput.success(
            f"session: {session_id}\nstarted: {args.command}",
            metadata={"session": session_id, "cwd": args.cwd, "action": "start"},
        )

    async def _manage(
        self,
        ctx: ToolContext,
        backend: TerminalBackend,
        args: ProcessManageArgs,
    ) -> ToolOutput:
        assert args.session is not None
        if args.action == "poll":
            result = await backend.poll(args.session)
            if result is None:
                return ToolOutput.success(
                    f"session: {args.session}\nrunning: true",
                    metadata={"session": args.session, "running": "true"},
                )
            await _record_finished(ctx, args.session, result)
            return _result_output(args.session, result.render(), result.truncated)

        if args.action == "wait":
            result = await backend.wait(
                args.session,
                timeout_s=args.timeout_s,
                max_output_bytes=min(ctx.config.max_output_bytes, self.spec.max_output_bytes),
            )
            await _record_finished(ctx, args.session, result)
            return _result_output(args.session, result.render(), result.truncated)

        if args.action == "kill":
            result = await backend.kill(args.session)
            await _record_finished(ctx, args.session, result)
            return _result_output(args.session, result.render(), result.truncated)

        text = await backend.log(args.session)
        bounded, truncated = truncate_bytes(
            text or "(no output)", min(ctx.config.max_output_bytes, self.spec.max_output_bytes)
        )
        return ToolOutput.success(
            f"session: {args.session}\noutput:\n{bounded}",
            truncated=truncated,
            metadata={"session": args.session, "action": "log"},
        )


@dataclass(frozen=True, slots=True)
class _ReceiptRef:
    receipt_id: str


def _receipt_key(session_id: str) -> str:
    return f"{RECEIPT_STATE_PREFIX}{session_id}"


async def _record_started(
    ctx: ToolContext, session_id: str, command: str, cwd: Path
) -> None:
    """Persist a receipt for a started process; the finished result updates the same row."""
    if ctx.receipts is None:
        return
    receipt = ProcessReceipt(
        receipt_id=ids.new_receipt_id(),
        session_id=ctx.session_id,
        command=command,
        cwd=str(cwd),
        started_at=ctx.clock.now(),
    )
    await ctx.receipts.record_started(receipt)
    ctx.state[_receipt_key(session_id)] = _ReceiptRef(receipt.receipt_id)


async def _record_finished(
    ctx: ToolContext, session_id: str, result: TerminalResult
) -> None:
    if ctx.receipts is None:
        return
    ref = ctx.state.pop(_receipt_key(session_id), None)
    if not isinstance(ref, _ReceiptRef):
        return
    output_bytes = len((result.stdout + result.stderr).encode("utf-8"))
    await ctx.receipts.record_finished(
        ref.receipt_id,
        exit_code=result.exit_code,
        output_bytes=output_bytes,
        finished_at=ctx.clock.now(),
    )


def _backend(ctx: ToolContext) -> TerminalBackend | None:
    """Return the session's backend, creating it lazily on first use (Rule 9).

    The factory is the same one `terminal` uses, so a configured SSH or Docker host cannot apply to
    one tool and not the other. `None` means the configured client binary is missing; the caller
    turns that into an `unavailable` failure with the reason.
    """
    existing = ctx.state.get(BACKEND_STATE_KEY)
    if isinstance(existing, TerminalBackend):
        return existing

    built = build_backend(ctx.config, sandbox=ctx.sandbox, clock=ctx.clock, logger=ctx.logger)
    if isinstance(built, Err):
        ctx.state[_BACKEND_PROBLEM_KEY] = built.error
        return None
    ctx.state[BACKEND_STATE_KEY] = built.value
    return built.value


def _unavailable(ctx: ToolContext) -> ToolOutput:
    problem = ctx.state.get(_BACKEND_PROBLEM_KEY)
    failure = (
        problem
        if isinstance(problem, ToolFailure)
        else ToolFailure(
            ToolErrorCode.UNAVAILABLE,
            f"shell not found: {ctx.config.shell}",
            hint="run `hermes doctor` to see which shells are installed",
        )
    )
    return ToolOutput.failed(failure)


def _result_output(session_id: str, rendered: str, truncated: bool) -> ToolOutput:
    return ToolOutput.success(
        f"session: {session_id}\n{rendered}",
        truncated=truncated,
        metadata={"session": session_id},
    )

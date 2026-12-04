"""`terminal`: run one command to completion through the configured backend.

The backend (`tools/terminal/`) owns every platform fact — PowerShell wrapper, `-File`, tree kill,
UTF-8 decode, ssh argv, docker mount. This file is the tool adapter: resolve `cwd` through the
sandbox, ask the factory which backend the operator configured, render the result with explicit
markers, and never turn a non-zero exit into a tool failure (PLAN.md §7.8).

`availability` is a *default-backend* probe: the catalog is built before config reaches a tool, so
it can only answer "is the platform shell present?". The factory is authoritative — a configured
`ssh` or `docker` client that is missing surfaces as an `unavailable` failure naming the binary.

Approval is `destructive` and the subject is the command itself, so an operator can allow
`git status` while still being asked about `git push`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field

from hermes.core.result import Err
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
from hermes.tools.terminal.factory import backend_label, build_backend

if TYPE_CHECKING:
    from hermes.tools.catalog import PrerequisiteProbe

MAX_TIMEOUT_S = 110.0


class TerminalArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    command: str = Field(
        min_length=1,
        description="Command line to run in the selected shell.",
    )
    cwd: str = Field(
        default=".",
        description="Working directory, relative to the project root.",
    )
    timeout_s: float = Field(
        default=30.0,
        ge=1.0,
        le=MAX_TIMEOUT_S,
        description="Seconds before the whole process tree is killed.",
    )


@register
class Terminal(Tool):
    spec = ToolSpec(
        name="terminal",
        summary="Run a shell command and return stdout, stderr, and the exit code.",
        description=(
            "Runs one command to completion in the project root (or a subdirectory) and returns "
            "stdout, stderr, and exit_code as explicit markers. A non-zero exit is a normal "
            "result, not an error. Use process_manage for long-running commands. The whole "
            "process tree is killed when timeout_s elapses."
        ),
        parameters=TerminalArgs,
        approval=ApprovalKind.DESTRUCTIVE,
        subject="command",
        timeout_s=120.0,
        max_output_bytes=64 * 1024,
        idempotent=False,
        concurrency_safe=False,
        tags=frozenset({"process", "exec"}),
    )

    def availability(self, probe: PrerequisiteProbe) -> Availability:
        required = "powershell" if probe.platform() == "windows" else "bash"
        if probe.has_binary(required):
            return Availability(ok=True)
        return Availability(
            ok=False,
            reason=f"missing binary: {required}",
            hint="install PowerShell 5.1 (Windows) or bash (POSIX)",
        )

    async def run(self, ctx: ToolContext, args: BaseModel) -> ToolOutput:
        if not isinstance(args, TerminalArgs):
            return ToolOutput.failed(
                ToolFailure(ToolErrorCode.INVALID_ARGUMENTS, "expected TerminalArgs")
            )

        resolved = ctx.resolve_path(args.cwd, mode="exec")
        if isinstance(resolved, Err):
            return ToolOutput.failed(resolved.error)
        cwd = resolved.value
        if not cwd.is_dir():
            return ToolOutput.failed(
                ToolFailure(ToolErrorCode.NOT_FOUND, f"working directory not found: {args.cwd}")
            )

        built = build_backend(
            ctx.config, sandbox=ctx.sandbox, clock=ctx.clock, logger=ctx.logger
        )
        if isinstance(built, Err):
            return ToolOutput.failed(built.error)
        backend = built.value
        try:
            result = await backend.run(
                args.command,
                cwd=cwd,
                timeout_s=args.timeout_s,
                max_output_bytes=min(ctx.config.max_output_bytes, self.spec.max_output_bytes),
            )
        except FileNotFoundError as exc:
            return ToolOutput.failed(
                ToolFailure(ToolErrorCode.UNAVAILABLE, f"backend could not start: {exc}")
            )

        return ToolOutput.success(
            result.render(),
            truncated=result.truncated,
            metadata={
                "exit_code": str(result.exit_code),
                "duration_ms": str(result.duration_ms),
                "timed_out": str(result.timed_out).lower(),
                "backend": backend_label(ctx.config),
            },
        )

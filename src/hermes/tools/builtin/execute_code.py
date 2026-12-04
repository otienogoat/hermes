"""`execute_code`: run a model-authored Python program behind an isolated policy.

The tool is the adapter; `tools/code/` owns the boundary. The policy lives in `ToolContext.state`
so a session builds one Docker client decision and `AgentLoop.close()` can release it when the
session ends (AGENTS.md Rule 9). Tests can pre-seed `POLICY_STATE_KEY` with a fake policy.

A non-zero exit and a timeout are normal results, not tool failures: the model needs the traceback
and the exit code, exactly as with `terminal` (PLAN.md §7.8).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field

from hermes.core.result import Err
from hermes.tools.base import Tool, ToolContext
from hermes.tools.code.factory import build_code_policy
from hermes.tools.code.policy import CodePolicy, CodeRequest
from hermes.tools.registry import register
from hermes.tools.spec import (
    ApprovalKind,
    Availability,
    ToolErrorCode,
    ToolFailure,
    ToolOutput,
    ToolSpec,
)

if TYPE_CHECKING:
    from hermes.tools.catalog import PrerequisiteProbe

POLICY_STATE_KEY = "execute_code.policy"
"""Where the per-session policy lives in `ToolContext.state`; tests may pre-seed it."""

_POLICY_PROBLEM_KEY = "execute_code.policy_problem"
"""Why the factory could not build a policy, so every later call repeats the real reason."""

MAX_TIMEOUT_S = 110.0


class ExecuteCodeArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str = Field(
        min_length=1,
        description="Python source to run. It may read files under cwd, but not write them.",
    )
    cwd: str = Field(
        default=".",
        description="Working directory, relative to the project root; mounted at /workspace.",
    )
    timeout_s: float = Field(
        default=30.0,
        ge=1.0,
        le=MAX_TIMEOUT_S,
        description="Seconds before the whole process tree is killed.",
    )


@register
class ExecuteCode(Tool):
    spec = ToolSpec(
        name="execute_code",
        summary="Run a small Python program in an isolated sandbox and return its output.",
        description=(
            "Runs Python source to completion and returns stdout, stderr, and exit_code as "
            "explicit markers. Use it for computation, parsing, and quick checks that would "
            "take several terminal calls. The sandbox has no network, a read-only project "
            "mount, and a writable tmpfs workdir; files written there do not persist. A "
            "non-zero exit is a normal result, not an error."
        ),
        parameters=ExecuteCodeArgs,
        approval=ApprovalKind.DESTRUCTIVE,
        subject="code",
        timeout_s=120.0,
        max_output_bytes=64 * 1024,
        idempotent=False,
        concurrency_safe=False,
        tags=frozenset({"process", "exec", "code"}),
    )

    def availability(self, probe: PrerequisiteProbe) -> Availability:
        # Config selects the policy after the catalog is built, so a static probe cannot know
        # whether Docker or the subprocess runner is configured. The factory is authoritative:
        # a missing client becomes an `unavailable` failure naming the binary at run time.
        return Availability(ok=True)

    async def run(self, ctx: ToolContext, args: BaseModel) -> ToolOutput:
        if not isinstance(args, ExecuteCodeArgs):
            return ToolOutput.failed(
                ToolFailure(ToolErrorCode.INVALID_ARGUMENTS, "expected ExecuteCodeArgs")
            )

        resolved = ctx.resolve_path(args.cwd, mode="exec")
        if isinstance(resolved, Err):
            return ToolOutput.failed(resolved.error)
        cwd = resolved.value
        if not cwd.is_dir():
            return ToolOutput.failed(
                ToolFailure(ToolErrorCode.NOT_FOUND, f"working directory not found: {args.cwd}")
            )

        policy = _policy(ctx)
        if policy is None:
            return _unavailable(ctx)
        result = await policy.run(
            CodeRequest(
                code=args.code,
                cwd=cwd,
                timeout_s=args.timeout_s,
                max_output_bytes=min(ctx.config.max_output_bytes, self.spec.max_output_bytes),
            )
        )
        return ToolOutput.success(
            result.render(),
            truncated=result.truncated,
            metadata={
                "backend": result.backend,
                "exit_code": str(result.result.exit_code),
                "duration_ms": str(result.result.duration_ms),
                "timed_out": str(result.result.timed_out).lower(),
            },
        )


def _policy(ctx: ToolContext) -> CodePolicy | None:
    """Return the session's policy, creating it lazily on first use (Rule 9)."""
    existing = ctx.state.get(POLICY_STATE_KEY)
    if isinstance(existing, CodePolicy):
        return existing

    built = build_code_policy(ctx.config, clock=ctx.clock, logger=ctx.logger)
    if isinstance(built, Err):
        ctx.state[_POLICY_PROBLEM_KEY] = built.error
        return None
    ctx.state[POLICY_STATE_KEY] = built.value
    return built.value


def _unavailable(ctx: ToolContext) -> ToolOutput:
    problem = ctx.state.get(_POLICY_PROBLEM_KEY)
    failure = (
        problem
        if isinstance(problem, ToolFailure)
        else ToolFailure(
            ToolErrorCode.UNAVAILABLE,
            "no code-execution backend is configured",
            hint="run `hermes doctor` to see which backend is active",
        )
    )
    return ToolOutput.failed(failure)

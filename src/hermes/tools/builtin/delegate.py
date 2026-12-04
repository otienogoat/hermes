"""`delegate`: run a bounded, read-only sub-agent and return its summary (PLAN.md §6.1 row 14).

The tool owns validation and rendering; the nested loop is built by `main.py` and arrives as
`ToolContext.delegate`, because `tools/` may not import `agent/` (`core/delegation.py`).

Read-only is enforced in two places on purpose: the child is built with the `readonly` preset, and
the child never receives this tool, so delegation depth is 1 by construction (Q5).
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from hermes.core.delegation import (
    DEFAULT_MAX_ITERATIONS,
    MAX_DELEGATE_ITERATIONS,
    SUMMARY_LIMIT,
    DelegationOutcome,
    DelegationRequest,
)
from hermes.core.text import truncate_bytes
from hermes.tools.base import Tool, ToolContext
from hermes.tools.registry import register
from hermes.tools.spec import (
    ApprovalKind,
    ToolErrorCode,
    ToolFailure,
    ToolOutput,
    ToolSpec,
)


class DelegateArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task: str = Field(
        min_length=1,
        max_length=8_000,
        description="What the sub-agent should find out, stated as a self-contained question.",
    )
    max_iterations: int = Field(
        default=DEFAULT_MAX_ITERATIONS,
        ge=1,
        le=MAX_DELEGATE_ITERATIONS,
        description="Hard cap on the sub-agent's own model turns.",
    )


@register
class Delegate(Tool):
    spec = ToolSpec(
        name="delegate",
        summary="Send a read-only exploration task to a bounded sub-agent and get its summary.",
        description=(
            "Starts a child session that can only read: no writes, no terminal, no memory writes, "
            "and it cannot delegate again. Use it when answering needs many file reads whose "
            "contents you do not want in this conversation. The child's last answer is returned "
            "with its session id, so you can inspect what it saw."
        ),
        parameters=DelegateArgs,
        approval=ApprovalKind.DESTRUCTIVE,
        subject="task",
        timeout_s=600.0,
        max_output_bytes=16 * 1024,
        concurrency_safe=False,
        idempotent=False,
        tags=frozenset({"agent", "delegation"}),
    )

    async def run(self, ctx: ToolContext, args: BaseModel) -> ToolOutput:
        if not isinstance(args, DelegateArgs):
            return ToolOutput.failed(
                ToolFailure(ToolErrorCode.INVALID_ARGUMENTS, "expected DelegateArgs")
            )
        if ctx.delegate is None:
            return ToolOutput.failed(
                ToolFailure(
                    ToolErrorCode.UNAVAILABLE,
                    "delegation is not wired in this composition",
                    hint="run through `hermes chat`; tests inject a DelegateFn",
                )
            )

        outcome = await ctx.delegate(
            DelegationRequest(
                task=args.task,
                parent_session_id=ctx.session_id,
                max_iterations=args.max_iterations,
            )
        )
        if not outcome.ok:
            return ToolOutput.failed(
                ToolFailure(
                    ToolErrorCode.INCOMPLETE,
                    f"delegate stopped with {outcome.stop_reason} after "
                    f"{outcome.iterations} turn(s)",
                    retryable=False,
                    hint=f"session {outcome.session_id}; narrow the task or raise max_iterations",
                )
            )
        return ToolOutput.success(
            self._render(outcome),
            metadata={
                "session_id": outcome.session_id,
                "iterations": str(outcome.iterations),
                "tokens": str(outcome.tokens),
            },
        )

    @staticmethod
    def _render(outcome: DelegationOutcome) -> str:
        summary, truncated = truncate_bytes(outcome.summary.strip(), SUMMARY_LIMIT)
        header = (
            f"delegate: session {outcome.session_id}\n"
            f"stop: {outcome.stop_reason}\n"
            f"iterations: {outcome.iterations} · tokens: {outcome.tokens}\n"
            f"summary{' (truncated)' if truncated else ''}:"
        )
        return f"{header}\n{summary}"

"""`clarify`: ask the user one question.

The tool never guesses. If the surface cannot ask (non-interactive, replay, a gateway without a
pending-question flow), it returns `not_interactive` and the system prompt tells the model to
proceed with its best judgement and say so (PLAN.md §9.5).
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from hermes.tools.base import Tool, ToolContext
from hermes.tools.registry import register
from hermes.tools.spec import ToolErrorCode, ToolFailure, ToolResult, ToolSpec


class ClarifyArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=3, max_length=1000, description="The question to ask.")
    options: list[str] = Field(
        default_factory=list,
        max_length=6,
        description="Optional short answers offered to the user.",
    )


@register
class Clarify(Tool):
    spec = ToolSpec(
        name="clarify",
        summary="Ask the user a question when a decision is genuinely ambiguous.",
        description=(
            "Use sparingly: only when two reasonable interpretations lead to materially different "
            "work. Prefer a sensible default plus a note in the final answer."
        ),
        parameters=ClarifyArgs,
        timeout_s=300.0,
        max_output_bytes=4 * 1024,
        idempotent=False,
        tags=frozenset({"control"}),
    )

    async def run(self, ctx: ToolContext, args: BaseModel) -> ToolResult:
        if not isinstance(args, ClarifyArgs):
            return ToolResult.failed(
                ToolFailure(ToolErrorCode.INVALID_ARGUMENTS, "expected ClarifyArgs")
            )
        if ctx.clarify is None:
            return ToolResult.failed(
                ToolFailure(
                    ToolErrorCode.NOT_INTERACTIVE,
                    "this surface cannot ask questions",
                    hint="proceed with the most reasonable interpretation and state the assumption",
                )
            )
        answer = await ctx.clarify(args.question, tuple(args.options))
        if answer is None:
            return ToolResult.success(
                "NO_ANSWER: the user did not answer. Proceed with your best judgement and say "
                "which assumption you made."
            )
        return ToolResult.success(f"USER_ANSWER: {answer.strip()}")

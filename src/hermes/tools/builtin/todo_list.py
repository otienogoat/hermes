"""`todo_list`: the cheapest planning scaffold, and the M1 loop's second tool.

State lives in the per-session `ToolContext.state` mapping, not in the tool instance. That is what
lets one tool instance serve many sessions without bleeding state between them (Mistake 2's
lesson applied to tools).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from hermes.tools.base import Tool, ToolContext
from hermes.tools.registry import register
from hermes.tools.spec import ToolErrorCode, ToolFailure, ToolResult, ToolSpec

STATE_KEY = "todos"
MAX_ITEMS = 50


class TodoArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["read", "write"] = Field(
        description="'read' returns the list; 'write' replaces it."
    )
    items: list[str] | None = Field(
        default=None,
        description="New items, most important first. Required for 'write'.",
    )
    done: list[int] | None = Field(
        default=None,
        description="1-based indices to mark complete, applied after writing.",
    )


@register
class TodoList(Tool):
    spec = ToolSpec(
        name="todo_list",
        summary="Read or replace the session todo list.",
        description=(
            "Keeps a short plan for the current session. Write it before a multi-step task and "
            "update it as steps finish; it is the only durable note the model sees every turn."
        ),
        parameters=TodoArgs,
        timeout_s=5.0,
        max_output_bytes=8 * 1024,
        idempotent=False,
        tags=frozenset({"planning"}),
    )

    async def run(self, ctx: ToolContext, args: BaseModel) -> ToolResult:
        if not isinstance(args, TodoArgs):
            return ToolResult.failed(
                ToolFailure(ToolErrorCode.INVALID_ARGUMENTS, "expected TodoArgs")
            )
        current = _load(ctx)
        if args.action == "write":
            if args.items is None:
                return ToolResult.failed(
                    ToolFailure(
                        ToolErrorCode.INVALID_ARGUMENTS,
                        "action 'write' requires items",
                    )
                )
            if len(args.items) > MAX_ITEMS:
                return ToolResult.failed(
                    ToolFailure(
                        ToolErrorCode.INVALID_ARGUMENTS,
                        f"at most {MAX_ITEMS} items",
                    )
                )
            done = set(args.done or ())
            current = [
                {"text": text, "done": index in done}
                for index, text in enumerate(args.items, start=1)
            ]
            ctx.state[STATE_KEY] = current
        return ToolResult.success(_render(current))


def _load(ctx: ToolContext) -> list[dict[str, object]]:
    stored = ctx.state.get(STATE_KEY, [])
    if not isinstance(stored, list):
        return []
    return [item for item in stored if isinstance(item, dict)]


def _render(items: list[dict[str, object]]) -> str:
    if not items:
        return "No todos. Use action='write' with items to plan a task."
    lines = []
    for index, item in enumerate(items, start=1):
        mark = "x" if item.get("done") is True else " "
        lines.append(f"{index}. [{mark}] {item.get('text', '')}")
    remaining = sum(1 for item in items if item.get("done") is not True)
    lines.append(f"\n{remaining} remaining of {len(items)}.")
    return "\n".join(lines)

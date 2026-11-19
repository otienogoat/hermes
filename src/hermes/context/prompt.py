"""System prompt assembly in three tiers (PLAN.md §A0.3).

The `stable` tier must be byte-identical across turns or a local model loses KV-cache reuse, so it
contains no clock, no paths, and no per-turn state. A snapshot test asserts that.
"""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_IDENTITY = (
    "You are Hermes, a coding agent working inside one project directory. "
    "You act by calling tools; you do not claim work you have not done."
)

TOOL_RULES = """\
Tool rules:
- Read before you write. Changing a file you have not read is a bug.
- One tool call at a time; wait for its result before deciding the next step.
- If a tool fails, read the error and adjust. Do not repeat an identical failing call.
- Prefer a small, reviewable patch over rewriting a file.
- When a task needs several steps, write the plan with todo_list first.
- If the user's intent is genuinely ambiguous, use clarify; otherwise choose the sensible default
  and say which assumption you made."""

OUTPUT_RULES = """\
Output rules:
- Be concise. No preamble, no summary of what you are about to do.
- Cite files as path:line when you refer to code.
- When finished, state what changed and what you verified."""


@dataclass(frozen=True, slots=True)
class PromptContext:
    cwd: str
    platform: str
    shell: str
    today: str
    iteration: int
    todos: tuple[str, ...]
    available_tools: tuple[str, ...]


class SystemPromptBuilder:
    def __init__(self, *, identity: str = DEFAULT_IDENTITY) -> None:
        self._identity = identity

    def stable(self) -> str:
        return "\n\n".join((self._identity, TOOL_RULES, OUTPUT_RULES))

    def context(self, ctx: PromptContext) -> str:
        tools = ", ".join(ctx.available_tools) if ctx.available_tools else "(none)"
        return "\n".join(
            (
                "Environment:",
                f"- cwd: {ctx.cwd}",
                f"- platform: {ctx.platform}",
                f"- shell: {ctx.shell}",
                f"- date: {ctx.today}",
                f"- tools: {tools}",
            )
        )

    def volatile(self, ctx: PromptContext) -> str:
        lines = [f"Turn {ctx.iteration}."]
        if ctx.todos:
            lines.append("Current todos:")
            lines.extend(f"- {todo}" for todo in ctx.todos)
        return "\n".join(lines)

    def build(self, ctx: PromptContext) -> str:
        return "\n\n".join((self.stable(), self.context(ctx), self.volatile(ctx)))

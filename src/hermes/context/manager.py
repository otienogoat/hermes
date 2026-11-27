"""Context assembly: system prompt + history + injected tools, with a token estimate.

The manager owns no state and performs no I/O: given the message list and the tool schemas the loop
resolved, it returns the request materials and the estimate the loop needs for its budget check.
Compaction (M4) slots in here without touching the loop.

Tool selection is orchestration, not context assembly: the loop resolves the toolset and passes the
resulting `Sequence[ToolSchema]` in, so `context/` never imports `tools/` (PLAN.md §1.1, §5.4).
"""

from __future__ import annotations

import platform as platform_module
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from hermes.context.prompt import PromptContext, SystemPromptBuilder
from hermes.core.clock import Clock
from hermes.core.messages import Message, ToolSchema
from hermes.core.tokens import TokenCounter


@dataclass(frozen=True, slots=True)
class ContextBuild:
    messages: tuple[Message, ...]
    tools: tuple[ToolSchema, ...]
    estimate_tokens: int


class ContextManager:
    def __init__(
        self,
        *,
        counter: TokenCounter,
        prompt: SystemPromptBuilder,
        cwd: Path,
        clock: Clock,
        shell: str = "powershell",
    ) -> None:
        self._counter = counter
        self._prompt = prompt
        self._cwd = cwd
        self._clock = clock
        self._shell = shell

    def build(
        self,
        *,
        messages: Sequence[Message],
        iteration: int,
        tools: Sequence[ToolSchema],
        todos: Sequence[str] = (),
    ) -> ContextBuild:
        names = tuple(schema.name for schema in tools)
        system = Message.system(self._system_prompt(iteration, todos, names))
        history = tuple(messages)
        estimate = self._counter.count_messages((system, *history))
        estimate += self._counter.count_tools(tools)
        return ContextBuild(
            messages=(system, *history),
            tools=tuple(tools),
            estimate_tokens=estimate,
        )

    def _system_prompt(
        self,
        iteration: int,
        todos: Sequence[str],
        available_tools: Sequence[str],
    ) -> str:
        ctx = PromptContext(
            cwd=str(self._cwd),
            platform=platform_module.system().lower(),
            shell=self._shell,
            today=self._clock.now().date().isoformat(),
            iteration=iteration,
            todos=tuple(todos),
            available_tools=tuple(available_tools),
        )
        return self._prompt.build(ctx)

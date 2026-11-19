"""Context assembly: system prompt + history + resolved tools, with a token estimate.

The manager owns no state and performs no I/O: given the message list it returns the request
materials and the estimate the loop needs for its budget check. Compaction (M4) slots in here
without touching the loop.
"""

from __future__ import annotations

import platform as platform_module
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from hermes.config.models import AgentConfig, LLMProfile
from hermes.context.prompt import PromptContext, SystemPromptBuilder
from hermes.core.clock import Clock
from hermes.llm.tokens import TokenCounter
from hermes.llm.types import Message, ToolSchema
from hermes.tools.catalog import ToolCatalog
from hermes.tools.presets import ToolPreset, rank
from hermes.tools.resolver import Resolution, ToolsetResolver
from hermes.tools.spec import SchemaDetail


@dataclass(frozen=True, slots=True)
class ContextBuild:
    messages: tuple[Message, ...]
    tools: tuple[ToolSchema, ...]
    estimate_tokens: int
    resolution: Resolution


class ContextManager:
    def __init__(
        self,
        *,
        catalog: ToolCatalog,
        resolver: ToolsetResolver,
        counter: TokenCounter,
        prompt: SystemPromptBuilder,
        profile: LLMProfile,
        context_window: int,
        cwd: Path,
        config: AgentConfig,
        clock: Clock,
        shell: str = "powershell",
    ) -> None:
        self._catalog = catalog
        self._resolver = resolver
        self._counter = counter
        self._prompt = prompt
        self._profile = profile
        self._context_window = context_window
        self._cwd = cwd
        self._config = config
        self._clock = clock
        self._shell = shell

    def build(
        self,
        *,
        messages: Sequence[Message],
        iteration: int,
        todos: Sequence[str] = (),
        detail: SchemaDetail = "full",
    ) -> ContextBuild:
        resolution = self._resolver.resolve(
            preset=ToolPreset(self._config.preset),
            profile=self._profile,
            context_tokens=self._context_window,
        )
        tools = self._catalog.specs(resolution.names, detail=detail)
        system = Message.system(self._system_prompt(iteration, todos, resolution))
        history = tuple(messages)
        estimate = self._counter.count_messages((system, *history)) + resolution.schema_tokens
        return ContextBuild(
            messages=(system, *history),
            tools=tools,
            estimate_tokens=estimate,
            resolution=resolution,
        )

    def _system_prompt(
        self,
        iteration: int,
        todos: Sequence[str],
        resolution: Resolution,
    ) -> str:
        ctx = PromptContext(
            cwd=str(self._cwd),
            platform=platform_module.system().lower(),
            shell=self._shell,
            today=self._clock.now().date().isoformat(),
            iteration=iteration,
            todos=tuple(todos),
            available_tools=resolution.names,
        )
        return self._prompt.build(ctx)


def tool_priority(name: str) -> int:
    """Exposed for `hermes doctor`; the resolver owns the policy."""
    return rank(name)

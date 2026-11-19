"""Stop reasons and budgets.

Every way the loop can end has a name. The reference project has none, so "it just stopped" is
indistinguishable from "it hit `max_tokens`" or "it produced nothing" (PLAN.md §5.3).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from hermes.config.models import AgentConfig


class StopReason(StrEnum):
    COMPLETED = "completed"
    TOOL_BUDGET = "tool_budget"
    TOKEN_BUDGET = "token_budget"
    TIME_BUDGET = "time_budget"
    OUTPUT_BUDGET = "output_budget"
    USER_INTERRUPT = "user_interrupt"
    CONTEXT_OVERFLOW = "context_overflow"
    PROVIDER_ERROR = "provider_error"
    EMPTY_RESPONSE = "empty_response"
    TRUNCATED = "truncated"

    @property
    def success(self) -> bool:
        return self is StopReason.COMPLETED


@dataclass(frozen=True, slots=True)
class Budget:
    max_iterations: int = 90
    max_total_tokens: int = 2_000_000
    max_wall_clock_s: float = 3600.0
    max_output_bytes: int = 4 * 1024 * 1024

    @classmethod
    def from_config(cls, config: AgentConfig) -> Budget:
        return cls(
            max_iterations=config.max_iterations,
            max_total_tokens=config.max_total_tokens,
            max_wall_clock_s=config.max_wall_clock_s,
            max_output_bytes=config.max_output_bytes,
        )


@dataclass(frozen=True, slots=True)
class UsageTotals:
    iterations: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    output_bytes: int = 0
    elapsed_s: float = 0.0

    @property
    def tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def with_iteration(self) -> UsageTotals:
        return UsageTotals(
            iterations=self.iterations + 1,
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
            output_bytes=self.output_bytes,
            elapsed_s=self.elapsed_s,
        )

    def with_usage(self, *, prompt: int, completion: int) -> UsageTotals:
        return UsageTotals(
            iterations=self.iterations,
            prompt_tokens=self.prompt_tokens + prompt,
            completion_tokens=self.completion_tokens + completion,
            output_bytes=self.output_bytes,
            elapsed_s=self.elapsed_s,
        )

    def with_output(self, size: int) -> UsageTotals:
        return UsageTotals(
            iterations=self.iterations,
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
            output_bytes=self.output_bytes + size,
            elapsed_s=self.elapsed_s,
        )

    def with_elapsed(self, seconds: float) -> UsageTotals:
        return UsageTotals(
            iterations=self.iterations,
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
            output_bytes=self.output_bytes,
            elapsed_s=seconds,
        )


def should_stop(budget: Budget, used: UsageTotals) -> StopReason | None:
    """Checked before every turn, in cost order: tokens, wall clock, iterations."""
    if used.tokens >= budget.max_total_tokens:
        return StopReason.TOKEN_BUDGET
    if used.elapsed_s >= budget.max_wall_clock_s:
        return StopReason.TIME_BUDGET
    if used.output_bytes >= budget.max_output_bytes:
        return StopReason.OUTPUT_BUDGET
    if used.iterations >= budget.max_iterations:
        return StopReason.TOOL_BUDGET
    return None

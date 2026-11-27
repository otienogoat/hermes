"""Approval policy.

`ToolSpec.approval` declares intent (`never`, `always`, `destructive`, `network`); this policy
turns that plus operator rules into allow/deny/ask. Denial is a result, not an abort: the model is
told and may choose another approach (PLAN.md §5.6).
"""

from __future__ import annotations

import fnmatch
from collections.abc import Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Literal

from hermes.tools.spec import ApprovalKind

Decision = Literal["allow", "deny", "ask"]


class ApprovalOutcome(StrEnum):
    APPROVED = "approved"
    APPROVED_ALWAYS = "approved_always"
    DENIED = "denied"
    TIMEOUT = "timeout"

    @property
    def allowed(self) -> bool:
        return self in (ApprovalOutcome.APPROVED, ApprovalOutcome.APPROVED_ALWAYS)


@dataclass(frozen=True, slots=True)
class ApprovalRule:
    tool: str
    outcome: Decision
    pattern: str | None = None


@dataclass(frozen=True, slots=True)
class ApprovalPolicy:
    rules: tuple[ApprovalRule, ...] = ()
    default: Decision = "ask"

    def resolve(self, *, name: str, kind: ApprovalKind, subject: str | None = None) -> Decision:
        for rule in self.rules:
            if rule.tool not in (name, "*"):
                continue
            if rule.pattern is not None and (
                subject is None or not fnmatch.fnmatchcase(subject, rule.pattern)
            ):
                continue
            return rule.outcome
        if kind == ApprovalKind.NEVER:
            return "allow"
        return self.default

    def allow_always(self, *, name: str, pattern: str | None = None) -> ApprovalPolicy:
        rule = ApprovalRule(tool=name, outcome="allow", pattern=pattern)
        return replace(self, rules=(rule, *self.rules))


def default_policy(*, non_interactive: bool) -> ApprovalPolicy:
    """Interactive surfaces ask; non-interactive ones deny. `never` tools are allowed either way."""
    return ApprovalPolicy(default="deny" if non_interactive else "ask")


def policy_from_config(rules: Sequence[ApprovalRule], *, non_interactive: bool) -> ApprovalPolicy:
    return ApprovalPolicy(rules=tuple(rules), default="deny" if non_interactive else "ask")

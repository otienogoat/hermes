"""The delegation seam between a tool and the agent layer.

`tools/` may not import `agent/` (PLAN.md §1.1), so a tool that needs to run a nested agent receives
a function instead of a class. `main.py` supplies it, exactly like `clarify` and `recall`
(AGENTS.md Rule 8).

Two rules live in the types rather than in prose:

* a request names its parent session, so the child can be recorded with that lineage;
* an outcome carries the stop reason and the child session id, so the parent can report *why* an
  exploration ended and where to look.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass

SUMMARY_LIMIT = 4_000
DEFAULT_MAX_ITERATIONS = 12
MAX_DELEGATE_ITERATIONS = 30


@dataclass(frozen=True, slots=True)
class DelegationRequest:
    task: str
    parent_session_id: str
    max_iterations: int = DEFAULT_MAX_ITERATIONS


@dataclass(frozen=True, slots=True)
class DelegationOutcome:
    session_id: str
    ok: bool
    stop_reason: str
    summary: str
    iterations: int = 0
    tokens: int = 0


DelegateFn = Callable[[DelegationRequest], Awaitable[DelegationOutcome]]

"""`delegate`: validation and rendering around an injected nested run (PLAN.md §6.1 row 14).

The nested loop itself is built in `main.py`; these tests pin the contract the tool owns: an unwired
composition says so, an incomplete child is a failure with its stop reason, and a finished child's
summary is rendered with the session id an operator can inspect.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from hermes.core.delegation import DelegationOutcome, DelegationRequest
from hermes.tools.base import ToolContext
from hermes.tools.builtin.delegate import Delegate, DelegateArgs
from hermes.tools.sandbox import RootedPathPolicy
from tests.helpers import tool_context


def wired(root: Path, outcome: DelegationOutcome) -> tuple[ToolContext, list[DelegationRequest]]:
    seen: list[DelegationRequest] = []

    async def fake(request: DelegationRequest) -> DelegationOutcome:
        seen.append(request)
        return outcome

    ctx = tool_context(root)
    return ToolContext(
        cwd=ctx.cwd,
        sandbox=RootedPathPolicy(root),
        session_id="ses_parent",
        turn_id="trn_1",
        call_id="cal_1",
        logger=ctx.logger,
        clock=ctx.clock,
        config=ctx.config,
        delegate=fake,
    ), seen


async def test_success_renders_the_summary_and_the_child_session(tmp_path: Path) -> None:
    ctx, seen = wired(
        tmp_path,
        DelegationOutcome(
            session_id="ses_child",
            ok=True,
            stop_reason="completed",
            summary="  found it in src/x.py:12  ",
            iterations=3,
            tokens=900,
        ),
    )

    output = await Delegate().run(ctx, DelegateArgs(task="find the parser", max_iterations=5))

    assert output.ok
    assert "session ses_child" in output.content
    assert "summary:\nfound it in src/x.py:12" in output.content
    assert "iterations: 3" in output.content
    assert output.metadata["session_id"] == "ses_child"
    assert seen[0] == DelegationRequest(
        task="find the parser", parent_session_id="ses_parent", max_iterations=5
    )


async def test_incomplete_child_is_a_failure_naming_the_stop_reason(tmp_path: Path) -> None:
    ctx, _ = wired(
        tmp_path,
        DelegationOutcome(
            session_id="ses_child",
            ok=False,
            stop_reason="tool_budget",
            summary="partial",
            iterations=12,
        ),
    )

    output = await Delegate().run(ctx, DelegateArgs(task="explore"))

    assert not output.ok
    assert output.failure is not None
    assert output.failure.code == "incomplete"
    assert "tool_budget" in output.failure.message
    assert output.failure.hint is not None
    assert "ses_child" in output.failure.hint


async def test_unwired_delegation_says_so_instead_of_crashing(tmp_path: Path) -> None:
    output = await Delegate().run(tool_context(tmp_path), DelegateArgs(task="explore"))

    assert not output.ok
    assert output.failure is not None
    assert output.failure.code == "unavailable"


def test_iteration_cap_is_bounded_by_the_schema() -> None:
    with pytest.raises(ValueError):
        DelegateArgs(task="x", max_iterations=31)
    with pytest.raises(ValueError):
        DelegateArgs(task="x", max_iterations=0)

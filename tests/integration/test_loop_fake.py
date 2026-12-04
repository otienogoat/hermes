"""The loop over the fake transport: text, tools, denial, budgets, and event invariants."""

from __future__ import annotations

from pathlib import Path

import pytest

from hermes.agent.approval import ApprovalOutcome, ApprovalPolicy, ApprovalRule
from hermes.agent.stop import Budget, StopReason
from hermes.core.events import (
    AgentEvent,
    ApprovalRequested,
    Error,
    Interrupted,
    SessionEnded,
    TextCompleted,
    ToolCallReady,
    ToolDenied,
    ToolFailed,
    ToolResult,
    ToolStarted,
)
from hermes.llm.errors import RateLimitError
from hermes.llm.fake import ScriptedCall, TurnScript
from tests.helpers import Harness, build_harness, wide_profile


def payload_kinds(events: list[AgentEvent]) -> list[str]:
    return [event.type.value for event in events]


def only(events: list[AgentEvent], payload_type: type) -> list[AgentEvent]:
    return [event for event in events if isinstance(event.payload, payload_type)]


def assert_gap_free(events: list[AgentEvent]) -> None:
    assert [event.seq for event in events] == list(range(1, len(events) + 1))


def assert_one_terminal_per_call(events: list[AgentEvent]) -> None:
    ready = {event.payload.call_id for event in only(events, ToolCallReady)}
    terminal = {
        event.payload.call_id
        for event in events
        if isinstance(event.payload, (ToolResult, ToolFailed, ToolDenied))
    }
    assert ready == terminal


async def test_text_turn_completes(tmp_path: Path) -> None:
    harness = build_harness(tmp_path, [TurnScript(text="All done.")])
    events = await harness.send("hello")

    kinds = payload_kinds(events)
    assert kinds[0] == "session.started"
    assert kinds[-1] == "session.ended"
    assert "model.text_delta" in kinds
    assert "model.text_completed" in kinds
    assert "turn.started" in kinds
    assert "turn.finished" in kinds
    assert "budget.usage" in kinds
    assert_gap_free(events)

    ended = only(events, SessionEnded)[0].payload
    assert isinstance(ended, SessionEnded)
    assert ended.reason == StopReason.COMPLETED.value

    messages = await harness.sessions.messages("ses_test")
    assert messages[0].role.value == "user"
    assert messages[0].text() == "hello"
    assert messages[-1].role.value == "assistant"
    assert messages[-1].text() == "All done."


async def test_text_deltas_reassemble_into_the_completed_text(tmp_path: Path) -> None:
    harness = build_harness(tmp_path, [TurnScript(text="streamed in pieces", chunk_size=3)])
    events = await harness.send("go")
    deltas = [
        event.payload.text for event in events if event.type.value == "model.text_delta"
    ]
    completed = only(events, TextCompleted)[0].payload
    assert isinstance(completed, TextCompleted)
    assert "".join(deltas) == completed.text == "streamed in pieces"


async def test_tool_turn_runs_the_tool_and_returns_to_the_model(tmp_path: Path) -> None:
    script = [
        TurnScript(tool_calls=(ScriptedCall("todo_list", {"action": "write", "items": ["a"]}),)),
        TurnScript(text="Plan recorded."),
    ]
    harness = build_harness(tmp_path, script, approval=ApprovalPolicy(default="allow"))
    events = await harness.send("plan this")

    assert one_call(events, ToolResult)
    assert only(events, ToolFailed) == []
    assert not only(events, ToolDenied)
    assert harness.transport.requests()[1].messages[-1].role.value == "tool"
    assert "No todos" not in harness.transport.requests()[1].messages[-1].text()
    assert_gap_free(events)
    assert_one_terminal_per_call(events)


async def test_unknown_tool_reports_a_typed_failure_and_the_model_continues(tmp_path: Path) -> None:
    script = [
        TurnScript(tool_calls=(ScriptedCall("read_fle", {"path": "a"}),)),
        TurnScript(text="Recovered."),
    ]
    harness = build_harness(tmp_path, script, approval=ApprovalPolicy(default="allow"))
    events = await harness.send("read a")

    failed = only(events, ToolFailed)[0].payload
    assert isinstance(failed, ToolFailed)
    assert failed.error_code == "unknown_tool"
    assert failed.name == "read_fle"
    tool_message = harness.transport.requests()[1].messages[-1]
    assert "unknown_tool" in tool_message.text()
    assert one_call(events, ToolResult) == []


async def test_invalid_arguments_are_reported_before_the_tool_runs(tmp_path: Path) -> None:
    script = [
        TurnScript(tool_calls=(ScriptedCall("todo_list", {"action": "write"}),)),
        TurnScript(text="Recovered."),
    ]
    harness = build_harness(tmp_path, script, approval=ApprovalPolicy(default="allow"))
    events = await harness.send("plan")

    failed = only(events, ToolFailed)[0].payload
    assert isinstance(failed, ToolFailed)
    assert failed.error_code == "invalid_arguments"
    assert "items" in failed.message


async def test_truncated_tool_call_is_reported_and_never_executed(tmp_path: Path) -> None:
    script = [
        TurnScript(
            tool_calls=(
                ScriptedCall(
                    "todo_list", {}, raw_arguments='{"action":"write"', truncated=True
                ),
            )
        ),
        TurnScript(text="Recovered."),
    ]
    harness = build_harness(tmp_path, script, approval=ApprovalPolicy(default="allow"))
    events = await harness.send("plan")

    failed = only(events, ToolFailed)[0].payload
    assert isinstance(failed, ToolFailed)
    assert failed.error_code == "invalid_arguments"
    assert "truncated" in failed.message


async def test_denied_tool_still_produces_a_tool_message(tmp_path: Path) -> None:
    policy = ApprovalPolicy(rules=(ApprovalRule(tool="todo_list", outcome="deny"),))
    script = [
        TurnScript(tool_calls=(ScriptedCall("todo_list", {"action": "read"}),)),
        TurnScript(text="Understood."),
    ]
    harness = build_harness(tmp_path, script, approval=policy)
    events = await harness.send("plan")

    denied = only(events, ToolDenied)[0].payload
    assert isinstance(denied, ToolDenied)
    assert denied.reason == "policy"
    tool_message = harness.transport.requests()[1].messages[-1]
    assert tool_message.role.value == "tool"
    assert "DENIED" in tool_message.text()
    assert_one_terminal_per_call(events)


async def test_approval_handler_denial_is_reported(tmp_path: Path) -> None:
    async def deny(request: ApprovalRequested) -> ApprovalOutcome:
        del request
        return ApprovalOutcome.DENIED

    script = [
        TurnScript(tool_calls=(ScriptedCall("todo_list", {"action": "read"}),)),
        TurnScript(text="Understood."),
    ]
    harness = build_harness(
        tmp_path,
        script,
        approval=ApprovalPolicy(rules=(ApprovalRule(tool="todo_list", outcome="ask"),)),
        approval_handler=deny,
    )
    events = await harness.send("plan")
    assert only(events, ApprovalRequested)
    assert only(events, ToolDenied)[0].payload.reason == "denied"  # type: ignore[union-attr]


async def test_approval_handler_can_approve_always(tmp_path: Path) -> None:
    async def approve(request: ApprovalRequested) -> ApprovalOutcome:
        del request
        return ApprovalOutcome.APPROVED_ALWAYS

    script = [
        TurnScript(
            tool_calls=(
                ScriptedCall("todo_list", {"action": "write", "items": ["a"]}),
                ScriptedCall("todo_list", {"action": "read"}),
            )
        ),
        TurnScript(text="Done."),
    ]
    harness = build_harness(
        tmp_path,
        script,
        approval=ApprovalPolicy(rules=(ApprovalRule(tool="todo_list", outcome="ask"),)),
        approval_handler=approve,
    )
    events = await harness.send("plan")
    assert len(only(events, ApprovalRequested)) == 1
    assert len(only(events, ToolResult)) == 2


async def test_iteration_budget_stops_the_loop(tmp_path: Path) -> None:
    calls = (ScriptedCall("todo_list", {"action": "read"}),)
    script = [TurnScript(tool_calls=calls), TurnScript(text="never reached")]
    harness = build_harness(
        tmp_path,
        script,
        approval=ApprovalPolicy(default="allow"),
        budget=Budget(max_iterations=1),
    )
    events = await harness.send("loop")

    ended = only(events, SessionEnded)[0].payload
    assert isinstance(ended, SessionEnded)
    assert ended.reason == StopReason.TOOL_BUDGET.value
    assert ended.iterations == 1


async def test_empty_response_is_its_own_stop_reason(tmp_path: Path) -> None:
    harness = build_harness(tmp_path, [TurnScript(text="")])
    events = await harness.send("hello")
    ended = only(events, SessionEnded)[0].payload
    assert isinstance(ended, SessionEnded)
    assert ended.reason == StopReason.EMPTY_RESPONSE.value


async def test_provider_error_is_an_event_not_an_exception(tmp_path: Path) -> None:
    error = RateLimitError("slow", status=429)
    harness = build_harness(tmp_path, [TurnScript(error=error), TurnScript(error=error)])
    events = await harness.send("hello")

    errors = only(events, Error)
    assert errors
    assert len(harness.transport.requests()) == 2
    assert errors[0].payload.retryable is True  # type: ignore[union-attr]
    ended = only(events, SessionEnded)[0].payload
    assert isinstance(ended, SessionEnded)
    assert ended.reason == StopReason.PROVIDER_ERROR.value


async def test_retry_before_the_first_chunk_is_invisible_to_the_caller(tmp_path: Path) -> None:
    script = [TurnScript(error=RateLimitError("slow", status=429)), TurnScript(text="Recovered.")]
    harness = build_harness(tmp_path, script)
    events = await harness.send("hello")

    assert len(harness.transport.requests()) == 2
    assert not only(events, Error)
    assert only(events, SessionEnded)[0].payload.reason == StopReason.COMPLETED.value  # type: ignore[union-attr]


async def test_error_after_the_first_chunk_is_terminal(tmp_path: Path) -> None:
    script = [
        TurnScript(
            text="partial",
            error=RateLimitError("dropped", status=429),
            error_after_first_chunk=True,
        )
    ]
    harness = build_harness(tmp_path, script)
    events = await harness.send("hello")

    assert len(harness.transport.requests()) == 1
    assert only(events, Error)
    assert only(events, SessionEnded)[0].payload.reason == StopReason.PROVIDER_ERROR.value  # type: ignore[union-attr]


async def test_second_run_resumes_the_session(tmp_path: Path) -> None:
    harness = build_harness(tmp_path, [TurnScript(text="first"), TurnScript(text="second")])
    await harness.send("one")
    second = await harness.run("ses_test")
    assert second[0].type.value == "session.resumed"


async def test_interrupt_before_a_turn_ends_the_loop(tmp_path: Path) -> None:
    harness = build_harness(tmp_path, [TurnScript(text="unused")])
    await harness.loop.send("ses_test", "hello")
    harness.loop.interrupt("ses_test")
    events = await harness.run("ses_test")
    assert [event.type.value for event in events][-2:] == [
        "control.interrupted",
        "session.ended",
    ]
    assert only(events, SessionEnded)[0].payload.reason == StopReason.USER_INTERRUPT.value  # type: ignore[union-attr]


async def test_signal_interrupt_is_labelled_signal(tmp_path: Path) -> None:
    """Ctrl+C and `/stop` end the same way but must be distinguishable in the event log."""
    harness = build_harness(tmp_path, [TurnScript(text="unused")])
    await harness.loop.send("ses_test", "hello")
    harness.loop.interrupt("ses_test", by="signal")
    events = await harness.run("ses_test")

    interrupted = only(events, Interrupted)
    assert len(interrupted) == 1
    assert interrupted[0].payload.by == "signal"  # type: ignore[union-attr]
    assert only(events, SessionEnded)[0].payload.reason == StopReason.USER_INTERRUPT.value  # type: ignore[union-attr]


async def test_parallel_results_ordered(tmp_path: Path) -> None:
    """Even with several calls in one turn, terminal events follow request order (PLAN §5.5)."""
    calls = (
        ScriptedCall("todo_list", {"action": "write", "items": ["a"]}, call_id="cal_1"),
        ScriptedCall("todo_list", {"action": "write", "items": ["b"]}, call_id="cal_2"),
    )
    script = [TurnScript(tool_calls=calls), TurnScript(text="done")]
    harness = build_harness(tmp_path, script, approval=ApprovalPolicy(default="allow"))
    events = await harness.send("go")

    results = only(events, ToolResult)
    assert [event.payload.call_id for event in results] == ["cal_1", "cal_2"]  # type: ignore[union-attr]


async def test_tool_output_is_rendered(tmp_path: Path) -> None:
    """Tool content is model-facing text, never a Python `repr` of a dict (PLAN §7.8)."""
    (tmp_path / "a.txt").write_text("alpha\nbeta\n", encoding="utf-8")
    script = [
        TurnScript(
            tool_calls=(
                ScriptedCall("read_file", {"path": "a.txt"}, call_id="cal_1"),
                ScriptedCall(
                    "todo_list", {"action": "write", "items": ["plan"]}, call_id="cal_2"
                ),
            )
        ),
        TurnScript(text="done"),
    ]
    harness = build_harness(tmp_path, script, approval=ApprovalPolicy(default="allow"))
    events = await harness.send("go")

    results = only(events, ToolResult)
    assert len(results) == 2
    for result in results:
        assert "{'" not in result.payload.content  # type: ignore[union-attr]
    assert "     1\talpha" in results[0].payload.content  # type: ignore[union-attr]


def one_call(events: list[AgentEvent], payload_type: type) -> list[AgentEvent]:
    return only(events, payload_type)


def test_harness_helpers_are_wired() -> None:
    assert Harness.kinds
    assert StopReason.COMPLETED.success


@pytest.mark.parametrize("turns", [1, 2, 3])
async def test_event_sequence_is_gap_free_for_many_turns(tmp_path: Path, turns: int) -> None:
    script = [
        TurnScript(tool_calls=(ScriptedCall("todo_list", {"action": "read"}),))
        for _ in range(turns)
    ]
    script.append(TurnScript(text="done"))
    harness = build_harness(
        tmp_path,
        script,
        approval=ApprovalPolicy(default="allow"),
        budget=Budget(max_iterations=turns + 1),
    )
    events = await harness.send("go")
    assert_gap_free(events)
    assert_one_terminal_per_call(events)


def parallel_profile():
    """A window where the `coding` preset fits.

    The shipped fake profile is 8k and the resolver caps it at six tools, which drops
    `search_files`; a parallel batch scripted there would be a call the model was never offered, and
    the loop now refuses those (M5's enablement gate).
    """
    return wide_profile().model_copy(update={"parallel_tool_calls": True})


async def test_parallel_batch_emits_all_starts_before_any_result(tmp_path: Path) -> None:
    """With every call `concurrency_safe`, the turn runs as one batch (PLAN.md §5.5)."""
    (tmp_path / "a.txt").write_text("alpha\n", encoding="utf-8")
    (tmp_path / "b.txt").write_text("beta\n", encoding="utf-8")
    calls = (
        ScriptedCall("search_files", {"pattern": "alpha"}, call_id="cal_1"),
        ScriptedCall("search_files", {"pattern": "beta"}, call_id="cal_2"),
    )
    harness = build_harness(
        tmp_path,
        [TurnScript(tool_calls=calls), TurnScript(text="done")],
        profile=parallel_profile(),
        approval=ApprovalPolicy(default="allow"),
    )

    events = await harness.send("go")

    kinds = payload_kinds(events)
    starts = [index for index, kind in enumerate(kinds) if kind == "tool.started"]
    results = [index for index, kind in enumerate(kinds) if kind == "tool.result"]
    assert len(starts) == 2
    assert len(only(events, ToolStarted)) == 2
    assert max(starts) < min(results)
    assert [event.payload.call_id for event in only(events, ToolResult)] == ["cal_1", "cal_2"]  # type: ignore[union-attr]


async def test_one_unsafe_sibling_makes_the_turn_sequential(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("alpha\n", encoding="utf-8")
    calls = (
        ScriptedCall("search_files", {"pattern": "alpha"}, call_id="cal_1"),
        ScriptedCall("read_file", {"path": "a.txt"}, call_id="cal_2"),
    )
    harness = build_harness(
        tmp_path,
        [TurnScript(tool_calls=calls), TurnScript(text="done")],
        profile=parallel_profile(),
        approval=ApprovalPolicy(default="allow"),
    )

    events = await harness.send("go")

    kinds = payload_kinds(events)
    first_result = kinds.index("tool.result")
    second_start = kinds.index("tool.started", kinds.index("tool.started") + 1)
    assert first_result < second_start
    assert [event.payload.call_id for event in only(events, ToolResult)] == ["cal_1", "cal_2"]  # type: ignore[union-attr]


async def test_a_catalogued_tool_outside_the_resolved_set_is_refused(tmp_path: Path) -> None:
    """A tool the window dropped cannot be run by naming it (M5's enablement gate).

    The fake profile is 8k, where the resolver caps the tool set at six and drops `search_files`.
    The model was therefore never offered it; the loop must say so rather than execute a tool whose
    schema was withheld. This is also what makes a delegate read-only at the execution layer, not
    only at the schema layer.
    """
    (tmp_path / "a.txt").write_text("alpha\n", encoding="utf-8")
    harness = build_harness(
        tmp_path,
        [
            TurnScript(
                tool_calls=(ScriptedCall("search_files", {"pattern": "alpha"}, call_id="cal_1"),)
            ),
            TurnScript(text="done"),
        ],
        approval=ApprovalPolicy(default="allow"),
    )

    events = await harness.send("go")

    failures = [event.payload for event in only(events, ToolFailed)]
    assert failures, "the dropped tool must fail, not run"
    assert failures[0].error_code == "unavailable"  # type: ignore[union-attr]
    assert "not enabled for this preset" in failures[0].message  # type: ignore[union-attr]
    # The attempt is still one started/failed pair, so the event contract stays gap-free.
    assert [event.payload.name for event in only(events, ToolStarted)] == ["search_files"]  # type: ignore[union-attr]

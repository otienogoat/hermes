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
    SessionEnded,
    TextCompleted,
    ToolCallReady,
    ToolDenied,
    ToolFailed,
    ToolResult,
)
from hermes.llm.errors import RateLimitError
from hermes.llm.fake import ScriptedCall, TurnScript
from tests.helpers import Harness, build_harness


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

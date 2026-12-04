"""The CLI surface: one rendering case per event type, and no character the console cannot show.

The second half matters on this machine: the audited code page is 437, so a box-drawing tick or an
arrow is a mojibake character in the user's terminal (AGENTS.md §3).
"""

from __future__ import annotations

import io
import json
from datetime import UTC, datetime

import pytest
from rich.console import Console

from hermes.agent.approval import ApprovalOutcome
from hermes.core.events import (
    PAYLOADS,
    AgentEvent,
    ApprovalRequested,
    ContextCompacted,
    ContextOverflow,
    Error,
    EventPayload,
    EventType,
    FinishReason,
    Interrupted,
    ReasoningDelta,
    SessionEnded,
    SessionStarted,
    TextCompleted,
    TextDelta,
    ToolCallReady,
    ToolDenied,
    ToolFailed,
    ToolProgress,
    ToolResult,
    ToolStarted,
    TurnFinished,
    TurnStarted,
    Usage,
)
from hermes.surfaces.cli.console import make_console
from hermes.surfaces.cli.surface import CliSurface, event_line

NOW = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)

SAMPLES: dict[EventType, EventPayload] = {
    EventType.SESSION_STARTED: SessionStarted.create(
        model="fake/echo", surface="cli", cwd="C:/project", config_hash="abc"
    ),
    EventType.SESSION_RESUMED: PAYLOADS[EventType.SESSION_RESUMED](messages=4, last_seq=9),
    EventType.SESSION_ENDED: SessionEnded(
        reason="completed", iterations=2, duration_ms=1500, total_tokens=120
    ),
    EventType.TURN_STARTED: TurnStarted.create(
        iteration=1, message_count=2, tool_count=3, prompt_tokens_estimate=400
    ),
    EventType.TURN_FINISHED: TurnFinished(
        finish_reason=FinishReason.TOOL_CALLS, output_tokens=12
    ),
    EventType.REASONING_DELTA: ReasoningDelta(text="thinking", index=0),
    EventType.TEXT_DELTA: TextDelta.create(text="hello", index=0),
    EventType.TEXT_COMPLETED: TextCompleted(text="hello"),
    EventType.TOOL_CALL_READY: ToolCallReady.create(
        call_id="cal_1", name="read_file", raw_arguments='{"path":"a.txt"}'
    ),
    EventType.TOOL_STARTED: ToolStarted.create(
        call_id="cal_1", name="read_file", arguments_preview='{"path":"a.txt"}'
    ),
    EventType.TOOL_PROGRESS: ToolProgress(call_id="cal_1", message="scanning", fraction=0.5),
    EventType.TOOL_RESULT: ToolResult(
        call_id="cal_1",
        name="read_file",
        ok=True,
        content="data",
        truncated=False,
        duration_ms=8,
    ),
    EventType.TOOL_FAILED: ToolFailed(
        call_id="cal_1",
        name="read_file",
        error_code="not_found",
        message="no such file",
        retryable=False,
    ),
    EventType.TOOL_DENIED: ToolDenied(call_id="cal_1", name="terminal", reason="policy"),
    EventType.USAGE: Usage(
        prompt_tokens=10, completion_tokens=5, cached_tokens=0, cost_usd=None, source="provider"
    ),
    EventType.CONTEXT_COMPACTED: ContextCompacted(
        strategy="summarise",
        messages_before=40,
        messages_after=10,
        tokens_before=90_000,
        tokens_after=20_000,
        child_session_id="ses_child",
    ),
    EventType.CONTEXT_OVERFLOW: ContextOverflow(
        budget_tokens=1000, requested_tokens=1500, action="refuse"
    ),
    EventType.APPROVAL_REQUESTED: ApprovalRequested(
        call_id="cal_1",
        name="terminal",
        reason="destructive",
        preview="rm -rf build",
        options=("approve", "deny"),
    ),
    EventType.INTERRUPTED: Interrupted(by="user", phase="streaming"),
    EventType.ERROR: Error(code="transport", message="dropped", retryable=True),
}


def event(payload: EventPayload) -> AgentEvent:
    return AgentEvent.create(session_id="ses_1", turn_id="trn_1", seq=1, ts=NOW, payload=payload)


def console() -> tuple[Console, io.StringIO]:
    buffer = io.StringIO()
    return Console(file=buffer, width=100, force_terminal=False, no_color=True), buffer


def test_every_event_type_has_a_sample() -> None:
    assert set(SAMPLES) == set(EventType)


@pytest.mark.parametrize("event_type", list(EventType), ids=lambda item: item.value)
def test_every_event_type_renders(event_type: EventType) -> None:
    payload = SAMPLES[event_type]
    assert payload.type is event_type
    line = event_line(event(payload), show_reasoning=True)
    if event_type in {EventType.TEXT_COMPLETED}:
        assert line is None
        return
    assert line is not None


@pytest.mark.parametrize(
    "event_type",
    [item for item in EventType if item is not EventType.TEXT_COMPLETED],
    ids=lambda item: item.value,
)
def test_rendered_output_is_ascii(event_type: EventType) -> None:
    line = event_line(event(SAMPLES[event_type]), show_reasoning=True)
    assert line is not None
    assert line.isascii(), f"{event_type.value} renders non-ASCII text: {line!r}"


def test_reasoning_is_hidden_without_the_flag() -> None:
    payload = ReasoningDelta(text="secret", index=0)
    assert event_line(event(payload)) is None
    assert event_line(event(payload), show_reasoning=True) is not None


def test_text_completed_renders_nothing() -> None:
    assert event_line(event(TextCompleted(text="done"))) is None


def test_markup_in_model_output_is_escaped() -> None:
    line = event_line(event(TextDelta.create(text="[bold]not markup[/]", index=0)))
    assert line is not None
    assert "\\[bold]" in line


def test_tool_call_preview_is_truncated() -> None:
    payload = ToolCallReady.create(
        call_id="cal_1", name="read_file", raw_arguments="x" * 500
    )
    line = event_line(event(payload))
    assert line is not None
    assert "x" * 121 not in line


def test_failed_parse_is_shown_next_to_the_call() -> None:
    payload = ToolCallReady.create(
        call_id="cal_1", name="read_file", raw_arguments="{", parse_error="invalid json"
    )
    line = event_line(event(payload))
    assert line is not None
    assert "invalid json" in line


def test_unencodable_model_output_is_replaced_not_raised() -> None:
    """A tool result may contain any Unicode; the console must not end the turn with a traceback."""
    stream = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="strict")
    surface = CliSurface(make_console(stream), interactive=False)

    surface.render(event(TextDelta.create(text="emoji \U0001f600", index=0)))
    stream.flush()

    written = stream.buffer.getvalue().decode("cp1252")
    assert "emoji" in written
    assert "\U0001f600" not in written


def test_surface_writes_text_deltas_without_a_newline() -> None:
    captured, buffer = console()
    surface = CliSurface(captured, interactive=False)
    surface.render(event(TextDelta.create(text="hello", index=0)))
    surface.render(event(TextDelta.create(text=" world", index=1)))
    surface.render(event(TextCompleted(text="hello world")))
    assert buffer.getvalue() == "hello world"


def test_json_mode_emits_one_object_per_line_and_nothing_else() -> None:
    captured, buffer = console()
    surface = CliSurface(captured, interactive=False, output_json=True)
    payloads = (
        TextDelta.create(text="hi", index=0),
        TextCompleted(text="hi"),
        SAMPLES[EventType.SESSION_ENDED],
    )
    for payload in payloads:
        surface.render(event(payload))

    lines = buffer.getvalue().splitlines()
    assert len(lines) == len(payloads)
    decoded = [json.loads(line) for line in lines]
    assert [item["type"] for item in decoded] == [payload.type.value for payload in payloads]
    assert all("\x1b" not in line for line in lines)
    assert all(set(item) == {"event_id", "session_id", "turn_id", "seq", "ts", "type", "payload"}
               for item in decoded)


async def test_json_surface_is_non_interactive() -> None:
    surface = CliSurface(console()[0], interactive=False, output_json=True)
    assert surface.interactive is False
    denied = await surface.approve(SAMPLES[EventType.APPROVAL_REQUESTED])
    assert denied is ApprovalOutcome.DENIED
    assert await surface.ask("which?", ("a", "b")) is None


def test_surface_finishes_a_partial_line_before_a_tool_event() -> None:
    captured, buffer = console()
    surface = CliSurface(captured, interactive=False)
    surface.render(event(TextDelta.create(text="thinking", index=0)))
    surface.render(
        event(
            ToolResult(
                call_id="cal_1",
                name="read_file",
                ok=True,
                content="x",
                truncated=False,
                duration_ms=1,
            )
        )
    )
    output = buffer.getvalue()
    assert output.startswith("thinking\n")
    assert "read_file" in output


async def test_non_interactive_surface_denies_approval() -> None:
    captured, _ = console()
    surface = CliSurface(captured, interactive=False)
    request = ApprovalRequested(
        call_id="cal_1",
        name="terminal",
        reason="destructive",
        preview="rm",
        options=("approve", "deny"),
    )
    assert await surface.approve(request) is ApprovalOutcome.DENIED


async def test_non_interactive_surface_answers_no_question() -> None:
    captured, _ = console()
    surface = CliSurface(captured, interactive=False)
    assert await surface.ask("which file?", ("a.txt", "b.txt")) is None

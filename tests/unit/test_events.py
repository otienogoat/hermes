"""Events: closed registry, typed payloads, JSON round-trip, gap-free sequences."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from hermes.core.events import (
    PAYLOADS,
    AgentEvent,
    ApprovalRequested,
    Error,
    EventType,
    FinishReason,
    SessionEnded,
    SessionStarted,
    TextDelta,
    ToolCallReady,
    ToolResult,
    TurnFinished,
    Usage,
)
from hermes.core.result import Err, Ok
from hermes.session.store import InMemoryEventLog

NOW = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)


def test_registry_covers_every_event_type() -> None:
    assert set(PAYLOADS) == set(EventType)


def test_payload_types_match_registry_keys() -> None:
    for event_type, payload_cls in PAYLOADS.items():
        assert payload_cls.type is event_type


def test_envelope_carries_type_from_payload() -> None:
    event = AgentEvent.create(
        session_id="ses_1", turn_id=None, seq=1, ts=NOW,
        payload=SessionStarted.create(model="m", surface="cli", cwd="C:/p", config_hash="h"),
    )
    assert event.type is EventType.SESSION_STARTED
    assert event.event_id.startswith("evt_")


def test_seq_is_one_based() -> None:
    with pytest.raises(ValueError):
        AgentEvent.create(session_id="ses_1", turn_id=None, seq=0, ts=NOW, payload=SessionEnded(
            reason="completed", iterations=1, duration_ms=1, total_tokens=1
        ))


def test_round_trip_preserves_payload_values() -> None:
    original = AgentEvent.create(
        session_id="ses_1",
        turn_id="trn_1",
        seq=7,
        ts=NOW,
        payload=ToolResult(
            call_id="cal_1",
            name="read_file",
            ok=True,
            content="hello",
            truncated=False,
            duration_ms=3,
            artifacts=("a.txt", "b.txt"),
        ),
    )
    decoded = AgentEvent.from_json(original.to_json())
    assert isinstance(decoded, Ok)
    assert decoded.value.to_dict() == original.to_dict()
    assert decoded.value.payload == original.payload


def test_round_trip_preserves_tuples_and_enums() -> None:
    original = AgentEvent.create(
        session_id="ses_1",
        turn_id="trn_1",
        seq=1,
        ts=NOW,
        payload=TurnFinished(finish_reason=FinishReason.TOOL_CALLS, output_tokens=4),
    )
    decoded = AgentEvent.from_json(original.to_json())
    assert isinstance(decoded, Ok)
    payload = decoded.value.payload
    assert isinstance(payload, TurnFinished)
    assert payload.finish_reason == FinishReason.TOOL_CALLS
    assert payload.output_tokens == 4


def test_round_trip_restores_tuples_from_json_lists() -> None:
    original = AgentEvent.create(
        session_id="ses_1",
        turn_id="trn_1",
        seq=1,
        ts=NOW,
        payload=ApprovalRequested(
            call_id="cal_1",
            name="terminal",
            reason="destructive",
            preview="rm -rf",
            options=("approve", "deny"),
        ),
    )
    decoded = AgentEvent.from_json(original.to_json())
    assert isinstance(decoded, Ok)
    payload = decoded.value.payload
    assert isinstance(payload, ApprovalRequested)
    assert payload.options == ("approve", "deny")


def test_unknown_type_is_an_error_not_a_crash() -> None:
    decoded = AgentEvent.from_json('{"type":"nope","seq":1}')
    assert isinstance(decoded, Err)
    assert decoded.error.code in {"unknown_type", "invalid_envelope", "missing_payload"}


def test_invalid_json_is_an_error() -> None:
    decoded = AgentEvent.from_json("{not json")
    assert isinstance(decoded, Err)
    assert decoded.error.code == "invalid_json"


def test_mapping_payload_survives_round_trip() -> None:
    original = AgentEvent.create(
        session_id="ses_1",
        turn_id=None,
        seq=1,
        ts=NOW,
        payload=ToolCallReady.create(
            call_id="cal_1", name="read_file", raw_arguments='{"path":"a"}',
            arguments={"path": "a"},
        ),
    )
    decoded = AgentEvent.from_json(original.to_json())
    assert isinstance(decoded, Ok)
    payload = decoded.value.payload
    assert isinstance(payload, ToolCallReady)
    assert payload.arguments == {"path": "a"}


def test_error_payload_defaults_detail() -> None:
    payload = Error(code="transport", message="lost", retryable=False)
    assert payload.detail is None
    assert payload.to_dict()["detail"] is None


def test_usage_serialises_cost() -> None:
    payload = Usage(
        prompt_tokens=4, completion_tokens=2, cached_tokens=1, cost_usd=0.5, source="provider"
    )
    assert payload.to_dict()["cost_usd"] == 0.5


def test_text_delta_factory() -> None:
    payload = TextDelta.create(text="hi", index=2)
    assert payload.text == "hi"
    assert payload.index == 2


async def test_in_memory_log_rejects_gaps() -> None:
    log = InMemoryEventLog()
    event = AgentEvent.create(
        session_id="ses_1", turn_id=None, seq=2, ts=NOW,
        payload=SessionEnded(reason="completed", iterations=1, duration_ms=1, total_tokens=0),
    )
    with pytest.raises(ValueError, match="not gap-free"):
        await log.append(event)


async def test_in_memory_log_reads_after_seq() -> None:
    log = InMemoryEventLog()
    for seq in (1, 2, 3):
        await log.append(
            AgentEvent.create(
                session_id="ses_1", turn_id=None, seq=seq, ts=NOW,
                payload=SessionEnded(
                    reason="completed", iterations=1, duration_ms=1, total_tokens=0
                ),
            )
        )
    assert await log.last_seq("ses_1") == 3
    seen = [event.seq async for event in log.read("ses_1", after_seq=1)]
    assert seen == [2, 3]

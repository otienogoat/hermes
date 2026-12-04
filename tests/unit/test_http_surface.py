"""The HTTP surface without a server: fan-out, overflow, and the two pending futures."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime

from hermes.agent.approval import ApprovalOutcome
from hermes.core.events import AgentEvent, ApprovalRequested, EventPayload, TextDelta
from hermes.surfaces.base import ClarifyRequest, SurfaceCapabilities
from hermes.surfaces.http.surface import ApiServerSurface

NOW = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)


def event(payload: EventPayload) -> AgentEvent:
    return AgentEvent.create(session_id="ses_1", turn_id="trn_1", seq=1, ts=NOW, payload=payload)


def text_event(text: str) -> AgentEvent:
    return event(TextDelta.create(text=text, index=0))


async def test_render_fans_out_typed_frames() -> None:
    surface = ApiServerSurface()
    await surface.start("ses_1")
    subscriber = surface.subscribe()
    surface.render(text_event("hi"))

    frame = subscriber.queue.get_nowait()
    assert frame["frame"] == "event"
    assert frame["type"] == "model.text_delta"
    payload = frame["event"]
    assert isinstance(payload, dict)
    assert payload["seq"] == 1
    assert payload["session_id"] == "ses_1"


async def test_a_slow_subscriber_is_flagged_not_silently_truncated() -> None:
    surface = ApiServerSurface(queue_size=1)
    await surface.start("ses_1")
    subscriber = surface.subscribe()
    surface.render(text_event("one"))
    surface.render(text_event("two"))

    assert subscriber.overflowed is True
    assert subscriber.queue.qsize() == 1


async def test_clarify_round_trip() -> None:
    surface = ApiServerSurface()
    await surface.start("ses_1")
    request = ClarifyRequest(question="Which?", options=("a", "b"), question_id="cal_q")
    task = asyncio.create_task(surface.request_clarify(request))
    await asyncio.sleep(0)

    assert surface.answer_clarify("b", question_id="cal_q") is True
    answer = await task
    assert answer.answered is True
    assert answer.text == "b"
    assert answer.source == "http"


async def test_close_answers_a_pending_clarify_with_no_answer() -> None:
    surface = ApiServerSurface()
    await surface.start("ses_1")
    task = asyncio.create_task(
        surface.request_clarify(ClarifyRequest(question="Which?", question_id="cal_q"))
    )
    await asyncio.sleep(0)
    await surface.close()

    answer = await task
    assert answer.answered is False
    assert answer.source == "http"


async def test_close_denies_a_pending_approval() -> None:
    surface = ApiServerSurface()
    await surface.start("ses_1")
    request = ApprovalRequested(
        call_id="cal_1",
        name="terminal",
        reason="destructive",
        preview="echo hi",
        options=("approve", "deny"),
    )
    task = asyncio.create_task(surface.request_approval(request))
    await asyncio.sleep(0)
    await surface.close()

    assert await task is ApprovalOutcome.DENIED


async def test_a_question_after_the_last_subscriber_left_is_answered_immediately() -> None:
    """The disconnect may land between rendering the request and awaiting the future."""
    surface = ApiServerSurface()
    await surface.start("ses_1")
    surface.unsubscribe(surface.subscribe())
    surface.abandon_questions()

    answer = await surface.request_clarify(ClarifyRequest(question="Which?"))
    assert answer.answered is False
    assert answer.source == "http"
    assert await surface.request_approval(
        ApprovalRequested(
            call_id="cal_1",
            name="terminal",
            reason="destructive",
            preview="echo hi",
            options=("approve", "deny"),
        )
    ) is ApprovalOutcome.DENIED


async def test_a_reconnecting_client_rearms_questions() -> None:
    surface = ApiServerSurface()
    await surface.start("ses_1")
    surface.unsubscribe(surface.subscribe())
    surface.abandon_questions()
    surface.subscribe()

    task = asyncio.create_task(
        surface.request_approval(
            ApprovalRequested(
                call_id="cal_1",
                name="terminal",
                reason="destructive",
                preview="echo hi",
                options=("approve", "deny"),
            )
        )
    )
    await asyncio.sleep(0)
    assert surface.resolve_approval("cal_1", ApprovalOutcome.APPROVED) is True
    assert await task is ApprovalOutcome.APPROVED


async def test_approval_is_resolved_by_call_id() -> None:
    surface = ApiServerSurface()
    await surface.start("ses_1")
    request = ApprovalRequested(
        call_id="cal_1",
        name="terminal",
        reason="destructive",
        preview="echo hi",
        options=("approve", "deny"),
    )
    task = asyncio.create_task(surface.request_approval(request))
    await asyncio.sleep(0)

    assert surface.resolve_approval("cal_1", ApprovalOutcome.APPROVED) is True
    assert await task is ApprovalOutcome.APPROVED
    assert surface.resolve_approval("cal_1", ApprovalOutcome.DENIED) is False


async def test_capabilities_can_disable_questions() -> None:
    surface = ApiServerSurface(
        capabilities=SurfaceCapabilities(interactive=False, clarify=False, approval=False)
    )
    assert surface.capabilities.clarify is False
    assert await surface.approve(
        ApprovalRequested(
            call_id="cal_1",
            name="terminal",
            reason="destructive",
            preview="x",
            options=(),
        )
    ) is ApprovalOutcome.DENIED


async def test_events_reports_inbound_messages_until_close() -> None:
    surface = ApiServerSurface()
    await surface.start("ses_1")
    stream = surface.events()
    surface.accept_message("hello")
    await surface.close()

    kinds = [item.kind.value async for item in stream]
    assert kinds == ["user_message"]

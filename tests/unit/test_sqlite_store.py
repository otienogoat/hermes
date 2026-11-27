"""`SqliteSessionStore`: durable messages, gap-free events, bounded receipts.

The in-memory store proves the per-session isolation invariant in `test_session_store.py`; this file
makes the same contract hold across a real file and pins the three receipt bounds from PLAN.md §8.
No test touches the user's home directory: every database lives under `tmp_path`.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from hermes.core.clock import FakeClock
from hermes.core.events import AgentEvent, SessionStarted
from hermes.core.messages import (
    Message,
    Role,
    TextBlock,
    ToolCallBlock,
    ToolResultBlock,
)
from hermes.core.receipts import ProcessReceipt
from hermes.session.sqlite import (
    RECEIPT_MAX_BYTES,
    RECEIPT_MAX_ROWS,
    SqliteSessionStore,
)
from hermes.session.store import SessionMeta


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
async def store(tmp_path: Path, clock: FakeClock) -> AsyncIterator[SqliteSessionStore]:
    opened = SqliteSessionStore(tmp_path / "hermes.db", clock=clock)
    await opened.start()
    yield opened
    await opened.close()


def meta(session_id: str, clock: FakeClock) -> SessionMeta:
    return SessionMeta(
        session_id=session_id,
        model="fake/echo",
        cwd="C:/project",
        created_at=clock.now(),
    )


def started_event(seq: int, clock: FakeClock, session_id: str = "ses_a") -> AgentEvent:
    return AgentEvent.create(
        session_id=session_id,
        turn_id=None,
        seq=seq,
        ts=clock.now(),
        payload=SessionStarted.create(
            model="fake/echo", surface="cli", cwd="C:/project", config_hash="abc123"
        ),
    )


def receipt(
    receipt_id: str, started_at: datetime, *, output_bytes: int = 0
) -> ProcessReceipt:
    return ProcessReceipt(
        receipt_id=receipt_id,
        session_id="ses_a",
        command=f"run {receipt_id}",
        cwd="C:/project",
        started_at=started_at,
        output_bytes=output_bytes,
    )


async def test_messages_round_trip_and_stay_isolated(
    store: SqliteSessionStore, clock: FakeClock
) -> None:
    await store.create(meta("ses_a", clock))
    await store.create(meta("ses_b", clock))

    user = Message.user("read the file")
    assistant = Message.assistant(
        (
            TextBlock(text="calling read_file"),
            ToolCallBlock(
                call_id="cal_1",
                name="read_file",
                arguments={"path": "README.md"},
                raw_arguments='{"path":"README.md"}',
            ),
        )
    )
    result = Message.tool_result(
        ToolResultBlock(
            call_id="cal_1", name="read_file", content="# Hermes", ok=True
        )
    )
    for message in (user, assistant, result):
        await store.append_message("ses_a", message)
    await store.append_message("ses_b", Message.user("only in b"))

    assert await store.messages("ses_a") == (user, assistant, result)
    assert await store.messages("ses_b") == (Message.user("only in b"),)

    replayed = await store.messages("ses_a")
    assert replayed[1].tool_calls()[0].arguments == {"path": "README.md"}
    assert replayed[2].role is Role.TOOL
    assert replayed[2].name == "read_file"


async def test_messages_survive_close_and_reopen(tmp_path: Path, clock: FakeClock) -> None:
    path = tmp_path / "hermes.db"
    first = SqliteSessionStore(path, clock=clock)
    await first.start()
    await first.create(meta("ses_a", clock))
    await first.append_message("ses_a", Message.user("durable"))
    await first.close()

    second = SqliteSessionStore(path, clock=clock)
    await second.start()
    try:
        assert await second.messages("ses_a") == (Message.user("durable"),)
        assert await second.exists("ses_a")
    finally:
        await second.close()


async def test_events_are_gap_free_and_replay_from_a_seq(
    store: SqliteSessionStore, clock: FakeClock
) -> None:
    await store.create(meta("ses_a", clock))
    for seq in (1, 2, 3):
        await store.append(started_event(seq, clock))

    assert await store.last_seq("ses_a") == 3
    assert [event.seq for event in [item async for item in store.read("ses_a")]] == [1, 2, 3]

    tail = [item async for item in store.read("ses_a", after_seq=1)]
    assert [event.seq for event in tail] == [2, 3]
    assert tail[0].payload == SessionStarted.create(
        model="fake/echo", surface="cli", cwd="C:/project", config_hash="abc123"
    )

    with pytest.raises(ValueError, match="not gap-free"):
        await store.append(started_event(5, clock))


async def test_events_are_isolated_per_session(
    store: SqliteSessionStore, clock: FakeClock
) -> None:
    await store.create(meta("ses_a", clock))
    await store.create(meta("ses_b", clock))
    await store.append(started_event(1, clock, "ses_a"))
    await store.append(started_event(1, clock, "ses_b"))
    await store.append(started_event(2, clock, "ses_b"))

    assert await store.last_seq("ses_a") == 1
    assert await store.last_seq("ses_b") == 2
    assert [event.seq for event in [item async for item in store.read("ses_a")]] == [1]


async def test_record_finished_updates_the_same_row(
    store: SqliteSessionStore, clock: FakeClock
) -> None:
    created = receipt("rcp_1", clock.now())
    await store.record_started(created)

    clock.advance(5)
    await store.record_finished(
        "rcp_1", exit_code=0, output_bytes=42, finished_at=clock.now()
    )

    [row] = await store.receipts()
    assert row.receipt_id == "rcp_1"
    assert row.exit_code == 0
    assert row.output_bytes == 42
    assert row.finished_at == clock.now()


async def test_receipts_are_pruned_to_the_row_limit(
    store: SqliteSessionStore, clock: FakeClock
) -> None:
    for index in range(RECEIPT_MAX_ROWS + 5):
        await store.record_started(receipt(f"rcp_{index:03d}", clock.now()))
        clock.advance(1)

    rows = await store.receipts()
    assert len(rows) == RECEIPT_MAX_ROWS
    # Newest first: the five oldest ids were removed.
    assert rows[0].receipt_id == f"rcp_{RECEIPT_MAX_ROWS + 4:03d}"
    assert {row.receipt_id for row in rows}.isdisjoint(
        {f"rcp_{index:03d}" for index in range(5)}
    )


async def test_receipts_older_than_seven_days_are_dropped(
    store: SqliteSessionStore, clock: FakeClock
) -> None:
    old = clock.now() - timedelta(days=8)
    await store.record_started(receipt("rcp_old", old))
    await store.record_started(receipt("rcp_new", clock.now()))

    assert [row.receipt_id for row in await store.receipts()] == ["rcp_new"]


async def test_receipts_are_pruned_by_total_output_bytes(
    store: SqliteSessionStore, clock: FakeClock
) -> None:
    for index in range(3):
        await store.record_started(
            receipt(f"rcp_{index}", clock.now(), output_bytes=100_000)
        )
        clock.advance(1)

    rows = await store.receipts()
    assert len(rows) == 2
    assert sum(row.output_bytes for row in rows) <= RECEIPT_MAX_BYTES


async def test_the_newest_receipt_survives_even_when_it_alone_is_too_large(
    store: SqliteSessionStore, clock: FakeClock
) -> None:
    await store.record_started(
        receipt("rcp_big", clock.now(), output_bytes=RECEIPT_MAX_BYTES * 2)
    )

    assert [row.receipt_id for row in await store.receipts()] == ["rcp_big"]


async def test_operations_before_start_are_a_programmer_error(tmp_path: Path) -> None:
    closed = SqliteSessionStore(tmp_path / "hermes.db", clock=FakeClock())

    with pytest.raises(RuntimeError, match="start"):
        await closed.messages("ses_a")

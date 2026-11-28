"""Full-text recall over messages and events, plus the no-FTS5 fallback.

`session_search` is the M3 acceptance that a fact stated five sessions ago can be found again, so
these tests always seed more than one session and never rely on insertion order for the assertion.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from hermes.core.clock import FakeClock
from hermes.core.events import AgentEvent, ToolResult
from hermes.core.messages import Message
from hermes.session import sqlite as sqlite_module
from hermes.session.sqlite import SqliteSessionStore
from hermes.session.store import SessionMeta


async def open_store(path: Path) -> tuple[SqliteSessionStore, FakeClock]:
    clock = FakeClock()
    store = SqliteSessionStore(path, clock=clock)
    await store.start()
    return store, clock


async def new_session(store: SqliteSessionStore, clock: FakeClock, session_id: str) -> None:
    await store.create(
        SessionMeta(
            session_id=session_id,
            model="fake/echo",
            cwd="C:/project",
            created_at=clock.now(),
        )
    )


async def test_search_finds_a_fact_from_an_earlier_session(tmp_path: Path) -> None:
    store, clock = await open_store(tmp_path / "sessions.db")
    try:
        for index in range(1, 7):
            session_id = f"ses_{index}"
            await new_session(store, clock, session_id)
            clock.advance(60)
        await store.append_message("ses_1", Message.user("The deploy key lives in 1password."))

        hits = await store.search("deploy key")
        assert hits, "a message from five sessions ago must still be findable"
        assert hits[0].session_id == "ses_1"
        assert "1password" in hits[0].snippet
    finally:
        await store.close()


async def test_search_indexes_tool_results_not_deltas(tmp_path: Path) -> None:
    store, clock = await open_store(tmp_path / "sessions.db")
    try:
        await new_session(store, clock, "ses_a")
        result = ToolResult(
            call_id="cal_1",
            name="terminal",
            ok=True,
            content="collected 42 items",
            truncated=False,
            duration_ms=12,
        )
        await store.append(
            AgentEvent.create(
                session_id="ses_a",
                turn_id="trn_1",
                seq=1,
                ts=clock.now(),
                payload=result,
            )
        )

        hits = await store.search("collected 42")
        assert hits
        assert hits[0].kind.value == "event"
        assert hits[0].label == "tool.result"
    finally:
        await store.close()


async def test_punctuation_does_not_reach_the_match_parser(tmp_path: Path) -> None:
    store, _ = await open_store(tmp_path / "sessions.db")
    try:
        assert await store.search("!!! ??? ---") == ()
        assert await store.search("  ") == ()
    finally:
        await store.close()


async def test_limit_bounds_the_result_set(tmp_path: Path) -> None:
    store, clock = await open_store(tmp_path / "sessions.db")
    try:
        await new_session(store, clock, "ses_a")
        for index in range(5):
            await store.append_message("ses_a", Message.user(f"needle number {index}"))

        assert len(await store.search("needle", limit=2)) == 2
        assert len(await store.search("needle", limit=10)) == 5
    finally:
        await store.close()


async def test_search_degrades_when_fts5_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Python build without FTS5 must still answer, through the `LIKE` table."""
    monkeypatch.setattr(sqlite_module, "_enable_fts", lambda connection: False)
    store, clock = await open_store(tmp_path / "sessions.db")
    try:
        await new_session(store, clock, "ses_a")
        await store.append_message("ses_a", Message.user("the fallback path still finds this"))

        hits = await store.search("fallback")
        assert hits
        assert "fallback" in hits[0].snippet
    finally:
        await store.close()


async def test_list_sessions_reports_counts_newest_first(tmp_path: Path) -> None:
    store, clock = await open_store(tmp_path / "sessions.db")
    try:
        await new_session(store, clock, "ses_old")
        clock.advance(60)
        await new_session(store, clock, "ses_new")
        await store.append_message("ses_new", Message.user("hello"))

        summaries = await store.list_sessions()
        assert [summary.meta.session_id for summary in summaries] == ["ses_new", "ses_old"]
        assert summaries[0].message_count == 1
        assert summaries[0].event_count == 0
    finally:
        await store.close()


async def test_search_survives_reopen(tmp_path: Path) -> None:
    path = tmp_path / "sessions.db"
    first, clock = await open_store(path)
    try:
        await new_session(first, clock, "ses_a")
        await first.append_message("ses_a", Message.user("persisted through restart"))
    finally:
        await first.close()

    second, _ = await open_store(path)
    try:
        hits = await second.search("persisted")
        assert hits and hits[0].session_id == "ses_a"
    finally:
        await second.close()


async def test_an_unindexed_database_is_backfilled_on_open(tmp_path: Path) -> None:
    """An M2 database has messages and events but no index rows; opening it in M3 must fix that."""
    path = tmp_path / "sessions.db"
    first, clock = await open_store(path)
    try:
        await new_session(first, clock, "ses_old")
        await first.append_message("ses_old", Message.user("the release checklist lives in docs"))
    finally:
        await first.close()

    # Simulate the pre-M3 file: the rows exist, the index does not.
    raw = sqlite3.connect(str(path))
    try:
        table = "search_index" if raw.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE name = 'search_index'"
        ).fetchone()[0] else "search_fallback"
        raw.execute(f"DELETE FROM {table}")
        raw.commit()
    finally:
        raw.close()

    reopened, _ = await open_store(path)
    try:
        hits = await reopened.search("release checklist")
        assert hits, "an unindexed message must be backfilled when the store opens"
        assert hits[0].session_id == "ses_old"
    finally:
        await reopened.close()

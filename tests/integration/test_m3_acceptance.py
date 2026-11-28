"""M3 acceptance (PLAN.md §0.5): memory and sessions survive a restart.

Four claims, each expressed through the real composition root or the real store, with only the model
scripted:

1. restart preserves a session;
2. `MEMORY.md` regenerates byte-identically from the database;
3. `session_search` finds a fact stated five sessions ago;
4. replay of a recorded session reproduces its event stream byte-for-byte.
"""

from __future__ import annotations

from pathlib import Path

from hermes.core.clock import SystemClock
from hermes.core.events import EventType
from hermes.core.messages import Message, Role
from hermes.main import Runtime, build
from hermes.memory.render import write_projections
from hermes.memory.sqlite import SqliteMemoryStore
from hermes.memory.store import MemoryDoc
from hermes.session.sqlite import SqliteSessionStore
from hermes.session.store import SessionMeta
from hermes.tools.builtin.session_search import SessionSearch, SessionSearchArgs
from tests.helpers import config_for, expect_ok, tool_context


async def drain(runtime: Runtime, session_id: str) -> None:
    async for _ in runtime.loop.run(session_id):
        pass


async def test_session_survives_a_restart(tmp_path: Path) -> None:
    config = config_for(tmp_path)
    runtime = expect_ok(
        await build(config, cwd=tmp_path, profile_name="fake", interactive=False)
    )
    session_id = runtime.session_id
    await runtime.loop.send(session_id, "remember the number 41")
    await drain(runtime, session_id)
    await runtime.close()

    reopened = SqliteSessionStore(config.session.db_path, clock=SystemClock())
    await reopened.start()
    try:
        messages = await reopened.messages(session_id)
        assert any(
            message.role is Role.USER and "41" in message.text() for message in messages
        ), "the user message did not survive the restart"

        events = [event async for event in reopened.read(session_id)]
        assert events, "no events survived the restart"
        assert events[0].type is EventType.SESSION_STARTED
        assert [event.seq for event in events] == list(range(1, len(events) + 1))
    finally:
        await reopened.close()


async def test_memory_projection_is_reproducible_after_a_restart(tmp_path: Path) -> None:
    db_path = tmp_path / "hermes.db"
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"

    first = SqliteMemoryStore(db_path, clock=SystemClock())
    await first.start()
    try:
        await first.put(MemoryDoc.MEMORY, "build", 'pytest -m "not live and not slow"')
        await first.put(MemoryDoc.MEMORY, "lint", "ruff check src tests")
        await write_projections(first, first_dir)
    finally:
        await first.close()

    second = SqliteMemoryStore(db_path, clock=SystemClock())
    await second.start()
    try:
        await write_projections(second, second_dir)
    finally:
        await second.close()

    assert (first_dir / "MEMORY.md").read_bytes() == (second_dir / "MEMORY.md").read_bytes()
    assert (first_dir / "MEMORY.md").read_text(encoding="utf-8").count("## ") == 2


async def test_session_search_finds_a_fact_from_five_sessions_ago(tmp_path: Path) -> None:
    store = SqliteSessionStore(tmp_path / "hermes.db", clock=SystemClock())
    await store.start()
    try:
        for index in range(1, 7):
            await store.create(
                SessionMeta(
                    session_id=f"ses_{index}",
                    model="fake/echo",
                    cwd=str(tmp_path),
                    created_at=SystemClock().now(),
                )
            )
        await store.append_message(
            "ses_1", Message.user("The staging deploy key is in the shared 1password vault.")
        )

        ctx = tool_context(tmp_path, recall=store)
        result = await SessionSearch().run(
            ctx, SessionSearchArgs(query="deploy key vault", limit=5)
        )

        assert result.ok
        assert "ses_1" in result.content
        assert "1password" in result.content
    finally:
        await store.close()


async def test_replay_reproduces_the_recorded_events(tmp_path: Path) -> None:
    config = config_for(tmp_path)
    runtime = expect_ok(
        await build(config, cwd=tmp_path, profile_name="fake", interactive=False)
    )
    session_id = runtime.session_id
    await runtime.loop.send(session_id, "hello")
    emitted = [event async for event in runtime.loop.run(session_id)]
    await runtime.close()

    store = SqliteSessionStore(config.session.db_path, clock=SystemClock())
    await store.start()
    try:
        replayed = [event async for event in store.read(session_id)]
    finally:
        await store.close()

    expected = "".join(event.to_json() + "\n" for event in emitted)
    actual = "".join(event.to_json() + "\n" for event in replayed)
    assert actual == expected, "replay drifted from the emitted event stream"

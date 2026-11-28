"""`hermes sessions list|show|replay`: the read side of the durable store (PLAN.md M3).

`replay --format json` is the one output with a hard contract: it must be byte-comparable with an
event snapshot, which is why the test compares strings rather than parsed dicts.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from click.testing import CliRunner, Result

from hermes.config.defaults import DEFAULT_CONFIG_YAML
from hermes.core.clock import FakeClock
from hermes.core.events import AgentEvent, TextDelta
from hermes.core.messages import Message, TextBlock
from hermes.main import main
from hermes.session.sqlite import SqliteSessionStore
from hermes.session.store import SessionMeta

SESSION = "ses_m3_cli"


def write_config(tmp_path: Path) -> Path:
    path = tmp_path / "config.yaml"
    db_path = (tmp_path / "hermes.db").as_posix()
    path.write_text(
        DEFAULT_CONFIG_YAML.replace(
            '  db_path: "~/.hermes/hermes.db"', f'  db_path: "{db_path}"'
        ),
        encoding="utf-8",
    )
    return path


async def seed(tmp_path: Path) -> tuple[AgentEvent, ...]:
    """One session with two messages and two events, written by the real store."""
    clock = FakeClock()
    store = SqliteSessionStore(tmp_path / "hermes.db", clock=clock)
    await store.start()
    try:
        await store.create(
            SessionMeta(
                session_id=SESSION,
                model="fake/echo",
                cwd=str(tmp_path),
                created_at=clock.now(),
            )
        )
        await store.append_message(SESSION, Message.user("what is the build command?"))
        await store.append_message(
            SESSION, Message.assistant((TextBlock(text="pytest -m 'not live'"),))
        )
        # Deltas, not TextCompleted: that is what a recorded turn actually contains, and the CLI
        # surface renders deltas (TextCompleted would double-print the same text live).
        events = (
            AgentEvent.create(
                session_id=SESSION,
                turn_id="trn_1",
                seq=1,
                ts=clock.now(),
                payload=TextDelta(text="hello", index=0),
            ),
            AgentEvent.create(
                session_id=SESSION,
                turn_id="trn_1",
                seq=2,
                ts=clock.now(),
                payload=TextDelta(text=" world", index=1),
            ),
        )
        for event in events:
            await store.append(event)
        return events
    finally:
        await store.close()


def invoke(config_path: Path, *args: str) -> Result:
    return CliRunner().invoke(main, ["sessions", *args, "--config", str(config_path)])


def test_list_on_an_empty_database_is_not_an_error(tmp_path: Path) -> None:
    result = invoke(write_config(tmp_path), "list")
    assert result.exit_code == 0, result.output
    assert "no sessions recorded yet" in result.output


def test_list_shows_the_full_session_id_and_counts(tmp_path: Path) -> None:
    asyncio.run(seed(tmp_path))
    result = invoke(write_config(tmp_path), "list")

    assert result.exit_code == 0, result.output
    # The id is copy-pasteable: a truncated id cannot be passed to `show` or `replay`.
    assert SESSION in result.output
    assert "fake/echo" in result.output
    assert "2" in result.output


def test_show_prints_the_transcript(tmp_path: Path) -> None:
    asyncio.run(seed(tmp_path))
    result = invoke(write_config(tmp_path), "show", SESSION)

    assert result.exit_code == 0, result.output
    assert "user" in result.output and "what is the build command?" in result.output
    assert "assistant" in result.output and "pytest -m 'not live'" in result.output


def test_show_of_an_unknown_session_exits_1(tmp_path: Path) -> None:
    result = invoke(write_config(tmp_path), "show", "ses_missing")
    assert result.exit_code == 1
    assert "unknown session" in result.output


def test_replay_json_is_one_event_per_line_and_matches_to_json(tmp_path: Path) -> None:
    events = asyncio.run(seed(tmp_path))
    result = invoke(write_config(tmp_path), "replay", SESSION)

    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert len(lines) == len(events)
    assert lines == [event.to_json() for event in events]
    assert json.loads(lines[0])["seq"] == 1


def test_replay_text_goes_through_the_surface(tmp_path: Path) -> None:
    asyncio.run(seed(tmp_path))
    result = invoke(write_config(tmp_path), "replay", SESSION, "--format", "text")

    assert result.exit_code == 0, result.output
    assert "hello" in result.output and "world" in result.output
    assert not result.output.startswith("{"), "text format must not emit JSON"


def test_replay_of_an_unknown_session_exits_1(tmp_path: Path) -> None:
    result = invoke(write_config(tmp_path), "replay", "ses_missing")
    assert result.exit_code == 1
    assert "unknown session" in result.output

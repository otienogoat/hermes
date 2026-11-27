"""One live provider call: does the real transport still speak the loop's language?

Excluded from CI by the `live` marker. Run it deliberately:

    pytest -m live

The key is read by `hermes.config.loader` (which loads `.env`) and handed to the transport as an
argument; this test never touches `os.environ` and never prints the key. A missing key, or a
free-tier rate limit, skips with a reason instead of failing the build.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from hermes.config.loader import api_key_for, load_config
from hermes.config.models import SessionConfig
from hermes.core.events import (
    AgentEvent,
    SessionEnded,
    ToolCallReady,
    ToolResult,
)
from hermes.core.events import (
    Error as ErrorPayload,
)
from hermes.core.result import Err
from hermes.main import build

pytestmark = [pytest.mark.live, pytest.mark.timeout(180)]

SKIP_ERRORS = frozenset({"rate_limit", "auth_error", "server_error", "timeout", "connection"})

PROMPT = (
    "Call the todo_list tool now with this exact JSON object: "
    '{"action": "write", "items": ["live check"]}. '
    "Do not answer in prose; make the tool call."
)


async def test_live_tool_call_reaches_the_loop(tmp_path: Path) -> None:
    config_result = load_config()
    if isinstance(config_result, Err):
        pytest.skip(f"config could not be loaded: {config_result.error.code}")
    config = config_result.value

    profile = config.profile("main")
    key_result = api_key_for(profile)
    if isinstance(key_result, Err):
        pytest.skip(
            f"{profile.api_key_env} is not set; put it in .env to run the live test"
        )
    if profile.transport != "openrouter":
        pytest.skip(
            f"profile 'main' uses transport {profile.transport!r}; live test needs openrouter"
        )

    # Never write the user's real session database from a test.
    config = config.model_copy(
        update={"session": SessionConfig(db_path=tmp_path / "hermes.db")}
    )

    runtime_result = await build(
        config, cwd=tmp_path, profile_name="main", interactive=False
    )
    if isinstance(runtime_result, Err):
        if runtime_result.error.code == "missing_api_key":
            pytest.skip("OPENROUTER_API_KEY is not set; live test skipped")
        pytest.fail(f"build failed: {runtime_result.error.render()}")
    runtime = runtime_result.value

    try:
        await runtime.loop.send(runtime.session_id, PROMPT)
        async with asyncio.timeout(170):
            events: list[AgentEvent] = [
                event async for event in runtime.loop.run(runtime.session_id)
            ]

        errors = [event.payload for event in events if isinstance(event.payload, ErrorPayload)]
        for payload in errors:
            if payload.code in SKIP_ERRORS:
                pytest.skip(f"provider unavailable ({payload.code}); live test skipped")

        calls = [event.payload for event in events if isinstance(event.payload, ToolCallReady)]
        results = [event.payload for event in events if isinstance(event.payload, ToolResult)]
        assert calls, (
            f"model made no tool call; events: {[event.type.value for event in events]}"
        )
        assert any(call.name == "todo_list" for call in calls)
        assert any(result.name == "todo_list" and result.ok for result in results)

        ended = [event.payload for event in events if isinstance(event.payload, SessionEnded)]
        assert ended, "loop produced no SESSION_ENDED event"
    finally:
        await runtime.close()

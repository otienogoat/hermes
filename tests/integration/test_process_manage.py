"""`process_manage` end to end: a real background PowerShell session.

The backend's own start/poll/wait/log/kill contract is covered by `test_windows_terminal.py`. These
assert the tool adapter and the one lifecycle rule that matters: `AgentLoop.close()` must kill a
process tree the tool started, or a model could leak a server past the session.
"""

from __future__ import annotations

import asyncio
import shutil
from pathlib import Path

import pytest

from hermes.agent.approval import ApprovalPolicy
from hermes.config.models import ToolConfig
from hermes.llm.fake import ScriptedCall, TurnScript
from hermes.tools.builtin.process_manage import BACKEND_STATE_KEY, ProcessManage, ProcessManageArgs
from hermes.tools.terminal.base import TerminalBackend
from tests.helpers import build_harness, tool_context, wide_profile

pytestmark = [
    pytest.mark.windows,
    pytest.mark.timeout(120),
    pytest.mark.skipif(
        not shutil.which("powershell"),
        reason="PowerShell 5.1 is required for the process_manage suite",
    ),
]


async def test_start_poll_wait_log_kill_round_trip(tmp_path: Path) -> None:
    ctx = tool_context(tmp_path, config=ToolConfig(shell="powershell"))
    tool = ProcessManage()

    started = await tool.run(
        ctx,
        ProcessManageArgs(action="start", command="Start-Sleep 1; Write-Output done"),
    )
    assert started.ok
    session = started.metadata["session"]

    polled = await tool.run(ctx, ProcessManageArgs(action="poll", session=session))
    assert polled.ok

    waited = await tool.run(
        ctx, ProcessManageArgs(action="wait", session=session, timeout_s=20)
    )
    assert waited.ok
    assert "done" in waited.content

    logged = await tool.run(ctx, ProcessManageArgs(action="log", session=session))
    assert logged.ok
    assert "done" in logged.content

    killed = await tool.run(ctx, ProcessManageArgs(action="kill", session=session))
    assert killed.ok

    backend = ctx.state[BACKEND_STATE_KEY]
    assert isinstance(backend, TerminalBackend)
    await backend.close()


async def test_loop_close_kills_a_background_tree(tmp_path: Path) -> None:
    started = tmp_path / "started.txt"
    marker = tmp_path / "marker.txt"
    command = (
        f"Set-Content -LiteralPath '{started}' -Value x; "
        "Start-Sleep 4; "
        f"Set-Content -LiteralPath '{marker}' -Value leaked"
    )
    script = [
        TurnScript(
            tool_calls=(
                ScriptedCall(
                    "process_manage",
                    {"action": "start", "command": command},
                    call_id="cal_1",
                ),
            )
        ),
        TurnScript(text="done"),
    ]
    harness = build_harness(
        tmp_path,
        script,
        approval=ApprovalPolicy(default="allow"),
        profile=wide_profile(),
    )
    await harness.send("start it")

    for _ in range(100):
        if started.exists():
            break
        await asyncio.sleep(0.1)
    assert started.exists(), "the background command never started, so cleanup was not exercised"

    await harness.loop.close()
    await asyncio.sleep(5.0)

    assert not marker.exists(), "loop.close() left the background process tree alive"

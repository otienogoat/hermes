"""The shared remote lifecycle, exercised without ssh or docker.

`RemoteTerminalBackend` is the part SSH and Docker inherit: one-shot runs, background sessions,
timeout, tree kill, output bounding. A subclass whose argv is this interpreter's own `-c` runs the
same code paths a real backend would, so a regression here is caught on a machine with neither
daemon (AGENTS.md §3: Docker is absent, sshd is absent).
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

from hermes.core.clock import FakeClock
from hermes.core.logging import NullLogger
from hermes.tools.sandbox import RootedPathPolicy
from hermes.tools.terminal.base import UnknownTerminalSession
from hermes.tools.terminal.remote import RemoteTerminalBackend


class PythonBackend(RemoteTerminalBackend):
    name = "test"
    binary = "python"

    def argv(self, command: str, *, cwd: Path, session_id: str) -> list[str]:
        return [sys.executable, "-c", command]


def backend(root: Path) -> PythonBackend:
    return PythonBackend(
        sandbox=RootedPathPolicy(root),
        clock=FakeClock(),
        logger=NullLogger(),
    )


async def test_run_captures_stdout_and_exit_code(tmp_path: Path) -> None:
    result = await backend(tmp_path).run("print('hi')", cwd=tmp_path)

    assert result.ok
    assert result.stdout.strip() == "hi"
    assert result.exit_code == 0


async def test_a_non_zero_exit_is_a_result_not_an_exception(tmp_path: Path) -> None:
    result = await backend(tmp_path).run("import sys; sys.exit(3)", cwd=tmp_path)

    assert not result.ok
    assert result.exit_code == 3


async def test_timeout_kills_the_process_and_says_so(tmp_path: Path) -> None:
    result = await backend(tmp_path).run("import time; time.sleep(30)", cwd=tmp_path, timeout_s=0.5)

    assert result.timed_out
    assert not result.ok


async def test_output_is_bounded_and_marked(tmp_path: Path) -> None:
    result = await backend(tmp_path).run(
        "print('x' * 5000)", cwd=tmp_path, max_output_bytes=100
    )

    assert result.truncated
    assert result.output_bytes > 100
    assert len(result.stdout.encode("utf-8")) <= 100


async def test_a_cwd_outside_the_project_is_refused_before_spawning(tmp_path: Path) -> None:
    outside = tmp_path.parent

    result = await backend(tmp_path).run("print('nope')", cwd=outside)

    assert result.exit_code == 126
    assert "escapes the project root" in result.stderr


async def test_start_poll_log_wait_and_kill(tmp_path: Path) -> None:
    subject = backend(tmp_path)
    session = await subject.start(
        "import time; print('tick', flush=True); time.sleep(30)", cwd=tmp_path
    )

    assert await subject.poll(session) is None
    await asyncio.sleep(0.3)
    assert "tick" in await subject.log(session)

    killed = await subject.kill(session)
    assert killed.session_id == session
    with pytest.raises(UnknownTerminalSession):
        await subject.poll(session)


async def test_wait_returns_the_background_exit_code(tmp_path: Path) -> None:
    subject = backend(tmp_path)
    session = await subject.start("import sys; sys.exit(7)", cwd=tmp_path)

    result = await subject.wait(session, timeout_s=20)

    assert result.exit_code == 7
    assert result.session_id == session


async def test_close_kills_every_live_session(tmp_path: Path) -> None:
    subject = backend(tmp_path)
    first = await subject.start("import time; time.sleep(30)", cwd=tmp_path)
    second = await subject.start("import time; time.sleep(30)", cwd=tmp_path)

    await subject.close()

    for session in (first, second):
        with pytest.raises(UnknownTerminalSession):
            await subject.poll(session)

"""SSH acceptance (PLAN.md §12 M5): the local matrix, re-run against `localhost`.

The point is not to test OpenSSH. It is that the *backend contract* holds when the process on the
other side of the pipe is remote: same result shape, same non-zero-exit rule, same tree kill, same
background session ids. A machine without an sshd — this one — skips; the contract itself is covered
unconditionally by `tests/unit/test_remote_backend.py`.

Set `HERMES_SSH_TARGET` to test a real host instead of localhost; the project directory must exist
at the same absolute path there, because the backend sends `cd <cwd> && <command>`.
"""

from __future__ import annotations

import functools
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from hermes.core.clock import SystemClock
from hermes.core.logging import NullLogger
from hermes.tools.sandbox import RootedPathPolicy
from hermes.tools.terminal.ssh import SshTerminalBackend

TARGET = os.environ.get("HERMES_SSH_TARGET", "localhost")


@functools.lru_cache(maxsize=1)
def ssh_reachable() -> bool:
    """Probe once per session: the client exists *and* a batch-mode connection succeeds."""
    if shutil.which("ssh") is None:
        return False
    argv = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=3",
        "-o",
        "StrictHostKeyChecking=accept-new",
        TARGET,
        "true",
    ]
    try:
        completed = subprocess.run(
            argv, capture_output=True, timeout=20, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return completed.returncode == 0


pytestmark = pytest.mark.skipif(
    not ssh_reachable(), reason=f"no reachable SSH daemon at {TARGET} (set HERMES_SSH_TARGET)"
)


def backend(root: Path) -> SshTerminalBackend:
    return SshTerminalBackend(
        target=TARGET,
        sandbox=RootedPathPolicy(root),
        clock=SystemClock(),
        logger=NullLogger(),
    )


async def test_run_returns_stdout_and_exit_code(tmp_path: Path) -> None:
    result = await backend(tmp_path).run("echo hello-ssh", cwd=tmp_path, timeout_s=30)

    assert result.ok
    assert "hello-ssh" in result.stdout


async def test_a_non_zero_exit_is_a_result(tmp_path: Path) -> None:
    result = await backend(tmp_path).run("exit 4", cwd=tmp_path, timeout_s=30)

    assert not result.ok
    assert result.exit_code == 4


async def test_timeout_kills_the_remote_command(tmp_path: Path) -> None:
    result = await backend(tmp_path).run("sleep 30", cwd=tmp_path, timeout_s=1)

    assert result.timed_out
    assert not result.ok


@pytest.mark.skipif(os.name == "nt", reason="the remote shell is POSIX; cwd syntax differs")
async def test_cwd_is_honoured(tmp_path: Path) -> None:
    marker = tmp_path / "marker.txt"
    marker.write_text("here", encoding="utf-8")

    result = await backend(tmp_path).run("pwd", cwd=tmp_path, timeout_s=30)

    assert result.ok
    assert tmp_path.as_posix() in result.stdout


async def test_background_session_start_poll_wait_and_kill(tmp_path: Path) -> None:
    subject = backend(tmp_path)
    session = await subject.start("echo tick; sleep 30", cwd=tmp_path)

    assert await subject.poll(session) is None
    killed = await subject.kill(session)
    assert killed.session_id == session


async def test_output_is_bounded(tmp_path: Path) -> None:
    result = await backend(tmp_path).run(
        "i=0; while [ $i -lt 2000 ]; do echo xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx; i=$((i+1)); done",
        cwd=tmp_path,
        timeout_s=30,
        max_output_bytes=512,
    )

    assert result.ok
    assert result.truncated
    assert len(result.stdout.encode("utf-8")) <= 512


async def test_a_missing_remote_directory_is_a_non_zero_exit(tmp_path: Path) -> None:
    result = await backend(tmp_path).run(
        "true", cwd=tmp_path / "does-not-exist", timeout_s=30
    )

    # Checked locally before ssh is started, so a bad cwd costs no round trip.
    assert result.exit_code == 127
    assert "does not exist" in result.stderr

"""The Docker `execute_code` boundary, exercised against a real daemon when one exists.

The unit suite pins the argv; this file proves the flags actually do what they claim: the project
is readable but not writable, the rest of the host is not mounted, and the container has no
network. It is marked `slow` because the first run may pull the image.

`DockerPolicy` targets Linux containers (`--read-only`, `tmpfs`); Windows containers reject those
flags, so the tests skip on `win32` whether or not a daemon is present (GitHub's Windows runners
have one, but it runs Windows containers). Elsewhere a missing daemon is a skip locally and a
failure on Linux CI, so a green Linux run is positive evidence that the boundary executed.
"""

from __future__ import annotations

import functools
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from hermes.config.loader import environment
from hermes.core.clock import SystemClock
from hermes.core.logging import NullLogger
from hermes.tools.code.docker_policy import DockerPolicy
from hermes.tools.code.policy import CodeRequest, CodeResult

IMAGE = "python:3.12-slim"
TIMEOUT_S = 180.0

pytestmark = pytest.mark.slow


@functools.lru_cache(maxsize=1)
def docker_ready() -> bool:
    """The client must exist *and* the daemon must answer; a missing daemon is a skip."""
    if shutil.which("docker") is None:
        return False
    try:
        completed = subprocess.run(
            ["docker", "info", "--format", "{{.ServerVersion}}"],
            capture_output=True,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return completed.returncode == 0


@pytest.fixture(autouse=True)
def require_docker() -> None:
    # DockerPolicy passes Linux-container flags (--read-only, tmpfs); Windows containers reject
    # them, so these tests only make sense against a Linux Docker engine.
    if sys.platform == "win32":
        pytest.skip("DockerPolicy targets Linux containers, not Windows containers")
    if docker_ready():
        return
    # A skipped boundary is not evidence. Linux CI must provide the daemon.
    if environment().get("CI") and sys.platform.startswith("linux"):
        pytest.fail("Docker is required in Linux CI, but no daemon answered")
    pytest.skip("no reachable Docker daemon")


@pytest.fixture
def policy() -> DockerPolicy:
    return DockerPolicy(image=IMAGE, clock=SystemClock(), logger=NullLogger())


async def run(policy: DockerPolicy, code: str, project: Path) -> CodeResult:
    return await policy.run(CodeRequest(code=code, cwd=project, timeout_s=TIMEOUT_S))


READ_AND_WRITE = """\
from pathlib import Path

print(Path("/workspace/answer.txt").read_text(encoding="utf-8").strip())
try:
    Path("/workspace/new.txt").write_text("nope", encoding="utf-8")
except OSError:
    print("write-denied")
"""

NETWORK = """\
import socket

try:
    socket.create_connection(("example.com", 80), timeout=3)
except OSError:
    print("network-denied")
else:
    raise SystemExit("network was reachable")
"""


async def test_the_project_is_readable_but_not_writable(
    policy: DockerPolicy, tmp_path: Path
) -> None:
    (tmp_path / "answer.txt").write_text("42\n", encoding="utf-8")

    result = await run(policy, READ_AND_WRITE, tmp_path)

    assert result.backend == f"docker:{IMAGE}"
    assert result.result.ok, result.result.stderr
    assert "42" in result.result.stdout
    assert "write-denied" in result.result.stdout
    assert not (tmp_path / "new.txt").exists()


async def test_the_container_has_no_network(policy: DockerPolicy, tmp_path: Path) -> None:
    result = await run(policy, NETWORK, tmp_path)

    assert result.result.ok, result.result.stderr
    assert "network-denied" in result.result.stdout


async def test_a_host_file_outside_the_project_is_not_mounted(
    policy: DockerPolicy, tmp_path: Path
) -> None:
    secret = tmp_path.parent / "host-secret.txt"
    secret.write_text("top-secret", encoding="utf-8")
    code = f"""\
from pathlib import Path

try:
    print(Path({str(secret)!r}).read_text(encoding="utf-8"))
except OSError:
    print("outside-denied")
"""

    result = await run(policy, code, tmp_path)

    assert result.result.ok, result.result.stderr
    assert "outside-denied" in result.result.stdout
    assert "top-secret" not in result.result.stdout

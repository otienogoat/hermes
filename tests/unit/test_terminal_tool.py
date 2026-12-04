"""`terminal` tool: spec, shell resolution, availability, and the approval subject.

Command execution is exercised in `tests/integration/test_terminal_tool.py`; this file pins the
decisions that do not need a child process.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from hermes.agent.loop import _approval_subject
from hermes.core.result import Err, Result
from hermes.tools.builtin.terminal import Terminal, TerminalArgs
from hermes.tools.catalog import FakeProbe
from hermes.tools.spec import ToolErrorCode, ToolFailure
from hermes.tools.terminal import local
from hermes.tools.terminal.base import TerminalBackend
from hermes.tools.terminal.local import resolve_shell
from tests.helpers import tool_context


def test_spec_is_destructive_and_subject_is_the_command() -> None:
    spec = Terminal.spec

    assert spec.approval.value == "destructive"
    assert spec.subject == "command"
    assert spec.concurrency_safe is False
    assert spec.idempotent is False
    properties = spec.json_schema()["properties"]
    assert isinstance(properties, dict)
    assert "command" in properties


def test_resolve_shell_honours_an_explicit_choice() -> None:
    def which(name: str) -> str | None:
        return {"powershell": r"C:\Windows\powershell.exe", "bash": "/bin/bash"}.get(name)

    assert resolve_shell("powershell", which=which) == Path(r"C:\Windows\powershell.exe")
    assert resolve_shell("bash", which=which) == Path("/bin/bash")


def test_resolve_shell_returns_none_when_the_choice_is_absent() -> None:
    assert resolve_shell("pwsh", which=lambda _: None) is None


@pytest.mark.parametrize(
    ("windows", "found", "expected"),
    [
        (True, "powershell", "powershell"),
        (True, "pwsh", "pwsh"),
        (False, "bash", "bash"),
        (False, "sh", "sh"),
    ],
)
def test_auto_prefers_the_platform_baseline(
    monkeypatch: pytest.MonkeyPatch, windows: bool, found: str, expected: str
) -> None:
    monkeypatch.setattr(local, "IS_WINDOWS", windows)
    calls: list[str] = []

    def which(name: str) -> str | None:
        calls.append(name)
        return f"C:/fake/{name}" if name == found else None

    assert resolve_shell("auto", which=which) == Path(f"C:/fake/{expected}")
    assert calls[0] == ("powershell" if windows else "bash")


def test_availability_requires_the_platform_shell() -> None:
    available = Terminal().availability(FakeProbe(binaries=("powershell",), platform="windows"))
    missing = Terminal().availability(FakeProbe(platform="windows"))
    posix = Terminal().availability(FakeProbe(binaries=("bash",), platform="linux"))

    assert available.ok
    assert not missing.ok
    assert missing.reason is not None and "powershell" in missing.reason
    assert posix.ok


def test_approval_subject_comes_from_the_named_argument() -> None:
    assert _approval_subject("command", {"command": "git status"}) == "git status"
    assert _approval_subject("command", {"command": 3}) is None
    assert _approval_subject("command", {}) is None
    assert _approval_subject(None, {"command": "git status"}) is None


async def test_a_backend_that_cannot_be_built_is_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The factory's `Err` is a tool failure, never a crash: the model gets the binary's name."""

    def failing(*args: object, **kwargs: object) -> Result[TerminalBackend, ToolFailure]:
        return Err(ToolFailure(ToolErrorCode.UNAVAILABLE, "docker not found"))

    monkeypatch.setattr("hermes.tools.builtin.terminal.build_backend", failing)

    output = await Terminal().run(tool_context(tmp_path), TerminalArgs(command="echo hi"))

    assert not output.ok
    assert output.failure is not None
    assert output.failure.code == "unavailable"
    assert "docker not found" in output.failure.message

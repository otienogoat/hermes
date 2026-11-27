"""`terminal` tool end to end: one real PowerShell child per case.

The backend's 16 acceptance cases already pin the platform facts; these assert the tool adapter:
sandboxed `cwd`, explicit output markers, non-zero exit as a result, and tree-kill on timeout.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from hermes.config.models import ToolConfig
from hermes.tools.builtin.terminal import Terminal, TerminalArgs
from hermes.tools.spec import ToolErrorCode, ToolOutput
from tests.helpers import tool_context

pytestmark = [
    pytest.mark.windows,
    pytest.mark.timeout(120),
    pytest.mark.skipif(
        not shutil.which("powershell"),
        reason="PowerShell 5.1 is required for the terminal tool suite",
    ),
]


async def run(
    root: Path,
    command: str,
    *,
    cwd: str = ".",
    timeout_s: float = 30.0,
) -> ToolOutput:
    ctx = tool_context(root, config=ToolConfig(shell="powershell"))
    return await Terminal().run(ctx, TerminalArgs(command=command, cwd=cwd, timeout_s=timeout_s))


async def test_runs_a_command_and_reports_exit_zero(tmp_path: Path) -> None:
    output = await run(tmp_path, "Write-Output hello")

    assert output.ok
    assert "exit_code: 0" in output.content
    assert "hello" in output.content
    assert output.metadata["exit_code"] == "0"
    assert output.metadata["timed_out"] == "false"


async def test_nonzero_exit_is_a_normal_result(tmp_path: Path) -> None:
    output = await run(tmp_path, "Write-Output before; exit 3")

    assert output.ok
    assert "exit_code: 3" in output.content
    assert "before" in output.content


async def test_stderr_is_marked_separately(tmp_path: Path) -> None:
    output = await run(tmp_path, "[Console]::Error.WriteLine('bad thing')")

    assert output.ok
    assert "stderr:" in output.content
    assert "bad thing" in output.content


async def test_cwd_is_honoured(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()

    output = await run(tmp_path, "(Get-Location).Path", cwd="sub")

    assert output.ok
    assert "sub" in output.content


async def test_cwd_escape_is_denied(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()

    output = await run(root, "Write-Output nope", cwd="../elsewhere")

    assert not output.ok
    assert output.failure is not None
    assert output.failure.code is ToolErrorCode.PATH_DENIED


async def test_missing_cwd_is_not_found(tmp_path: Path) -> None:
    output = await run(tmp_path, "Write-Output nope", cwd="absent")

    assert not output.ok
    assert output.failure is not None
    assert output.failure.code is ToolErrorCode.NOT_FOUND


async def test_timeout_kills_the_tree_and_says_so(tmp_path: Path) -> None:
    output = await run(tmp_path, "Start-Sleep -Seconds 30", timeout_s=1.0)

    assert output.ok
    assert "timed_out: true" in output.content
    assert output.metadata["timed_out"] == "true"


async def test_output_is_rendered_text_not_a_python_dict(tmp_path: Path) -> None:
    output = await run(tmp_path, "Write-Output rendered")

    assert output.ok
    assert "{'" not in output.content

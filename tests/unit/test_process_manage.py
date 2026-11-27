"""`process_manage`: the adapter over a background terminal session.

The backend's own lifecycle is pinned by `tests/integration/test_windows_terminal.py`; these tests
replace it with a fake so the tool's argument handling, result rendering, and state reuse are
checkable without spawning PowerShell.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from pathlib import Path

import pytest

from hermes.config.models import ToolConfig
from hermes.core.receipts import ProcessReceipt
from hermes.tools.base import ToolContext
from hermes.tools.builtin.process_manage import (
    BACKEND_STATE_KEY,
    ProcessManage,
    ProcessManageArgs,
)
from hermes.tools.spec import ToolErrorCode
from hermes.tools.terminal.base import (
    DEFAULT_MAX_OUTPUT_BYTES,
    DEFAULT_TIMEOUT_S,
    TerminalBackend,
    TerminalResult,
    UnknownTerminalSession,
)
from tests.helpers import tool_context


class FakeBackend(TerminalBackend):
    name = "fake"

    def __init__(self) -> None:
        self.calls: list[tuple[object, ...]] = []
        self.closed = False
        self.running = False
        self.result = TerminalResult(stdout="done\n", stderr="", exit_code=0)
        self.unknown: set[str] = set()
        self.log_text = "line one\nline two\n"

    async def run(
        self,
        command: str,
        *,
        cwd: Path,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
        env: Mapping[str, str] | None = None,
    ) -> TerminalResult:
        self.calls.append(("run", command, str(cwd), timeout_s, max_output_bytes))
        return self.result

    async def start(
        self, command: str, *, cwd: Path, env: Mapping[str, str] | None = None
    ) -> str:
        self.calls.append(("start", command, str(cwd)))
        return "proc_1"

    async def poll(self, session_id: str) -> TerminalResult | None:
        self.calls.append(("poll", session_id))
        if session_id in self.unknown:
            raise UnknownTerminalSession(session_id)
        return None if self.running else self.result

    async def wait(
        self,
        session_id: str,
        *,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    ) -> TerminalResult:
        self.calls.append(("wait", session_id, timeout_s, max_output_bytes))
        if session_id in self.unknown:
            raise UnknownTerminalSession(session_id)
        return self.result

    async def log(self, session_id: str) -> str:
        self.calls.append(("log", session_id))
        if session_id in self.unknown:
            raise UnknownTerminalSession(session_id)
        return self.log_text

    async def kill(self, session_id: str) -> TerminalResult:
        self.calls.append(("kill", session_id))
        if session_id in self.unknown:
            raise UnknownTerminalSession(session_id)
        return self.result

    async def close(self) -> None:
        self.closed = True


class FakeReceipts:
    def __init__(self) -> None:
        self.started: list[ProcessReceipt] = []
        self.finished: list[tuple[str, int, int, datetime]] = []
        self.prunes = 0

    async def record_started(self, receipt: ProcessReceipt) -> None:
        self.started.append(receipt)

    async def record_finished(
        self,
        receipt_id: str,
        *,
        exit_code: int,
        output_bytes: int,
        finished_at: datetime,
    ) -> None:
        self.finished.append((receipt_id, exit_code, output_bytes, finished_at))

    async def prune_receipts(self) -> None:
        self.prunes += 1


def context(
    root: Path,
    backend: FakeBackend,
    *,
    config: ToolConfig | None = None,
    receipts: FakeReceipts | None = None,
) -> ToolContext:
    ctx = tool_context(root, config=config, receipts=receipts)
    ctx.state[BACKEND_STATE_KEY] = backend
    return ctx


async def test_spec_is_destructive_and_subject_is_the_command() -> None:
    spec = ProcessManage.spec

    assert spec.name == "process_manage"
    assert spec.approval.value == "destructive"
    assert spec.subject == "command"
    assert spec.concurrency_safe is False
    properties = spec.json_schema()["properties"]
    assert isinstance(properties, dict)
    assert {"action", "command", "session", "cwd", "timeout_s"} <= set(properties)


async def test_start_returns_a_session_and_resolves_cwd(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    backend = FakeBackend()

    output = await ProcessManage().run(
        context(tmp_path, backend),
        ProcessManageArgs(action="start", command="watch", cwd="sub"),
    )

    assert output.ok
    assert "session: proc_1" in output.content
    assert output.metadata["session"] == "proc_1"
    assert backend.calls[0] == ("start", "watch", str((tmp_path / "sub").resolve()))


async def test_start_requires_a_command(tmp_path: Path) -> None:
    output = await ProcessManage().run(
        context(tmp_path, FakeBackend()), ProcessManageArgs(action="start")
    )

    assert not output.ok
    assert output.failure is not None
    assert output.failure.code is ToolErrorCode.INVALID_ARGUMENTS


async def test_start_refuses_a_cwd_outside_the_root(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()

    output = await ProcessManage().run(
        context(root, FakeBackend()),
        ProcessManageArgs(action="start", command="watch", cwd="../elsewhere"),
    )

    assert not output.ok
    assert output.failure is not None
    assert output.failure.code is ToolErrorCode.PATH_DENIED


async def test_poll_reports_running_without_a_result(tmp_path: Path) -> None:
    backend = FakeBackend()
    backend.running = True

    output = await ProcessManage().run(
        context(tmp_path, backend), ProcessManageArgs(action="poll", session="proc_1")
    )

    assert output.ok
    assert "running: true" in output.content
    assert backend.calls == [("poll", "proc_1")]


async def test_poll_renders_a_finished_result(tmp_path: Path) -> None:
    output = await ProcessManage().run(
        context(tmp_path, FakeBackend()),
        ProcessManageArgs(action="poll", session="proc_1"),
    )

    assert output.ok
    assert "exit_code: 0" in output.content
    assert "done" in output.content


async def test_wait_passes_the_timeout(tmp_path: Path) -> None:
    output = await ProcessManage().run(
        context(tmp_path, FakeBackend()),
        ProcessManageArgs(action="wait", session="proc_1", timeout_s=4.0),
    )

    assert output.ok
    assert "exit_code: 0" in output.content


async def test_log_returns_output_and_honours_the_output_cap(tmp_path: Path) -> None:
    backend = FakeBackend()
    backend.log_text = "x" * 400
    config = ToolConfig(max_output_bytes=256)
    output = await ProcessManage().run(
        context(tmp_path, backend, config=config),
        ProcessManageArgs(action="log", session="proc_1"),
    )

    assert output.ok
    assert output.truncated is True
    assert len(output.content.encode("utf-8")) <= 400


async def test_kill_stops_the_session(tmp_path: Path) -> None:
    backend = FakeBackend()

    output = await ProcessManage().run(
        context(tmp_path, backend), ProcessManageArgs(action="kill", session="proc_1")
    )

    assert output.ok
    assert backend.calls == [("kill", "proc_1")]


@pytest.mark.parametrize("action", ["poll", "wait", "log", "kill"])
async def test_unknown_session_is_not_found(tmp_path: Path, action: str) -> None:
    backend = FakeBackend()
    backend.unknown.add("proc_9")

    output = await ProcessManage().run(
        context(tmp_path, backend), ProcessManageArgs(action=action, session="proc_9")
    )

    assert not output.ok
    assert output.failure is not None
    assert output.failure.code is ToolErrorCode.NOT_FOUND


@pytest.mark.parametrize("action", ["poll", "wait", "log", "kill"])
async def test_actions_other_than_start_require_a_session(tmp_path: Path, action: str) -> None:
    output = await ProcessManage().run(
        context(tmp_path, FakeBackend()), ProcessManageArgs(action=action)
    )

    assert not output.ok
    assert output.failure is not None
    assert output.failure.code is ToolErrorCode.INVALID_ARGUMENTS


async def test_start_records_a_receipt_with_the_command_and_cwd(tmp_path: Path) -> None:
    receipts = FakeReceipts()
    (tmp_path / "sub").mkdir()

    await ProcessManage().run(
        context(tmp_path, FakeBackend(), receipts=receipts),
        ProcessManageArgs(action="start", command="watch", cwd="sub"),
    )

    [recorded] = receipts.started
    assert recorded.session_id == "ses_test"
    assert recorded.command == "watch"
    assert recorded.cwd == str((tmp_path / "sub").resolve())
    assert recorded.finished_at is None
    assert recorded.receipt_id.startswith("rcp_")


async def test_wait_finishes_the_receipt_with_the_exit_and_output_bytes(
    tmp_path: Path,
) -> None:
    receipts = FakeReceipts()
    backend = FakeBackend()
    backend.result = TerminalResult(stdout="done\n", stderr="oops\n", exit_code=3)
    ctx = context(tmp_path, backend, receipts=receipts)

    await ProcessManage().run(
        ctx, ProcessManageArgs(action="start", command="watch")
    )
    await ProcessManage().run(
        ctx, ProcessManageArgs(action="wait", session="proc_1", timeout_s=1.0)
    )

    receipt_id, exit_code, output_bytes, _ = receipts.finished[0]
    assert receipt_id == receipts.started[0].receipt_id
    assert exit_code == 3
    assert output_bytes == len(b"done\noops\n")


async def test_polling_a_running_process_does_not_finish_its_receipt(
    tmp_path: Path,
) -> None:
    receipts = FakeReceipts()
    backend = FakeBackend()
    backend.running = True
    ctx = context(tmp_path, backend, receipts=receipts)

    await ProcessManage().run(ctx, ProcessManageArgs(action="start", command="watch"))
    await ProcessManage().run(ctx, ProcessManageArgs(action="poll", session="proc_1"))

    assert receipts.started
    assert receipts.finished == []


async def test_without_a_receipt_store_the_tool_still_works(tmp_path: Path) -> None:
    output = await ProcessManage().run(
        context(tmp_path, FakeBackend()),
        ProcessManageArgs(action="start", command="watch"),
    )

    assert output.ok
    assert "session: proc_1" in output.content

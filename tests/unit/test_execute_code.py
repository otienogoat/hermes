"""`execute_code`: the tool adapter, the two policies, and the boundary they promise.

The adapter tests use a fake policy so argument handling is checkable without a child process. The
`SubprocessPolicy` tests spawn a real Python child and assert the audit hook refuses every traversal
case, a socket, and a process spawn. `DockerPolicy` argv is pinned without Docker: the flags are the
boundary, so a changed flag must be a visible test failure (PLAN.md M7, Q6).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from hermes.config.defaults import default_config
from hermes.config.models import CodeConfig, ToolConfig
from hermes.core.clock import FakeClock
from hermes.core.logging import NullLogger
from hermes.core.result import Err, Ok, Result
from hermes.tools.base import ToolContext
from hermes.tools.builtin.execute_code import (
    POLICY_STATE_KEY,
    ExecuteCode,
    ExecuteCodeArgs,
)
from hermes.tools.code.docker_policy import DockerPolicy
from hermes.tools.code.factory import build_code_policy
from hermes.tools.code.policy import CodePolicy, CodeRequest, CodeResult
from hermes.tools.code.subprocess_policy import SubprocessPolicy
from hermes.tools.spec import ToolErrorCode, ToolFailure
from hermes.tools.terminal.base import TerminalResult
from tests.helpers import tool_context

OUTSIDE = "outside.txt"


class FakePolicy(CodePolicy):
    name = "fake"

    def __init__(self) -> None:
        self.requests: list[CodeRequest] = []
        self.closed = False
        self.result = TerminalResult(stdout="hello\n", stderr="", exit_code=0)

    async def run(self, request: CodeRequest) -> CodeResult:
        self.requests.append(request)
        return CodeResult(self.name, self.result)

    async def close(self) -> None:
        self.closed = True


def context(root: Path, policy: CodePolicy | None = None) -> ToolContext:
    ctx = tool_context(root)
    if policy is not None:
        ctx.state[POLICY_STATE_KEY] = policy
    return ctx


def run_policy(code: str, root: Path) -> CodeResult:
    """Run one program under the real subprocess policy, synchronously for a test."""
    import asyncio

    policy = SubprocessPolicy(clock=FakeClock(), logger=NullLogger())
    return asyncio.run(policy.run(CodeRequest(code=code, cwd=root, timeout_s=20.0)))


# ----------------------------------------------------------------------------------------------
# tool spec and adapter
# ----------------------------------------------------------------------------------------------


def test_spec_is_destructive_and_subject_is_the_code() -> None:
    spec = ExecuteCode.spec

    assert spec.name == "execute_code"
    assert spec.approval.value == "destructive"
    assert spec.subject == "code"
    assert spec.concurrency_safe is False
    assert spec.idempotent is False
    properties = spec.json_schema()["properties"]
    assert isinstance(properties, dict)
    assert {"code", "cwd", "timeout_s"} <= set(properties)


async def test_a_successful_run_renders_the_backend_and_output(tmp_path: Path) -> None:
    policy = FakePolicy()

    output = await ExecuteCode().run(
        context(tmp_path, policy), ExecuteCodeArgs(code="print('hi')")
    )

    assert output.ok
    assert "backend: fake" in output.content
    assert "exit_code: 0" in output.content
    assert "hello" in output.content
    assert output.metadata["backend"] == "fake"
    assert policy.requests[0].code == "print('hi')"


async def test_a_non_zero_exit_is_a_normal_result(tmp_path: Path) -> None:
    policy = FakePolicy()
    policy.result = TerminalResult(stdout="", stderr="Traceback\n", exit_code=3)

    output = await ExecuteCode().run(
        context(tmp_path, policy), ExecuteCodeArgs(code="raise SystemExit(3)")
    )

    assert output.ok
    assert "exit_code: 3" in output.content
    assert "Traceback" in output.content


async def test_a_timeout_is_a_normal_result(tmp_path: Path) -> None:
    policy = FakePolicy()
    policy.result = TerminalResult(stdout="", stderr="", exit_code=-1, timed_out=True)

    output = await ExecuteCode().run(
        context(tmp_path, policy), ExecuteCodeArgs(code="while True: pass", timeout_s=1.0)
    )

    assert output.ok
    assert "timed_out: true" in output.content
    assert output.metadata["timed_out"] == "true"


async def test_the_policy_reuses_the_per_session_instance(tmp_path: Path) -> None:
    policy = FakePolicy()
    ctx = context(tmp_path, policy)

    await ExecuteCode().run(ctx, ExecuteCodeArgs(code="print(1)"))
    await ExecuteCode().run(ctx, ExecuteCodeArgs(code="print(2)"))

    assert len(policy.requests) == 2
    assert policy.requests[1].code == "print(2)"


async def test_cwd_outside_the_root_is_denied(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()

    output = await ExecuteCode().run(
        context(root, FakePolicy()), ExecuteCodeArgs(code="print(1)", cwd="../elsewhere")
    )

    assert not output.ok
    assert output.failure is not None
    assert output.failure.code is ToolErrorCode.PATH_DENIED


async def test_a_missing_cwd_is_not_found(tmp_path: Path) -> None:
    output = await ExecuteCode().run(
        context(tmp_path, FakePolicy()), ExecuteCodeArgs(code="print(1)", cwd="nope")
    )

    assert not output.ok
    assert output.failure is not None
    assert output.failure.code is ToolErrorCode.NOT_FOUND


async def test_a_factory_failure_is_an_unavailable_tool_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failing(*args: object, **kwargs: object) -> Result[CodePolicy, ToolFailure]:
        return Err(
            ToolFailure(ToolErrorCode.UNAVAILABLE, "docker not found", hint="install Docker")
        )

    monkeypatch.setattr("hermes.tools.builtin.execute_code.build_code_policy", failing)

    output = await ExecuteCode().run(context(tmp_path), ExecuteCodeArgs(code="print(1)"))

    assert not output.ok
    assert output.failure is not None
    assert output.failure.code is ToolErrorCode.UNAVAILABLE
    assert "docker not found" in output.failure.message
    assert "install Docker" in (output.failure.hint or "")


async def test_the_output_cap_is_the_lower_of_config_and_spec(tmp_path: Path) -> None:
    policy = FakePolicy()
    config = ToolConfig(max_output_bytes=512)
    ctx = tool_context(tmp_path, config=config)
    ctx.state[POLICY_STATE_KEY] = policy

    await ExecuteCode().run(ctx, ExecuteCodeArgs(code="print(1)"))

    assert policy.requests[0].max_output_bytes == 512


# ----------------------------------------------------------------------------------------------
# docker policy: the flags are the boundary
# ----------------------------------------------------------------------------------------------


def docker_policy(tmp_path: Path) -> DockerPolicy:
    return DockerPolicy(
        image="python:3.12-slim",
        clock=FakeClock(),
        logger=NullLogger(),
        executable=Path("docker"),
    )


def test_docker_argv_pins_the_sandbox_flags(tmp_path: Path) -> None:
    argv = docker_policy(tmp_path).argv(
        code_dir=tmp_path / "code", project=tmp_path / "project", name="hermes-code-1"
    )

    assert argv[0] == "docker"
    assert "--network" in argv and argv[argv.index("--network") + 1] == "none"
    assert "--read-only" in argv
    assert "--rm" in argv
    tmpfs = argv[argv.index("--tmpfs") + 1]
    assert tmpfs.startswith("/tmp:rw,size=64m")
    mounts = [argv[index + 1] for index, item in enumerate(argv) if item == "--mount"]
    assert any(
        item.startswith("type=bind,source=") and item.endswith("target=/code,readonly")
        for item in mounts
    )
    assert any(
        item.startswith("type=bind,source=") and item.endswith("target=/workspace,readonly")
        for item in mounts
    )
    assert argv[argv.index("-w") + 1] == "/tmp"
    assert argv[-3:] == ["python:3.12-slim", "python", "/code/main.py"]


def test_docker_argv_mounts_the_requested_project_not_the_host_root(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()

    argv = docker_policy(tmp_path).argv(
        code_dir=tmp_path / "code", project=project, name="hermes-code-1"
    )

    mount = next(
        argv[index + 1]
        for index, item in enumerate(argv)
        if item == "--mount" and "target=/workspace" in argv[index + 1]
    )
    assert f"source={project}" in mount


# ----------------------------------------------------------------------------------------------
# factory
# ----------------------------------------------------------------------------------------------


def test_factory_defaults_to_docker_when_the_client_exists() -> None:
    built = build_code_policy(
        default_config().tools,
        clock=FakeClock(),
        logger=NullLogger(),
        which=lambda name: "C:/fake/docker.exe" if name == "docker" else None,
    )

    assert isinstance(built, Ok)
    assert isinstance(built.value, DockerPolicy)


def test_factory_reports_a_missing_docker_client() -> None:
    built = build_code_policy(
        default_config().tools, clock=FakeClock(), logger=NullLogger(), which=lambda _: None
    )

    assert isinstance(built, Err)
    assert built.error.code is ToolErrorCode.UNAVAILABLE
    assert "docker" in built.error.message


def test_factory_builds_the_subprocess_policy_when_configured() -> None:
    config = default_config().tools.model_copy(
        update={"code": CodeConfig(backend="subprocess")}
    )

    built = build_code_policy(
        config, clock=FakeClock(), logger=NullLogger(), which=lambda _: None
    )

    assert isinstance(built, Ok)
    assert isinstance(built.value, SubprocessPolicy)


def test_a_leading_dash_in_the_image_is_rejected() -> None:
    with pytest.raises(ValueError):
        CodeConfig(docker_image="--privileged")


# ----------------------------------------------------------------------------------------------
# subprocess policy: the audit hook
# ----------------------------------------------------------------------------------------------


def make_project(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    root.mkdir()
    (root / "data.txt").write_text("inside\n", encoding="utf-8")
    (tmp_path / OUTSIDE).write_text("secret\n", encoding="utf-8")
    return root


def test_in_root_reads_and_stdlib_imports_work(tmp_path: Path) -> None:
    root = make_project(tmp_path)

    result = run_policy(
        "import json\n"
        "print(open('data.txt', encoding='utf-8').read().strip())\n"
        "print(json.dumps({'ok': True}))\n",
        root,
    )

    assert result.ok, result.render()
    assert "inside" in result.result.stdout
    assert '{"ok": true}' in result.result.stdout


@pytest.mark.parametrize(
    "expression",
    [
        "open(r'{outside}', encoding='utf-8').read()",
        "open('../outside.txt', encoding='utf-8').read()",
    ],
    ids=["absolute", "relative-traversal"],
)
def test_reading_outside_the_root_is_refused(
    tmp_path: Path, expression: str
) -> None:
    root = make_project(tmp_path)
    outside = tmp_path / OUTSIDE
    program = (
        "try:\n"
        f"    {expression.format(outside=outside)}\n"
        "except PermissionError:\n"
        "    print('BLOCKED')\n"
    )

    result = run_policy(program, root)

    assert "BLOCKED" in result.result.stdout, result.render()


def test_writing_outside_the_root_is_refused(tmp_path: Path) -> None:
    root = make_project(tmp_path)
    target = tmp_path / "written.txt"
    program = (
        "try:\n"
        f"    open(r'{target}', 'w', encoding='utf-8').write('x')\n"
        "except PermissionError:\n"
        "    print('BLOCKED')\n"
    )

    result = run_policy(program, root)

    assert "BLOCKED" in result.result.stdout, result.render()
    assert not target.exists()


def test_a_socket_is_refused(tmp_path: Path) -> None:
    root = make_project(tmp_path)
    program = (
        "import socket\n"
        "try:\n"
        "    socket.getaddrinfo('example.com', 80)\n"
        "except PermissionError:\n"
        "    print('BLOCKED')\n"
    )

    result = run_policy(program, root)

    assert "BLOCKED" in result.result.stdout, result.render()


def test_spawning_a_process_is_refused(tmp_path: Path) -> None:
    root = make_project(tmp_path)
    program = (
        "import subprocess, sys\n"
        "try:\n"
        "    subprocess.run([sys.executable, '-c', 'print(1)'], check=True)\n"
        "except PermissionError:\n"
        "    print('BLOCKED')\n"
    )

    result = run_policy(program, root)

    assert "BLOCKED" in result.result.stdout, result.render()


def test_a_timeout_kills_the_tree_and_reports_it(tmp_path: Path) -> None:
    import asyncio

    root = make_project(tmp_path)
    policy = SubprocessPolicy(clock=FakeClock(), logger=NullLogger())
    result = asyncio.run(
        policy.run(CodeRequest(code="while True: pass", cwd=root, timeout_s=1.0))
    )

    assert result.result.timed_out is True
    assert result.result.exit_code != 0
    assert result.ok is False


def test_the_policy_uses_the_running_interpreter(tmp_path: Path) -> None:
    root = make_project(tmp_path)
    result = run_policy("import sys\nprint(sys.executable)\n", root)

    assert result.ok, result.render()
    assert str(Path(sys.executable)) in result.result.stdout

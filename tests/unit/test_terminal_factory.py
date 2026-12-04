"""Backend selection and the two remote argv shapes (PLAN.md §12 M5).

The factory is the only place that reads `tools.terminal`, so these tests pin the decision *and* the
argv: an ssh or docker call is not something a test can run here (no daemon), but the exact argument
list is the part that would silently break.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from pydantic import ValidationError

from hermes.config.models import TerminalConfig, ToolConfig
from hermes.core.clock import FakeClock
from hermes.core.logging import NullLogger
from hermes.core.result import Err, Ok, Result
from hermes.tools.sandbox import RootedPathPolicy
from hermes.tools.spec import ToolFailure
from hermes.tools.terminal.base import TerminalBackend
from hermes.tools.terminal.docker import DockerTerminalBackend, container_name
from hermes.tools.terminal.factory import backend_label, build_backend
from hermes.tools.terminal.local import LocalTerminalBackend
from hermes.tools.terminal.ssh import SshTerminalBackend

TARGET = "deploy@dev-box"
IMAGE = "alpine:3"


def which_has(*names: str) -> Callable[[str], str | None]:
    table = {name: f"C:/fake/{name}.exe" for name in names}
    return lambda name: table.get(name)


ALL_CLIENTS = which_has("powershell", "ssh", "docker")


def build(
    config: ToolConfig,
    root: Path,
    which: Callable[[str], str | None] = ALL_CLIENTS,
) -> Result[TerminalBackend, ToolFailure]:
    return build_backend(
        config,
        sandbox=RootedPathPolicy(root),
        clock=FakeClock(),
        logger=NullLogger(),
        which=which,
    )


def test_local_is_the_default_and_uses_the_configured_shell(tmp_path: Path) -> None:
    config = ToolConfig(shell="powershell")

    built = build(config, tmp_path)

    assert isinstance(built, Ok)
    assert isinstance(built.value, LocalTerminalBackend)
    assert backend_label(config) == "local"


def test_a_missing_local_shell_is_an_unavailable_failure(tmp_path: Path) -> None:
    built = build(ToolConfig(shell="pwsh"), tmp_path, which=which_has())

    assert isinstance(built, Err)
    assert built.error.code == "unavailable"
    assert "pwsh" in built.error.message


def test_ssh_is_selected_from_config_and_its_client_must_exist(tmp_path: Path) -> None:
    config = ToolConfig(terminal=TerminalConfig(backend="ssh", ssh_target=TARGET))

    built = build(config, tmp_path)

    assert isinstance(built, Ok)
    assert isinstance(built.value, SshTerminalBackend)
    assert backend_label(config) == f"ssh:{TARGET}"

    missing = build(config, tmp_path, which=which_has("powershell"))
    assert isinstance(missing, Err)
    assert missing.error.code == "unavailable"
    assert "ssh not found" in missing.error.message


def test_docker_is_selected_from_config_and_its_client_must_exist(tmp_path: Path) -> None:
    config = ToolConfig(terminal=TerminalConfig(backend="docker", docker_image=IMAGE))

    built = build(config, tmp_path)

    assert isinstance(built, Ok)
    assert isinstance(built.value, DockerTerminalBackend)
    assert backend_label(config) == f"docker:{IMAGE}"

    missing = build(config, tmp_path, which=which_has("powershell"))
    assert isinstance(missing, Err)
    assert "docker not found" in missing.error.message


def test_ssh_argv_is_pinned(tmp_path: Path) -> None:
    config = ToolConfig(terminal=TerminalConfig(backend="ssh", ssh_target=TARGET, ssh_port=2222))
    built = build(config, tmp_path)
    assert isinstance(built, Ok)

    argv = built.value.argv("git status", cwd=Path("C:/work/proj"), session_id="ses_1")

    assert argv == [
        str(Path("C:/fake/ssh.exe")),
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        "ConnectTimeout=15",
        "-p",
        "2222",
        TARGET,
        "cd 'C:/work/proj' && git status",
    ]


def test_ssh_options_are_passed_verbatim_in_order(tmp_path: Path) -> None:
    config = ToolConfig(
        terminal=TerminalConfig(
            backend="ssh",
            ssh_target=TARGET,
            ssh_options=("IdentityFile=~/.ssh/dev", "ProxyJump=bastion"),
        )
    )
    built = build(config, tmp_path)
    assert isinstance(built, Ok)

    argv = built.value.argv("true", cwd=Path("/srv/proj"), session_id="ses_1")

    assert argv[9:] == [
        "-o",
        "IdentityFile=~/.ssh/dev",
        "-o",
        "ProxyJump=bastion",
        TARGET,
        "cd '/srv/proj' && true",
    ]


def test_ssh_quotes_a_directory_with_a_space_and_a_quote(tmp_path: Path) -> None:
    config = ToolConfig(terminal=TerminalConfig(backend="ssh", ssh_target=TARGET))
    built = build(config, tmp_path)
    assert isinstance(built, Ok)

    argv = built.value.argv("ls", cwd=Path("/srv/it's here"), session_id="ses_1")

    assert argv[-1] == "cd '/srv/it'\\''s here' && ls"


def test_docker_argv_is_pinned(tmp_path: Path) -> None:
    config = ToolConfig(terminal=TerminalConfig(backend="docker", docker_image=IMAGE))
    built = build(config, tmp_path)
    assert isinstance(built, Ok)

    argv = built.value.argv("pytest -q", cwd=Path("C:/work/proj"), session_id="ses_1")

    assert argv == [
        str(Path("C:/fake/docker.exe")),
        "run",
        "--rm",
        "-i",
        "--name",
        container_name("ses_1"),
        "--network",
        "none",
        "--mount",
        f"type=bind,source={Path('C:/work/proj')},target=/workspace",
        "-w",
        "/workspace",
        IMAGE,
        "sh",
        "-c",
        "pytest -q",
    ]


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ({"backend": "ssh"}, "requires ssh_target"),
        ({"backend": "docker"}, "requires docker_image"),
        ({"backend": "ssh", "ssh_target": "-oProxyCommand=calc"}, "must not start with '-'"),
        ({"backend": "docker", "docker_image": "--privileged"}, "must not start with '-'"),
    ],
)
def test_a_half_configured_backend_is_refused_at_load(raw: dict[str, str], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        TerminalConfig.model_validate(raw)


def test_ssh_options_default_to_empty_and_are_immutable() -> None:
    config = TerminalConfig(backend="ssh", ssh_target=TARGET)

    assert config.ssh_options == ()
    assert config.ssh_port == 22
    with pytest.raises(ValidationError):
        config.ssh_port = 2022  # type: ignore[misc]

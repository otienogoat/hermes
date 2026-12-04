"""Backend selection from config: the one place `terminal` and `process_manage` ask "where?".

Two tools, one answer. If each tool resolved the shell itself, an operator who sets
`tools.terminal.backend: ssh` could get a local `terminal` and a remote `process_manage` in the same
turn — the exact class of bug the composition root exists to prevent (AGENTS.md Rule 7).

Selection returns a `Result`, because a missing client binary is an expected condition (Rule 6): the
tool reports `unavailable` with the binary name instead of crashing a turn. `which` is injectable so
a unit test pins the decision without touching this machine's `PATH`.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path

from hermes.config.models import TerminalConfig, ToolConfig
from hermes.core.clock import Clock
from hermes.core.logging import Logger
from hermes.core.result import Err, Ok, Result
from hermes.tools.sandbox import PathPolicy
from hermes.tools.spec import ToolErrorCode, ToolFailure
from hermes.tools.terminal.base import TerminalBackend
from hermes.tools.terminal.docker import DockerTerminalBackend
from hermes.tools.terminal.local import LocalTerminalBackend, resolve_shell
from hermes.tools.terminal.ssh import SshTerminalBackend

Which = Callable[[str], str | None]


def build_backend(
    config: ToolConfig,
    *,
    sandbox: PathPolicy,
    clock: Clock,
    logger: Logger,
    which: Which = shutil.which,
) -> Result[TerminalBackend, ToolFailure]:
    """Construct the configured backend, or explain which binary is missing."""
    selection = config.terminal
    if selection.backend == "ssh":
        return _ssh(selection, sandbox=sandbox, clock=clock, logger=logger, which=which)
    if selection.backend == "docker":
        return _docker(selection, sandbox=sandbox, clock=clock, logger=logger, which=which)
    return _local(config, sandbox=sandbox, clock=clock, logger=logger, which=which)


def backend_label(config: ToolConfig) -> str:
    """A short, config-only description for metadata and `hermes doctor`."""
    selection = config.terminal
    if selection.backend == "ssh":
        return f"ssh:{selection.ssh_target}"
    if selection.backend == "docker":
        return f"docker:{selection.docker_image}"
    return "local"


def _local(
    config: ToolConfig,
    *,
    sandbox: PathPolicy,
    clock: Clock,
    logger: Logger,
    which: Which,
) -> Result[TerminalBackend, ToolFailure]:
    shell = resolve_shell(config.shell, which=which)
    if shell is None:
        return Err(
            ToolFailure(
                ToolErrorCode.UNAVAILABLE,
                f"shell not found: {config.shell}",
                hint="run `hermes doctor` to see which shells are installed",
            )
        )
    return Ok(
        LocalTerminalBackend(shell=shell, sandbox=sandbox, clock=clock, logger=logger)
    )


def _ssh(
    selection: TerminalConfig,
    *,
    sandbox: PathPolicy,
    clock: Clock,
    logger: Logger,
    which: Which,
) -> Result[TerminalBackend, ToolFailure]:
    executable = _require_binary("ssh", which, hint="install the OpenSSH client")
    if isinstance(executable, Err):
        return executable
    if selection.ssh_target is None:  # guarded by TerminalConfig; kept for the type checker
        return Err(
            ToolFailure(
                ToolErrorCode.UNAVAILABLE,
                "terminal.backend is 'ssh' but ssh_target is unset",
                hint="set tools.terminal.ssh_target to user@host",
            )
        )
    return Ok(
        SshTerminalBackend(
            target=selection.ssh_target,
            port=selection.ssh_port,
            options=selection.ssh_options,
            sandbox=sandbox,
            clock=clock,
            logger=logger,
            executable=Path(executable.value),
        )
    )


def _docker(
    selection: TerminalConfig,
    *,
    sandbox: PathPolicy,
    clock: Clock,
    logger: Logger,
    which: Which,
) -> Result[TerminalBackend, ToolFailure]:
    executable = _require_binary(
        "docker", which, hint="install Docker Desktop, or set tools.terminal.backend: local"
    )
    if isinstance(executable, Err):
        return executable
    if selection.docker_image is None:  # guarded by TerminalConfig; kept for the type checker
        return Err(
            ToolFailure(
                ToolErrorCode.UNAVAILABLE,
                "terminal.backend is 'docker' but docker_image is unset",
                hint="set tools.terminal.docker_image",
            )
        )
    return Ok(
        DockerTerminalBackend(
            image=selection.docker_image,
            sandbox=sandbox,
            clock=clock,
            logger=logger,
            executable=Path(executable.value),
        )
    )


def _require_binary(name: str, which: Which, *, hint: str) -> Result[str, ToolFailure]:
    found = which(name)
    if found is None:
        return Err(
            ToolFailure(ToolErrorCode.UNAVAILABLE, f"{name} not found", hint=hint)
        )
    return Ok(found)

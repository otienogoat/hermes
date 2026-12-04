"""SSH backend: the same contract as the local shell, over `ssh`.

`BatchMode=yes` is not optional — a prompt would hang the tool until its timeout — so key auth or
an agent must already work for `ssh_target`. `StrictHostKeyChecking=accept-new` records an unknown
host key once instead of failing forever on a fresh dev box, while still refusing a *changed* key.

The command is one argv element: `cd <quoted cwd> && <command>`. ssh joins the trailing arguments
with spaces and hands the result to the remote login shell, so quoting the directory here is what
keeps a path with a space from becoming two `cd` arguments.
"""

from __future__ import annotations

from pathlib import Path

from hermes.core.clock import Clock
from hermes.core.logging import Logger
from hermes.tools.sandbox import PathPolicy
from hermes.tools.terminal.remote import RemoteTerminalBackend, sh_quote

CONNECT_TIMEOUT_S = 15


class SshTerminalBackend(RemoteTerminalBackend):
    name = "ssh"
    binary = "ssh"

    def __init__(
        self,
        *,
        target: str,
        port: int = 22,
        options: tuple[str, ...] = (),
        sandbox: PathPolicy,
        clock: Clock,
        logger: Logger,
        executable: Path | None = None,
    ) -> None:
        super().__init__(sandbox=sandbox, clock=clock, logger=logger, executable=executable)
        self._target = target
        self._port = port
        self._options = options

    def label(self) -> str:
        return f"ssh:{self._target}"

    def argv(self, command: str, *, cwd: Path, session_id: str) -> list[str]:
        remote = f"cd {sh_quote(cwd.as_posix())} && {command}"
        arguments = [
            self._binary(),
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=accept-new",
            "-o",
            f"ConnectTimeout={CONNECT_TIMEOUT_S}",
            "-p",
            str(self._port),
        ]
        for option in self._options:
            arguments.extend(("-o", option))
        arguments.extend((self._target, remote))
        return arguments

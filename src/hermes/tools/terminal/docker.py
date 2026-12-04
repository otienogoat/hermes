"""Docker backend: run the command in a throwaway container with the project mounted.

Three deliberate constraints:

* `--network none` — a container is not a sandbox for file access, but it can be one for the
  network, and the terminal tool is the place a local model is most likely to reach outward.
* `--rm` plus a per-run `--name` — a killed client leaves the container running, so the name is the
  handle `_cleanup` uses to remove it. `--rm` covers the normal exit path.
* `--mount type=bind` rather than `-v` — `C:\\...:/workspace` is ambiguous on Windows, and the
  long form is what Docker documents for absolute host paths.

The host directory is mounted at `/workspace` and used as the working directory, so `cwd` needs no
translation and a subdirectory works without a second mount.
"""

from __future__ import annotations

from pathlib import Path

from hermes.core.clock import Clock
from hermes.core.logging import Logger
from hermes.tools.sandbox import PathPolicy
from hermes.tools.terminal.remote import RemoteSession, RemoteTerminalBackend, run_quietly

WORKDIR = "/workspace"


class DockerTerminalBackend(RemoteTerminalBackend):
    name = "docker"
    binary = "docker"

    def __init__(
        self,
        *,
        image: str,
        sandbox: PathPolicy,
        clock: Clock,
        logger: Logger,
        executable: Path | None = None,
    ) -> None:
        super().__init__(sandbox=sandbox, clock=clock, logger=logger, executable=executable)
        self._image = image

    def label(self) -> str:
        return f"docker:{self._image}"

    def handle_for(self, session_id: str) -> str | None:
        return container_name(session_id)

    def argv(self, command: str, *, cwd: Path, session_id: str) -> list[str]:
        return [
            self._binary(),
            "run",
            "--rm",
            "-i",
            "--name",
            container_name(session_id),
            "--network",
            "none",
            "--mount",
            f"type=bind,source={cwd},target={WORKDIR}",
            "-w",
            WORKDIR,
            self._image,
            "sh",
            "-c",
            command,
        ]

    async def _cleanup(self, session: RemoteSession) -> None:
        if session.handle is not None:
            await self._kill_container(session.handle)

    async def _cleanup_handle(self, session_id: str) -> None:
        await self._kill_container(container_name(session_id))

    async def _kill_container(self, name: str) -> None:
        try:
            executable = self._binary()
        except FileNotFoundError:
            return
        await run_quietly([executable, "kill", name])


def container_name(session_id: str) -> str:
    return f"hermes-{session_id}"

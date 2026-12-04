"""Docker-backed code execution: the real boundary for `execute_code` (M7).

The container is the sandbox, so the flags are the design:

* `--network none` — model-authored code cannot reach out.
* `--read-only` — the image root is immutable; only the tmpfs below is writable.
* `--tmpfs /tmp` — a fresh, size-bounded workdir per run, discarded with the container.
* two read-only bind mounts — the program at `/code` and the requested project subtree at
  `/workspace`; a traversal target outside the mount does not exist inside the container.

`--rm` plus a per-run `--name`: a timeout kills the local `docker` client, which leaves the
container running, so the name is the handle used to remove it. The normal exit path is `--rm`.
"""

from __future__ import annotations

import asyncio
import shutil
import tempfile
from pathlib import Path
from typing import ClassVar

from hermes.core import ids
from hermes.core.clock import Clock
from hermes.core.logging import Logger
from hermes.tools.code.policy import (
    CodePolicy,
    CodeRequest,
    CodeResult,
    communicate_bounded,
)
from hermes.tools.terminal.base import CREATE_NO_WINDOW, bounded_result
from hermes.tools.terminal.remote import run_quietly

CODE_MOUNT = "/code"
PROJECT_MOUNT = "/workspace"
WORKDIR = "/tmp"


class DockerPolicy(CodePolicy):
    name: ClassVar[str] = "docker"

    def __init__(
        self,
        *,
        image: str,
        clock: Clock,
        logger: Logger,
        executable: Path | None = None,
        tmp_size_mb: int = 64,
    ) -> None:
        self._image = image
        self._clock = clock
        self._logger = logger
        self._executable = executable
        self._tmp_size_mb = tmp_size_mb

    @property
    def label(self) -> str:
        return f"docker:{self._image}"

    async def run(self, request: CodeRequest) -> CodeResult:
        started = self._clock.monotonic()
        work = Path(tempfile.mkdtemp(prefix="hermes-code-"))
        name = container_name(ids.new_call_id())
        try:
            code_path = work / "main.py"
            code_path.write_text(request.code, encoding="utf-8")
            try:
                process = await asyncio.create_subprocess_exec(
                    *self.argv(code_dir=work, project=request.cwd, name=name),
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    creationflags=CREATE_NO_WINDOW,
                )
            except OSError as exc:
                return CodeResult(
                    self.label,
                    bounded_result(
                        b"",
                        f"could not start docker: {exc}".encode(),
                        exit_code=127,
                        timed_out=False,
                        duration_ms=0,
                        max_output_bytes=request.max_output_bytes,
                    ),
                )
            stdout, stderr, timed_out = await communicate_bounded(process, request.timeout_s)
            if timed_out:
                # The client was killed; `--rm` only covers the normal exit path.
                await run_quietly([self._binary(), "kill", name])
            exit_code = process.returncode if process.returncode is not None else -1
        finally:
            shutil.rmtree(work, ignore_errors=True)

        duration_ms = int((self._clock.monotonic() - started) * 1000)
        result = bounded_result(
            stdout,
            stderr,
            exit_code=exit_code,
            timed_out=timed_out,
            duration_ms=duration_ms,
            max_output_bytes=request.max_output_bytes,
        )
        self._logger.info(
            "code.finished",
            backend=self.name,
            exit_code=exit_code,
            timed_out=timed_out,
            truncated=result.truncated,
            duration_ms=duration_ms,
        )
        return CodeResult(self.label, result)

    async def close(self) -> None:
        """One-shot runs leave nothing to release; `--rm` removes the container."""
        return

    def argv(self, *, code_dir: Path, project: Path, name: str) -> list[str]:
        return [
            self._binary(),
            "run",
            "--rm",
            "--name",
            name,
            "--network",
            "none",
            "--read-only",
            "--tmpfs",
            f"{WORKDIR}:rw,size={self._tmp_size_mb}m",
            "--mount",
            f"type=bind,source={code_dir},target={CODE_MOUNT},readonly",
            "--mount",
            f"type=bind,source={project},target={PROJECT_MOUNT},readonly",
            "-w",
            WORKDIR,
            self._image,
            "python",
            f"{CODE_MOUNT}/main.py",
        ]

    def _binary(self) -> str:
        if self._executable is not None:
            return str(self._executable)
        found = shutil.which("docker")
        if found is None:
            raise FileNotFoundError("docker not found on PATH")
        return found


def container_name(call_id: str) -> str:
    return f"hermes-code-{call_id}"

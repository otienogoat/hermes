"""Opt-in subprocess runner for `execute_code` (M7).

A Python child is started with `-I -B` and a small audit-hook preamble that refuses:

* opening any path outside the working directory (except read-only stdlib imports),
* every socket operation,
* spawning a process,
* loading a native extension.

That covers the traversal matrix and the socket guard on a machine without Docker. It is
**defence in depth, not a security boundary**: native code, a Python bug, or an interpreter escape
can bypass an audit hook. `DockerPolicy` is the real boundary; this exists so the tool is testable
everywhere and so `tools.code.backend: subprocess` is an honest, documented choice rather than a
silent fallback. `hermes doctor` prints which one is active.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import ClassVar

from hermes.core.clock import Clock
from hermes.core.logging import Logger
from hermes.tools.code.policy import (
    CodePolicy,
    CodeRequest,
    CodeResult,
    communicate_bounded,
)
from hermes.tools.terminal.base import CREATE_NO_WINDOW, bounded_result

GUARD_SOURCE = '''\
import os
import sys
from pathlib import Path

_BLOCKED_NETWORK = {"socket.connect", "socket.bind", "socket.getaddrinfo", "socket.gethostbyname"}
_BLOCKED_PROCESS = {"subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn"}
_BLOCKED_NATIVE = {"ctypes.dlopen", "ctypes.dlsym", "ctypes.call_function"}


def _resolve(raw):
    path = Path(os.fsdecode(raw))
    if not path.is_absolute():
        path = Path.cwd() / path
    return path.resolve()


def _under(path, root):
    return path == root or root in path.parents


def main():
    code_path = Path(sys.argv[1])
    root = Path(sys.argv[2]).resolve()
    allowed = tuple(Path(item).resolve() for item in sys.argv[3].split(os.pathsep) if item)
    source = code_path.read_text(encoding="utf-8")

    def hook(event, args):
        if event == "open":
            raw = args[0]
            if isinstance(raw, int):
                return
            try:
                resolved = _resolve(raw)
            except (OSError, ValueError):
                return
            if _under(resolved, root):
                return
            mode = args[1] if len(args) > 1 else None
            flags = args[2] if len(args) > 2 else 0
            writing = (isinstance(mode, str) and any(char in mode for char in "wax+")) or (
                isinstance(flags, int)
                and bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC))
            )
            if not writing and any(_under(resolved, item) for item in allowed):
                return
            raise PermissionError("execute_code: path outside root: " + str(resolved))
        if event in _BLOCKED_NETWORK:
            raise PermissionError("execute_code: network access is disabled")
        if event in _BLOCKED_PROCESS:
            raise PermissionError("execute_code: spawning processes is disabled")
        if event in _BLOCKED_NATIVE:
            raise PermissionError("execute_code: native extension loading is disabled")

    sys.addaudithook(hook)
    namespace = {"__name__": "__main__", "__file__": str(code_path)}
    exec(compile(source, str(code_path), "exec"), namespace)


main()
'''


class SubprocessPolicy(CodePolicy):
    name: ClassVar[str] = "subprocess"

    def __init__(
        self,
        *,
        clock: Clock,
        logger: Logger,
        python: Path | None = None,
        temp_dir: Path | None = None,
    ) -> None:
        self._clock = clock
        self._logger = logger
        self._python = python or Path(sys.executable)
        self._temp_dir = temp_dir
        self._allowed_roots = tuple(
            {Path(sys.base_prefix).resolve(), Path(sys.prefix).resolve()}
        )

    async def run(self, request: CodeRequest) -> CodeResult:
        started = self._clock.monotonic()
        work = Path(
            tempfile.mkdtemp(
                prefix="hermes-code-",
                dir=str(self._temp_dir) if self._temp_dir is not None else None,
            )
        )
        try:
            code_path = work / "main.py"
            guard_path = work / "guard.py"
            code_path.write_text(request.code, encoding="utf-8")
            guard_path.write_text(GUARD_SOURCE, encoding="utf-8")
            allowed = os.pathsep.join(
                {*(str(path) for path in self._allowed_roots), str(work)}
            )
            argv = [
                str(self._python),
                "-I",
                "-B",
                str(guard_path),
                str(code_path),
                str(request.cwd),
                allowed,
            ]
            try:
                process = await asyncio.create_subprocess_exec(
                    *argv,
                    cwd=str(request.cwd),
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    creationflags=CREATE_NO_WINDOW,
                )
            except OSError as exc:
                return CodeResult(
                    self.name,
                    bounded_result(
                        b"",
                        f"could not start {self._python}: {exc}".encode(),
                        exit_code=127,
                        timed_out=False,
                        duration_ms=0,
                        max_output_bytes=request.max_output_bytes,
                    ),
                )
            stdout, stderr, timed_out = await communicate_bounded(process, request.timeout_s)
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
        return CodeResult(self.name, result)

    async def close(self) -> None:
        """One-shot runs leave nothing to release."""
        return

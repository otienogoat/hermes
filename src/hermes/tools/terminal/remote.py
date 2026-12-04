"""Remote terminal backends: one process lifecycle for SSH and Docker.

Both backends are *clients*: the process the runtime owns is the local `ssh` or `docker` binary, so
timeout, tree kill, output capture, and background sessions are the same code. A subclass supplies
only three facts:

* `binary` — the client to look for on `PATH`;
* `argv()` — how to turn a command plus a working directory into that client's arguments;
* `_cleanup()` — optional extra work after a kill (Docker removes the container by name).

The working directory is passed through, not translated: SSH runs `cd <cwd> && <command>` on the
remote host, so the project must live at the same absolute path there; Docker mounts the host
directory at `/workspace`. A missing remote directory is a non-zero exit with the remote shell's own
message, which is the honest outcome (PLAN.md §7.8).
"""

from __future__ import annotations

import asyncio
import contextlib
import shutil
from abc import abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from hermes.core import ids
from hermes.core.clock import Clock
from hermes.core.logging import Logger
from hermes.core.result import Err
from hermes.core.text import truncate_bytes
from hermes.tools.sandbox import PathPolicy
from hermes.tools.terminal.base import (
    CREATE_NO_WINDOW,
    DEFAULT_MAX_OUTPUT_BYTES,
    DEFAULT_TIMEOUT_S,
    KILL_GRACE_S,
    TerminalBackend,
    TerminalResult,
    UnknownTerminalSession,
    bounded_result,
    decode_output,
    kill_process_tree,
)


@dataclass
class RemoteSession:
    session_id: str
    process: asyncio.subprocess.Process
    started_at: float
    handle: str | None = None
    stdout: list[bytes] = field(default_factory=list)
    stderr: list[bytes] = field(default_factory=list)
    readers: list[asyncio.Task[None]] = field(default_factory=list)
    finished: bool = False


class RemoteTerminalBackend(TerminalBackend):
    binary: str

    def __init__(
        self,
        *,
        sandbox: PathPolicy,
        clock: Clock,
        logger: Logger,
        executable: Path | None = None,
    ) -> None:
        self._sandbox = sandbox
        self._clock = clock
        self._logger = logger
        self._executable = executable
        self._sessions: dict[str, RemoteSession] = {}

    # ------------------------------------------------------------------ contract

    @abstractmethod
    def argv(self, command: str, *, cwd: Path, session_id: str) -> list[str]:
        """The local argv that runs `command` in `cwd` on the remote side."""

    def label(self) -> str:
        """What the tool reports in metadata and logs; subclasses add their target."""
        return self.name

    # ------------------------------------------------------------------ one-shot

    async def run(
        self,
        command: str,
        *,
        cwd: Path,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
        env: Mapping[str, str] | None = None,
    ) -> TerminalResult:
        failure = self._cwd_failure(cwd, max_output_bytes)
        if failure is not None:
            return failure

        started = self._clock.monotonic()
        session_id = ids.new_call_id()
        process = await self._spawn(command, cwd=cwd, session_id=session_id, env=env)
        stdout, stderr, timed_out = await self._communicate(process, timeout_s)
        if timed_out:
            # The client was killed, so a container it started may still be running; `--rm` only
            # covers the normal exit path.
            await self._cleanup_handle(session_id)
        return self._result(
            stdout,
            stderr,
            exit_code=process.returncode if process.returncode is not None else -1,
            timed_out=timed_out,
            started=started,
            max_output_bytes=max_output_bytes,
        )

    # ------------------------------------------------------------------ background

    async def start(
        self,
        command: str,
        *,
        cwd: Path,
        env: Mapping[str, str] | None = None,
    ) -> str:
        failure = self._cwd_failure(cwd, DEFAULT_MAX_OUTPUT_BYTES)
        if failure is not None:
            raise ValueError(failure.stderr)

        session_id = ids.new_call_id()
        started = self._clock.monotonic()
        process = await self._spawn(command, cwd=cwd, session_id=session_id, env=env)
        session = RemoteSession(
            session_id=session_id,
            process=process,
            started_at=started,
            handle=self.handle_for(session_id),
        )
        session.readers = [
            asyncio.create_task(self._drain(process.stdout, session.stdout)),
            asyncio.create_task(self._drain(process.stderr, session.stderr)),
        ]
        self._sessions[session_id] = session
        self._logger.info(
            "terminal.started", session_id=session_id, pid=process.pid, backend=self.label()
        )
        return session_id

    async def poll(self, session_id: str) -> TerminalResult | None:
        session = self._require(session_id)
        if session.process.returncode is None:
            return None
        await self._settle(session)
        return self._session_result(session, timed_out=False)

    async def wait(
        self,
        session_id: str,
        *,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    ) -> TerminalResult:
        session = self._require(session_id)
        timed_out = False
        try:
            await asyncio.wait_for(session.process.wait(), timeout_s)
        except TimeoutError:
            timed_out = True
            await kill_process_tree(session.process)
            await session.process.wait()
            await self._cleanup(session)
        await self._settle(session)
        return self._session_result(
            session, timed_out=timed_out, max_output_bytes=max_output_bytes
        )

    async def log(self, session_id: str) -> str:
        session = self._require(session_id)
        if session.process.returncode is not None:
            await self._settle(session)
        stdout = decode_output(b"".join(session.stdout))
        stderr = decode_output(b"".join(session.stderr))
        return stdout + stderr

    async def kill(self, session_id: str) -> TerminalResult:
        session = self._require(session_id)
        await kill_process_tree(session.process)
        await session.process.wait()
        await self._cleanup(session)
        await self._settle(session)
        self._sessions.pop(session_id, None)
        return self._session_result(session, timed_out=False)

    async def close(self) -> None:
        for session_id in list(self._sessions):
            await self.kill(session_id)
        self._sessions.clear()

    # ------------------------------------------------------------------ hooks

    def handle_for(self, session_id: str) -> str | None:
        """A remote-side identifier a kill must also remove; `None` when the client owns it."""
        return None

    async def _cleanup(self, session: RemoteSession) -> None:
        """Best-effort remote cleanup after the client process is gone."""

    async def _cleanup_handle(self, session_id: str) -> None:
        """One-shot runs have no session record; `--rm` makes this a no-op by default."""

    # ------------------------------------------------------------------ internals

    def _binary(self) -> str:
        if self._executable is not None:
            return str(self._executable)
        found = shutil.which(self.binary)
        if found is None:
            raise FileNotFoundError(f"{self.binary} not found on PATH")
        return found

    def _cwd_failure(self, cwd: Path, max_output_bytes: int) -> TerminalResult | None:
        checked = self._sandbox.check(cwd, mode="exec", logger=self._logger)
        if isinstance(checked, Err):
            rendered, _ = truncate_bytes(checked.error.render(), max_output_bytes)
            return TerminalResult(stdout="", stderr=rendered, exit_code=126)
        if not checked.value.is_dir():
            message = f"working directory does not exist: {checked.value}"
            rendered, _ = truncate_bytes(message, max_output_bytes)
            return TerminalResult(stdout="", stderr=rendered, exit_code=127)
        return None

    async def _spawn(
        self,
        command: str,
        *,
        cwd: Path,
        session_id: str,
        env: Mapping[str, str] | None,
    ) -> asyncio.subprocess.Process:
        arguments = self.argv(command, cwd=cwd, session_id=session_id)
        environment = dict(env) if env is not None else None
        # The local cwd is only where the *client* runs; the remote cwd travels in argv.
        return await asyncio.create_subprocess_exec(
            *arguments,
            cwd=str(cwd),
            env=environment,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            creationflags=CREATE_NO_WINDOW,
        )

    async def _communicate(
        self, process: asyncio.subprocess.Process, timeout_s: float
    ) -> tuple[bytes, bytes, bool]:
        communication = asyncio.ensure_future(process.communicate())
        try:
            stdout, stderr = await asyncio.wait_for(asyncio.shield(communication), timeout_s)
            return stdout, stderr, False
        except TimeoutError:
            await kill_process_tree(process)
            try:
                stdout, stderr = await asyncio.wait_for(communication, KILL_GRACE_S)
            except TimeoutError:
                process.kill()
                stdout, stderr = await process.communicate()
            return stdout, stderr, True

    async def _drain(self, stream: asyncio.StreamReader | None, sink: list[bytes]) -> None:
        if stream is None:
            return
        while True:
            chunk = await stream.read(65536)
            if not chunk:
                return
            sink.append(chunk)

    async def _settle(self, session: RemoteSession) -> None:
        if session.finished:
            return
        await asyncio.gather(*session.readers, return_exceptions=True)
        session.finished = True

    def _session_result(
        self,
        session: RemoteSession,
        *,
        timed_out: bool,
        max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    ) -> TerminalResult:
        code = session.process.returncode
        return self._result(
            b"".join(session.stdout),
            b"".join(session.stderr),
            exit_code=code if code is not None else -1,
            timed_out=timed_out,
            started=session.started_at,
            max_output_bytes=max_output_bytes,
            session_id=session.session_id,
        )

    def _result(
        self,
        stdout: bytes,
        stderr: bytes,
        *,
        exit_code: int,
        timed_out: bool,
        started: float,
        max_output_bytes: int,
        session_id: str | None = None,
    ) -> TerminalResult:
        duration_ms = int((self._clock.monotonic() - started) * 1000)
        result = bounded_result(
            stdout,
            stderr,
            exit_code=exit_code,
            timed_out=timed_out,
            duration_ms=duration_ms,
            max_output_bytes=max_output_bytes,
            session_id=session_id,
        )
        self._logger.info(
            "terminal.finished",
            backend=self.label(),
            exit_code=exit_code,
            timed_out=timed_out,
            truncated=result.truncated,
            duration_ms=duration_ms,
        )
        return result

    def _require(self, session_id: str) -> RemoteSession:
        session = self._sessions.get(session_id)
        if session is None:
            raise UnknownTerminalSession(session_id)
        return session


def sh_quote(text: str) -> str:
    """POSIX single-quote a string: the only quoting a remote `sh -c` needs for a path."""
    return "'" + text.replace("'", "'\\''") + "'"


async def run_quietly(argv: list[str]) -> None:
    """Run a best-effort cleanup command; a failure must never mask the command's result."""
    try:
        process = await asyncio.create_subprocess_exec(
            *argv,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
            creationflags=CREATE_NO_WINDOW,
        )
    except OSError:
        return
    with contextlib.suppress(asyncio.TimeoutError):
        await asyncio.wait_for(process.wait(), KILL_GRACE_S)

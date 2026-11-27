"""Local terminal backend: PowerShell 5.1 on Windows, `sh -c` elsewhere.

Every platform fact from the audit is encoded here rather than in the tool (AGENTS.md §3):

* a temp `.ps1` written **UTF-8 with BOM**, invoked with
  `-NoProfile -NonInteractive -ExecutionPolicy Bypass -File`, then deleted;
* `-Command` and stdin are never used, so nested quotes cannot break;
* the wrapper always ends with `exit $LASTEXITCODE`, so a native command's failure propagates;
* child output is decoded as UTF-8 with replacement, then ANSI-stripped;
* a timeout kills the whole tree with `taskkill /PID <pid> /T /F`; exit 128 means "already gone".
"""

from __future__ import annotations

import asyncio
import codecs
import contextlib
import os
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from hermes.core import ids
from hermes.core.clock import Clock
from hermes.core.logging import Logger
from hermes.core.result import Err
from hermes.core.text import truncate_bytes
from hermes.tools.sandbox import PathPolicy
from hermes.tools.terminal.base import (
    DEFAULT_MAX_OUTPUT_BYTES,
    DEFAULT_TIMEOUT_S,
    TerminalBackend,
    TerminalResult,
    UnknownTerminalSession,
    decode_output,
)

TEMP_PREFIX = "hermes-"
SCRIPT_SUFFIX = ".ps1"
KILL_GRACE_S = 5.0
TASKKILL_ALREADY_GONE = 128
IS_WINDOWS = os.name == "nt"
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

WRAPPER_HEADER = """\
$ErrorActionPreference = 'Continue'
try { [Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false) } catch { }
$OutputEncoding = [Console]::OutputEncoding
$ProgressPreference = 'SilentlyContinue'
"""

WRAPPER_FOOTER = """\
if ($null -eq $LASTEXITCODE) { exit 0 }
exit $LASTEXITCODE
"""


@dataclass
class _Session:
    session_id: str
    process: asyncio.subprocess.Process
    script: Path
    started_at: float
    stdout: list[bytes] = field(default_factory=list)
    stderr: list[bytes] = field(default_factory=list)
    readers: list[asyncio.Task[None]] = field(default_factory=list)
    finished: bool = False


class LocalTerminalBackend(TerminalBackend):
    name = "local"

    def __init__(
        self,
        *,
        shell: Path,
        sandbox: PathPolicy,
        clock: Clock,
        logger: Logger,
        temp_dir: Path | None = None,
    ) -> None:
        self._shell = shell
        self._sandbox = sandbox
        self._clock = clock
        self._logger = logger
        self._temp_dir = temp_dir
        self._sessions: dict[str, _Session] = {}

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
        process, script = await self._spawn(command, cwd=cwd, env=env)
        try:
            stdout, stderr, timed_out = await self._communicate(process, timeout_s)
        finally:
            _unlink(script)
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

        started = self._clock.monotonic()
        process, script = await self._spawn(command, cwd=cwd, env=env)
        session_id = ids.new_call_id()
        session = _Session(
            session_id=session_id,
            process=process,
            script=script,
            started_at=started,
        )
        session.readers = [
            asyncio.create_task(self._drain(process.stdout, session.stdout)),
            asyncio.create_task(self._drain(process.stderr, session.stderr)),
        ]
        self._sessions[session_id] = session
        self._logger.info("terminal.started", session_id=session_id, pid=process.pid)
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
            await self._kill_tree(session.process)
            await session.process.wait()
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
        await self._kill_tree(session.process)
        await session.process.wait()
        await self._settle(session)
        self._sessions.pop(session_id, None)
        return self._session_result(session, timed_out=False)

    async def close(self) -> None:
        for session_id in list(self._sessions):
            await self.kill(session_id)
        self._sessions.clear()

    # ------------------------------------------------------------------ internals

    @staticmethod
    def shell_arguments(script: Path) -> tuple[str, ...]:
        """The only sanctioned argv shape; a test pins this (Windows acceptance case 15)."""
        return (
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(script),
        )

    def _cwd_failure(self, cwd: Path, max_output_bytes: int) -> TerminalResult | None:
        checked = self._sandbox.check(cwd, mode="exec", logger=self._logger)
        if isinstance(checked, Err):
            failure = checked.error
            rendered, _ = truncate_bytes(failure.render(), max_output_bytes)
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
        env: Mapping[str, str] | None,
    ) -> tuple[asyncio.subprocess.Process, Path]:
        if not self._shell.exists():
            raise FileNotFoundError(f"terminal shell not found: {self._shell}")
        script = self._write_script(command)
        arguments = [str(self._shell), *self.shell_arguments(script)]
        try:
            process = await self._create_process(arguments, cwd=cwd, env=env)
        except OSError:
            _unlink(script)
            raise
        return process, script

    async def _create_process(
        self,
        arguments: list[str],
        *,
        cwd: Path,
        env: Mapping[str, str] | None,
    ) -> asyncio.subprocess.Process:
        environment = dict(env) if env is not None else None
        return await asyncio.create_subprocess_exec(
            *arguments,
            cwd=str(cwd),
            env=environment,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            creationflags=CREATE_NO_WINDOW,
        )

    def _write_script(self, command: str) -> Path:
        body = WRAPPER_HEADER + command.rstrip() + "\n" + WRAPPER_FOOTER
        fd, name = tempfile.mkstemp(
            prefix=TEMP_PREFIX,
            suffix=SCRIPT_SUFFIX,
            dir=str(self._temp_dir) if self._temp_dir is not None else None,
        )
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(codecs.BOM_UTF8)
                handle.write(body.encode("utf-8"))
        except OSError:
            _unlink(Path(name))
            raise
        return Path(name)

    async def _communicate(
        self, process: asyncio.subprocess.Process, timeout_s: float
    ) -> tuple[bytes, bytes, bool]:
        communication = asyncio.ensure_future(process.communicate())
        try:
            stdout, stderr = await asyncio.wait_for(
                asyncio.shield(communication), timeout_s
            )
            return stdout, stderr, False
        except TimeoutError:
            await self._kill_tree(process)
            try:
                stdout, stderr = await asyncio.wait_for(communication, KILL_GRACE_S)
            except TimeoutError:
                process.kill()
                stdout, stderr = await process.communicate()
            return stdout, stderr, True

    async def _kill_tree(self, process: asyncio.subprocess.Process) -> None:
        if process.returncode is not None:
            return
        if not IS_WINDOWS:
            process.kill()
            return
        try:
            killer = await asyncio.create_subprocess_exec(
                "taskkill",
                "/PID",
                str(process.pid),
                "/T",
                "/F",
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
                creationflags=CREATE_NO_WINDOW,
            )
        except FileNotFoundError:
            process.kill()
            return
        code = await killer.wait()
        if code not in (0, TASKKILL_ALREADY_GONE):
            process.kill()

    async def _drain(
        self, stream: asyncio.StreamReader | None, sink: list[bytes]
    ) -> None:
        if stream is None:
            return
        while True:
            chunk = await stream.read(65536)
            if not chunk:
                return
            sink.append(chunk)

    async def _settle(self, session: _Session) -> None:
        if session.finished:
            return
        await asyncio.gather(*session.readers, return_exceptions=True)
        session.finished = True
        _unlink(session.script)

    def _session_result(
        self,
        session: _Session,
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
        out_text = decode_output(stdout)
        err_text = decode_output(stderr)
        total = len(out_text.encode("utf-8")) + len(err_text.encode("utf-8"))
        out_bounded, out_cut = truncate_bytes(out_text, max_output_bytes)
        err_bounded, err_cut = truncate_bytes(err_text, max_output_bytes)
        duration_ms = int((self._clock.monotonic() - started) * 1000)
        self._logger.info(
            "terminal.finished",
            exit_code=exit_code,
            timed_out=timed_out,
            truncated=out_cut or err_cut,
            duration_ms=duration_ms,
        )
        return TerminalResult(
            stdout=out_bounded,
            stderr=err_bounded,
            exit_code=exit_code,
            timed_out=timed_out,
            truncated=out_cut or err_cut,
            output_bytes=total,
            duration_ms=duration_ms,
            session_id=session_id,
        )

    def _require(self, session_id: str) -> _Session:
        session = self._sessions.get(session_id)
        if session is None:
            raise UnknownTerminalSession(session_id)
        return session


def _unlink(path: Path) -> None:
    # A file still open by a dying child is removed by the next run's cleanup; never mask the
    # command result because a temp file is briefly locked.
    with contextlib.suppress(OSError):
        path.unlink(missing_ok=True)


PROBE_TIMEOUT_S = 15.0
VERSION_PROBE = "Write-Output $PSVersionTable.PSVersion.ToString()"


def resolve_shell(
    choice: str, *, which: Callable[[str], str | None] = shutil.which
) -> Path | None:
    """Turn `tools.shell` into an executable path, the same way `doctor` and the tool do.

    `which` is injectable so a unit test can pin the decision without touching this machine's
    PATH; production passes the default. `auto` prefers the Windows baseline, then `pwsh`.
    """
    if choice == "auto":
        names: tuple[str, ...] = ("powershell", "pwsh") if IS_WINDOWS else ("bash", "sh")
    else:
        names = (choice,)
    for name in names:
        found = which(name)
        if found is not None:
            return Path(found)
    return None



def probe_shell_version(shell: Path, *, timeout_s: float = PROBE_TIMEOUT_S) -> str | None:
    """Return the shell's own version string, or `None` when it cannot be determined.

    `hermes doctor` needs a version, and the only honest way to get one is to ask the shell. The
    probe reuses the same wrapper contract as `run` (BOM, `-NoProfile`, `-File`) so diagnostics can
    never disagree with execution about how this shell is invoked. The script is written through
    the `mkstemp` descriptor: a second handle would keep the file locked on Windows and PowerShell
    would fail to open it.
    """
    fd, name = tempfile.mkstemp(prefix="hermes-probe-", suffix=SCRIPT_SUFFIX)
    script = Path(name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(codecs.BOM_UTF8)
            handle.write((VERSION_PROBE + "\n").encode("utf-8"))
        completed = subprocess.run(
            [str(shell), *LocalTerminalBackend.shell_arguments(script)],
            capture_output=True,
            timeout=timeout_s,
            creationflags=CREATE_NO_WINDOW,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    finally:
        _unlink(script)
    text = decode_output(completed.stdout).strip()
    return text.splitlines()[0] if text else None

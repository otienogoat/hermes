"""Terminal backend contract.

The tool layer (M2) talks to this ABC; `local.py` is the PowerShell 5.1 baseline and the only
implementation that ships in M1/M2 (SSH and Docker are M5 and capability-gated).

Two modelling decisions:

* `run()` returns a `TerminalResult` for every process outcome, including a non-zero exit and a
  timeout. A failed command is a normal fact, not an exception (AGENTS.md Rule 6).
* Background work is a first-class session (`start` → `poll` / `wait` / `log` / `kill`), not a
  `Popen` handed to the model. That is what makes cancellation and orphan cleanup possible.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Self

from hermes.core.text import strip_ansi, truncate_bytes

DEFAULT_TIMEOUT_S = 30.0
DEFAULT_MAX_OUTPUT_BYTES = 64 * 1024
OUTPUT_TRUNCATED_MARKER = "\n[output truncated]"

IS_WINDOWS = os.name == "nt"
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
TASKKILL_ALREADY_GONE = 128
KILL_GRACE_S = 5.0


@dataclass(frozen=True, slots=True)
class TerminalResult:
    stdout: str
    stderr: str
    exit_code: int
    timed_out: bool = False
    truncated: bool = False
    output_bytes: int = 0
    duration_ms: int = 0
    session_id: str | None = None

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out

    def render(self) -> str:
        """Model-facing text: explicit markers, never a Python repr (PLAN.md §7.8)."""
        parts = [f"exit_code: {self.exit_code}"]
        if self.timed_out:
            parts.append("timed_out: true")
        if self.truncated:
            parts.append("truncated: true")
        parts.append(f"stdout:\n{self.stdout}")
        if self.stderr:
            parts.append(f"stderr:\n{self.stderr}")
        return "\n".join(parts)


class UnknownTerminalSession(KeyError):
    """Programmer error: the caller asked about a session id the backend never issued."""


class TerminalBackend(ABC):
    name: ClassVar[str]

    @abstractmethod
    async def run(
        self,
        command: str,
        *,
        cwd: Path,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
        env: Mapping[str, str] | None = None,
    ) -> TerminalResult:
        """Run one command to completion, killing the whole tree on timeout."""

    @abstractmethod
    async def start(
        self,
        command: str,
        *,
        cwd: Path,
        env: Mapping[str, str] | None = None,
    ) -> str:
        """Start a background session and return its id."""

    @abstractmethod
    async def poll(self, session_id: str) -> TerminalResult | None:
        """Return the result if the session finished, else `None`. Never blocks."""

    @abstractmethod
    async def wait(
        self,
        session_id: str,
        *,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    ) -> TerminalResult:
        """Wait for a session; on timeout, kill the tree and report `timed_out`."""

    @abstractmethod
    async def log(self, session_id: str) -> str:
        """Everything the session has written so far, decoded and ANSI-stripped."""

    @abstractmethod
    async def kill(self, session_id: str) -> TerminalResult:
        """Kill the session's process tree; idempotent once it has exited."""

    @abstractmethod
    async def close(self) -> None:
        """Kill every live session and remove every wrapper script."""

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()


def decode_output(raw: bytes) -> str:
    """Child output is decoded as UTF-8, never with the console code page (AGENTS.md §3)."""
    return strip_ansi(raw.decode("utf-8", errors="replace"))


def bounded_result(
    stdout: bytes,
    stderr: bytes,
    *,
    exit_code: int,
    timed_out: bool,
    duration_ms: int,
    max_output_bytes: int,
    session_id: str | None = None,
) -> TerminalResult:
    """Decode, strip ANSI, and truncate both streams into one `TerminalResult`.

    Shared by every backend so a remote command and a local one report truncation and byte counts
    the same way; the tool layer renders whichever backend ran without a second code path.
    """
    out_text = decode_output(stdout)
    err_text = decode_output(stderr)
    total = len(out_text.encode("utf-8")) + len(err_text.encode("utf-8"))
    out_bounded, out_cut = truncate_bytes(out_text, max_output_bytes)
    err_bounded, err_cut = truncate_bytes(err_text, max_output_bytes)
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


async def kill_process_tree(process: asyncio.subprocess.Process) -> None:
    """Kill a local process and its children; exit 128 means it is already gone.

    Every backend owns a *local* process even when the command runs remotely: `ssh` and `docker`
    are clients, so the same tree-kill applies. A grandchild that outlives its parent is what makes
    `process.kill()` insufficient on Windows (AGENTS.md §3).
    """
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

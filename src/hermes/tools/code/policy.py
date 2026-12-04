"""Code-execution policy contract (M7).

`execute_code` is the one tool that runs model-authored code, so the *policy* is a plugin point and
the tool only asks it to run a request. Two policies ship:

* `DockerPolicy` — the real boundary: no network, read-only root, a read-only project mount and a
  tmpfs workdir.
* `SubprocessPolicy` — an opt-in, defence-in-depth runner (audit hook for files and sockets) for a
  machine without Docker. It is **not** a security boundary against native code; its docstring says
  so, and `hermes doctor` reports which one is active.

Both return a `TerminalResult`: a non-zero exit and a timeout are normal facts, not exceptions.
"""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from hermes.tools.terminal.base import (
    DEFAULT_MAX_OUTPUT_BYTES,
    DEFAULT_TIMEOUT_S,
    KILL_GRACE_S,
    TerminalResult,
    kill_process_tree,
)


@dataclass(frozen=True, slots=True)
class CodeRequest:
    code: str
    cwd: Path
    timeout_s: float = DEFAULT_TIMEOUT_S
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES


@dataclass(frozen=True, slots=True)
class CodeResult:
    backend: str
    result: TerminalResult

    @property
    def ok(self) -> bool:
        return self.result.ok

    @property
    def truncated(self) -> bool:
        return self.result.truncated

    def render(self) -> str:
        return f"backend: {self.backend}\n{self.result.render()}"


class CodePolicy(ABC):
    """Runs one Python program and returns its bounded output."""

    name: ClassVar[str]

    @abstractmethod
    async def run(self, request: CodeRequest) -> CodeResult:
        """Run the code to completion, killing the process tree on timeout."""

    @abstractmethod
    async def close(self) -> None:
        """Release any long-lived resource; both shipped policies are one-shot."""


async def communicate_bounded(
    process: asyncio.subprocess.Process, timeout_s: float
) -> tuple[bytes, bytes, bool]:
    """Collect output, killing the whole tree when the deadline passes.

    Shared by both policies so a Docker client and a local Python child are timed out and drained
    the same way (AGENTS.md §3: a bare `kill()` leaves grandchildren alive on Windows).
    """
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

"""Tool ABC and per-call context.

A tool is a stateless adapter: everything it needs arrives in `ToolContext` (cwd, sandbox, session
ids, logger, clock, config, per-session state). That is why the catalog can instantiate one of each
at startup and share it across every session.

`run` takes a `BaseModel`, not `**kwargs`: one schema source, one validation point, and typed
narrowing inside the tool.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, MutableMapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from pydantic import BaseModel

from hermes.config.models import ToolConfig
from hermes.core.clock import Clock
from hermes.core.delegation import DelegateFn
from hermes.core.logging import Logger
from hermes.core.result import Result
from hermes.tools.sandbox import Mode, PathPolicy
from hermes.tools.spec import Availability, ToolFailure, ToolOutput, ToolSpec

if TYPE_CHECKING:
    from hermes.core.cron import CronStore
    from hermes.core.mcp import McpBridge
    from hermes.core.recall import SessionRecall
    from hermes.core.receipts import ReceiptStore
    from hermes.memory.store import MemoryStore
    from hermes.tools.catalog import PrerequisiteProbe

ClarifyFn = Callable[[str, tuple[str, ...]], Awaitable[str | None]]
ProgressFn = Callable[[str, float | None], None]


@dataclass(frozen=True, slots=True)
class ToolContext:
    cwd: Path
    sandbox: PathPolicy
    session_id: str
    turn_id: str | None
    call_id: str
    logger: Logger
    clock: Clock
    config: ToolConfig
    state: MutableMapping[str, object] = field(default_factory=dict)
    clarify: ClarifyFn | None = None
    progress: ProgressFn | None = None
    receipts: ReceiptStore | None = None
    cron: CronStore | None = None
    memory: MemoryStore | None = None
    memory_dir: Path | None = None
    recall: SessionRecall | None = None
    delegate: DelegateFn | None = None
    mcp: McpBridge | None = None

    def resolve_path(self, raw: str, *, mode: Mode = "read") -> Result[Path, ToolFailure]:
        """The only sanctioned way for a tool to turn a string into a path."""
        return self.sandbox.check(Path(raw), mode=mode, logger=self.logger)

    def emit_progress(self, message: str, fraction: float | None = None) -> None:
        if self.progress is not None:
            self.progress(message, fraction)


class Tool(ABC):
    spec: ClassVar[ToolSpec]
    plugin: ClassVar[bool] = False

    @abstractmethod
    async def run(self, ctx: ToolContext, args: BaseModel) -> ToolOutput:
        """Execute one call. Expected failures are returned as `ToolOutput.failed`."""

    def availability(self, probe: PrerequisiteProbe) -> Availability:
        missing = tuple(
            binary for binary in self.spec.requires.binaries if not probe.has_binary(binary)
        )
        if missing:
            return Availability(
                ok=False,
                reason=f"missing binaries: {', '.join(missing)}",
                hint=self.spec.requires.hint or None,
            )
        absent = tuple(name for name in self.spec.requires.env if probe.env(name) is None)
        if absent:
            return Availability(ok=False, reason=f"missing environment: {', '.join(absent)}")
        platforms = self.spec.requires.platforms
        if platforms and probe.platform() not in platforms:
            return Availability(
                ok=False, reason=f"unsupported platform: {probe.platform()}"
            )
        return Availability(ok=True)

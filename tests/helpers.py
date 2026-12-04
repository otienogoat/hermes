"""Loop harness shared by unit and integration tests.

Everything is injected: fake clock, fake transport, in-memory stores, a temporary project root.
No test touches the network, the real clock, or the user's home directory.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from hermes.agent.approval import ApprovalPolicy
from hermes.agent.loop import AgentLoop, ApprovalHandler, ClarifyHandler
from hermes.agent.stop import Budget
from hermes.config.defaults import DEFAULT_CONFIG_YAML, default_config
from hermes.config.models import Config, LLMProfile, SessionConfig, ToolConfig
from hermes.context.compact import CompactionStrategy
from hermes.context.manager import ContextManager
from hermes.context.prompt import SystemPromptBuilder
from hermes.core.clock import FakeClock
from hermes.core.cron import CronStore
from hermes.core.events import AgentEvent
from hermes.core.logging import NullLogger
from hermes.core.mcp import McpBridge
from hermes.core.recall import SessionRecall
from hermes.core.receipts import ReceiptStore
from hermes.core.result import Err, Ok, Result
from hermes.llm.fake import FakeTransport, TurnScript
from hermes.llm.retry import RetryPolicy
from hermes.llm.tokens import HeuristicCounter
from hermes.memory.store import MemoryStore
from hermes.session.store import InMemoryEventLog, InMemorySessionStore
from hermes.tools.base import ToolContext
from hermes.tools.catalog import FakeProbe, ToolCatalog
from hermes.tools.resolver import ToolsetResolver
from hermes.tools.sandbox import RootedPathPolicy
from hermes.tools.spec import SchemaDetail


def expect_ok(result: Result[object, object]) -> object:
    assert isinstance(result, Ok), f"expected Ok, got {result!r}"
    return result.value


def expect_err(result: Result[object, object]) -> object:
    assert isinstance(result, Err), f"expected Err, got {result!r}"
    return result.error


def config_for(tmp_path: Path) -> Config:
    """The default config with its session database inside `tmp_path`.

    `build()` opens SQLite now, so a test that passed `default_config()` would write to
    `~/.hermes/hermes.db`. Every direct `build()` call uses this instead.
    """
    return default_config().model_copy(
        update={"session": SessionConfig(db_path=tmp_path / "hermes.db")}
    )


def config_yaml(tmp_path: Path) -> str:
    """The shipped config text with `session.db_path` redirected into `tmp_path`."""
    db_path = (tmp_path / "hermes.db").as_posix()
    return DEFAULT_CONFIG_YAML.replace(
        'db_path: "~/.hermes/hermes.db"', f'db_path: "{db_path}"'
    )


def wide_profile(window: int = 65_536) -> LLMProfile:
    """A fake profile whose window fits the `coding` preset.

    The shipped fake profile is 8k, which the resolver deliberately caps at six tools; a test that
    scripts `terminal` or `apply_patch` must ask for a window where those tools are in the schema,
    or it is exercising calls the model could never have made (M5 gate in `AgentLoop._execute`).
    """
    return default_config().profile("fake").model_copy(update={"context_window": window})


def discover(probe: FakeProbe | None = None) -> ToolCatalog:
    # The fake probe claims the two baseline shells so `terminal` is available in every harness;
    # tests that care about availability pass their own probe.
    catalog = expect_ok(
        ToolCatalog.discover(probe or FakeProbe(binaries=("powershell", "bash")))
    )
    assert isinstance(catalog, ToolCatalog)
    return catalog


def tool_context(
    root: Path,
    *,
    config: ToolConfig | None = None,
    session_id: str = "ses_test",
    receipts: ReceiptStore | None = None,
    cron: CronStore | None = None,
    memory: MemoryStore | None = None,
    memory_dir: Path | None = None,
    recall: SessionRecall | None = None,
) -> ToolContext:
    """A `ToolContext` for a tool unit test: temporary root, fake clock, no logger."""
    return ToolContext(
        cwd=root,
        sandbox=RootedPathPolicy(root),
        session_id=session_id,
        turn_id="trn_test",
        call_id="cal_test",
        logger=NullLogger(),
        clock=FakeClock(),
        config=config or ToolConfig(),
        receipts=receipts,
        cron=cron,
        memory=memory,
        memory_dir=memory_dir,
        recall=recall,
    )


@dataclass
class Harness:
    loop: AgentLoop
    transport: FakeTransport
    sessions: InMemorySessionStore
    events: InMemoryEventLog
    clock: FakeClock
    config: Config
    profile: LLMProfile
    catalog: ToolCatalog
    root: Path

    async def run(self, session_id: str = "ses_test") -> list[AgentEvent]:
        return [event async for event in self.loop.run(session_id)]

    async def send(self, text: str, session_id: str = "ses_test") -> list[AgentEvent]:
        await self.loop.send(session_id, text)
        return await self.run(session_id)

    @staticmethod
    def kinds(events: Sequence[AgentEvent]) -> list[str]:
        return [event.type.value for event in events]


def build_harness(
    root: Path,
    script: Sequence[TurnScript],
    *,
    config: Config | None = None,
    profile: LLMProfile | None = None,
    approval: ApprovalPolicy | None = None,
    budget: Budget | None = None,
    approval_handler: ApprovalHandler | None = None,
    clarify_handler: ClarifyHandler | None = None,
    default_text: str = "",
    detail: SchemaDetail = "summary",
    probe: FakeProbe | None = None,
    memory: MemoryStore | None = None,
    memory_dir: Path | None = None,
    recall: SessionRecall | None = None,
    compaction: CompactionStrategy | None = None,
    mcp: McpBridge | None = None,
    cron: CronStore | None = None,
) -> Harness:
    cfg = config or default_config()
    chosen = profile or cfg.profile("fake")
    catalog = discover(probe)
    counter = HeuristicCounter()
    resolver = ToolsetResolver(catalog, counter, detail=detail)
    clock = FakeClock()
    context = ContextManager(
        counter=counter,
        prompt=SystemPromptBuilder(),
        cwd=root,
        clock=clock,
        shell="powershell",
    )
    sessions = InMemorySessionStore()
    events = InMemoryEventLog(clock=clock)
    transport = FakeTransport(script, default_text=default_text)
    loop = AgentLoop(
        transport=transport,
        profile=chosen,
        catalog=catalog,
        context=context,
        resolver=resolver,
        sessions=sessions,
        events=events,
        approval=approval or ApprovalPolicy(default="deny"),
        budget=budget or Budget.from_config(cfg.agent),
        clock=clock,
        logger=NullLogger(),
        config=cfg.agent,
        tool_config=cfg.tools,
        sandbox=RootedPathPolicy(root),
        retry_policy=RetryPolicy(max_attempts=2, base_delay_s=0.0, jitter=0.0),
        context_window=chosen.context_window,
        counter=counter,
        compaction=compaction,
        config_hash="test",
        approval_handler=approval_handler,
        clarify_handler=clarify_handler,
        memory=memory,
        memory_dir=memory_dir,
        recall=recall,
        mcp=mcp,
        cron=cron,
    )
    return Harness(
        loop=loop,
        transport=transport,
        sessions=sessions,
        events=events,
        clock=clock,
        config=cfg,
        profile=chosen,
        catalog=catalog,
        root=root,
    )

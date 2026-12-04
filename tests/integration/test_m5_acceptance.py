"""M5 acceptance (PLAN.md §0.5, §12): delegation is read-only, depth 1, and returns a summary.

The parent and the child share one scripted transport, so order is deterministic: parent turn 1
calls `delegate`, the child runs to completion, then the parent's turn 2 answers.

The proof is two-sided: writing tools are absent from the child's schema *and* a call to one is
rejected as `unknown_tool`, and the file it named never appears on disk.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from hermes.agent.approval import ApprovalPolicy
from hermes.agent.loop import AgentLoop
from hermes.agent.stop import Budget
from hermes.config.defaults import default_config
from hermes.config.models import Config
from hermes.context.compact import ForkChildStrategy
from hermes.context.manager import ContextManager
from hermes.context.prompt import SystemPromptBuilder
from hermes.core.clock import FakeClock
from hermes.core.delegation import DelegateFn
from hermes.core.events import SessionEnded, ToolFailed, ToolResult
from hermes.core.logging import NullLogger
from hermes.llm.fake import FakeTransport, ScriptedCall, TurnScript
from hermes.llm.retry import RetryPolicy
from hermes.llm.tokens import HeuristicCounter
from hermes.main import make_delegate
from hermes.session.store import InMemoryEventLog, InMemorySessionStore
from hermes.tools.catalog import FakeProbe, ToolCatalog
from hermes.tools.resolver import ToolsetResolver
from hermes.tools.sandbox import RootedPathPolicy
from tests.helpers import expect_ok


def _config_with_preset(preset: str) -> Config:
    """`coding_plus` at 8k and 32k drops `delegate` by cap, so the run uses a 64k window."""
    config = default_config()
    profile = config.profile("fake").model_copy(update={"context_window": 65_536})
    return config.model_copy(
        update={
            "agent": config.agent.model_copy(update={"preset": preset}),
            "llm": config.llm.model_copy(
                update={"profiles": {**config.llm.profiles, "fake": profile}}
            ),
        }
    )


@dataclass(frozen=True, slots=True)
class Wired:
    loop: AgentLoop
    transport: FakeTransport
    sessions: InMemorySessionStore
    events: InMemoryEventLog


def build(root: Path, script: list[TurnScript], config: Config) -> Wired:
    """One parent loop wired with the production `make_delegate` over an in-memory store."""
    profile = config.profile("fake")
    catalog = expect_ok(ToolCatalog.discover(FakeProbe(binaries=("powershell", "bash"))))
    assert isinstance(catalog, ToolCatalog)
    counter = HeuristicCounter()
    resolver = ToolsetResolver(catalog, counter, detail="summary")
    clock = FakeClock()
    sessions = InMemorySessionStore()
    events = InMemoryEventLog(clock=clock)
    transport = FakeTransport(script)
    sandbox = RootedPathPolicy(root)
    context = ContextManager(
        counter=counter,
        prompt=SystemPromptBuilder(),
        cwd=root,
        clock=clock,
        shell="powershell",
    )
    retry = RetryPolicy(max_attempts=1, base_delay_s=0.0, jitter=0.0)
    delegate: DelegateFn = make_delegate(
        config=config,
        transport=transport,
        profile=profile,
        catalog=catalog,
        context=context,
        resolver=resolver,
        sessions=sessions,
        events=events,
        retry_policy=retry,
        counter=counter,
        window=profile.context_window,
        clock=clock,
        logger=NullLogger(),
        sandbox=sandbox,
    )
    loop = AgentLoop(
        transport=transport,
        profile=profile,
        catalog=catalog,
        context=context,
        resolver=resolver,
        sessions=sessions,
        events=events,
        approval=ApprovalPolicy(default="allow"),
        budget=Budget.from_config(config.agent),
        clock=clock,
        logger=NullLogger(),
        config=config.agent,
        tool_config=config.tools,
        sandbox=sandbox,
        retry_policy=retry,
        context_window=profile.context_window,
        counter=counter,
        compaction=ForkChildStrategy(),
        config_hash="test",
        delegate=delegate,
    )
    return Wired(loop=loop, transport=transport, sessions=sessions, events=events)


async def test_delegate_cannot_write_and_returns_its_summary(tmp_path: Path) -> None:
    target = tmp_path / "written-by-delegate.txt"
    script = [
        TurnScript(
            tool_calls=(
                ScriptedCall(
                    name="delegate",
                    arguments={"task": "write a file", "max_iterations": 4},
                ),
            )
        ),
        # The child tries the write it was told not to do. It is not in the schema; the call must
        # fail as unknown_tool rather than execute.
        TurnScript(
            tool_calls=(
                ScriptedCall(name="write_file", arguments={"path": target.name, "content": "x"}),
            )
        ),
        TurnScript(text="I can only read, so I did not write it."),
        TurnScript(text="Parent is done."),
    ]
    wired = build(tmp_path, script, _config_with_preset("coding_plus"))

    await wired.loop.send("ses_parent", "explore the project")
    events = [event async for event in wired.loop.run("ses_parent")]

    assert not target.exists()
    results = [event.payload for event in events if isinstance(event.payload, ToolResult)]
    assert len(results) == 1
    assert results[0].name == "delegate"
    assert "I can only read, so I did not write it." in results[0].content
    assert "session ses_" in results[0].content

    ended = [event.payload for event in events if isinstance(event.payload, SessionEnded)]
    assert ended and ended[-1].reason == "completed"

    # The child never saw a writing tool, and it never saw `delegate` (depth is 1 by construction).
    child_request = wired.transport.requests()[1]
    names = {schema.name for schema in child_request.tools}
    assert "write_file" not in names
    assert "apply_patch" not in names
    assert "terminal" not in names
    assert "delegate" not in names
    assert {"read_file", "list_dir", "search_files"} <= names

    # The child is a real session with a parent, and its write attempt is recorded there.
    child = next(
        summary
        for summary in await wired.sessions.list_sessions(limit=10)
        if summary.meta.parent_session_id == "ses_parent"
    )
    child_events = [event async for event in wired.events.read(child.meta.session_id)]
    child_failures = [
        event.payload for event in child_events if isinstance(event.payload, ToolFailed)
    ]
    assert child_failures and child_failures[0].error_code == "unavailable"
    assert "not enabled for this preset" in child_failures[0].message

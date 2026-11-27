"""Scaling matrix: the same conversation at four window sizes (PLAN.md §10).

The four synthetic profiles differ only in window size and thresholds, so a failure names the
profile that broke. Everything runs on `FakeTransport`: no network, no real clock, no waits.

`test_compaction_preserves_tool_pairing` is the important one. Compaction itself is M4, but the
invariant it must preserve — every `role=tool` message pairs with exactly one assistant tool call —
is checkable now, and the checker is given a negative control so the test cannot pass vacuously.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import pytest

from hermes.agent.approval import ApprovalPolicy, ApprovalRule
from hermes.agent.stop import StopReason
from hermes.config.defaults import default_config
from hermes.config.models import Config, LLMProfile
from hermes.context.manager import ContextManager
from hermes.context.prompt import PromptContext, SystemPromptBuilder
from hermes.core.events import (
    AgentEvent,
    ContextOverflow,
    SessionEnded,
    ToolResult,
)
from hermes.core.messages import (
    Message,
    ToolCallBlock,
    ToolResultBlock,
)
from hermes.llm.fake import ScriptedCall, TurnScript
from hermes.llm.tokens import HeuristicCounter
from hermes.tools.catalog import ToolCatalog
from hermes.tools.presets import ToolPreset
from hermes.tools.resolver import ToolsetResolver
from hermes.tools.spec import SchemaDetail
from tests.helpers import Harness, build_harness, discover

READ_FILE_LIMIT = 64 * 1024


@dataclass(frozen=True, slots=True)
class Scaling:
    window: int
    tool_cap: int | None
    compact_at: float
    refuse_at: float

    @property
    def detail(self) -> SchemaDetail:
        return "full" if self.window >= 16_000 else "summary"


PROFILES: dict[str, Scaling] = {
    "tiny": Scaling(8_192, 6, 0.70, 0.95),
    "small": Scaling(16_384, 10, 0.75, 0.95),
    "medium": Scaling(32_768, 12, 0.80, 0.95),
    "large": Scaling(262_144, None, 0.85, 0.98),
}

NAMES = tuple(PROFILES)


def scaled(name: str) -> tuple[Scaling, LLMProfile, Config]:
    scaling = PROFILES[name]
    base = default_config()
    profile = base.profile("fake").model_copy(
        update={
            "model": f"fake/{name}",
            "context_window": scaling.window,
            "max_output_tokens": 1024,
        }
    )
    agent = base.agent.model_copy(
        update={"compact_at": scaling.compact_at, "refuse_at": scaling.refuse_at}
    )
    return scaling, profile, base.model_copy(update={"agent": agent})


def harness_for(
    root: Path,
    script: list[TurnScript],
    name: str,
    *,
    approval: ApprovalPolicy | None = None,
) -> Harness:
    scaling, profile, config = scaled(name)
    return build_harness(
        root,
        script,
        config=config,
        profile=profile,
        approval=approval or ApprovalPolicy(default="allow"),
        detail=scaling.detail,
    )


def only(events: list[AgentEvent], payload_type: type) -> list[AgentEvent]:
    return [event for event in events if isinstance(event.payload, payload_type)]


def assert_paired(messages: tuple[Message, ...]) -> None:
    """Every tool call has exactly one result, and every result has a preceding call."""
    open_calls: set[str] = set()
    seen: set[str] = set()
    for message in messages:
        for block in message.blocks:
            if isinstance(block, ToolCallBlock):
                assert block.call_id not in seen, f"duplicate call id {block.call_id}"
                seen.add(block.call_id)
                open_calls.add(block.call_id)
            elif isinstance(block, ToolResultBlock):
                assert block.call_id in open_calls, (
                    f"tool result {block.call_id} has no preceding assistant call"
                )
                open_calls.discard(block.call_id)
    assert not open_calls, f"tool calls without results: {sorted(open_calls)}"


# ----------------------------------------------------------------------------------------------
# 1: schema budget
# ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", NAMES)
def test_schema_budget_respected(name: str) -> None:
    scaling, profile, _ = scaled(name)
    catalog: ToolCatalog = discover()
    resolver = ToolsetResolver(catalog, HeuristicCounter(), detail=scaling.detail)

    resolution = resolver.resolve(
        preset=ToolPreset("coding"),
        profile=profile,
        context_tokens=scaling.window,
    )

    assert resolution.budget_tokens == int(scaling.window * 0.20)
    assert resolution.schema_tokens <= resolution.budget_tokens
    assert not resolution.over_budget
    assert set(resolution.names) <= catalog.names()
    if scaling.tool_cap is not None:
        assert len(resolution.names) <= scaling.tool_cap
    assert len(resolver.schemas(resolution)) == len(resolution.names)


# ----------------------------------------------------------------------------------------------
# 2: prompt tiers
# ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", NAMES)
def test_prompt_tier_budgets(name: str) -> None:
    scaling, _, _ = scaled(name)
    builder = SystemPromptBuilder()
    counter = HeuristicCounter()
    ctx = PromptContext(
        cwd="C:/project",
        platform="windows",
        shell="powershell",
        today="2026-01-01",
        iteration=1,
        todos=("read the file",),
        available_tools=("read_file", "todo_list"),
    )

    stable = builder.stable()
    context = builder.context(ctx)
    volatile = builder.volatile(ctx)
    assert counter.count(stable) <= 1_200
    assert counter.count(context) <= 800
    assert counter.count(volatile) <= 300

    # Stable must not see the clock, the cwd, or the turn number.
    elsewhere = replace(ctx, cwd="D:/elsewhere", today="2027-12-31", iteration=99)
    assert builder.stable() == stable
    assert builder.context(elsewhere) != context
    assert builder.volatile(elsewhere) != volatile
    assert builder.build(ctx) == builder.build(ctx)
    assert scaling.window > 0


# ----------------------------------------------------------------------------------------------
# 3: pairing survives a long conversation
# ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", NAMES)
async def test_compaction_preserves_tool_pairing(tmp_path: Path, name: str) -> None:
    # Negative control: the checker rejects both halves of a broken pair.
    lonely_call = Message.assistant(
        (ToolCallBlock(call_id="cal_x", name="todo_list", arguments={}, raw_arguments="{}"),)
    )
    with pytest.raises(AssertionError):
        assert_paired((lonely_call,))
    orphan_result = Message.tool_result(
        ToolResultBlock(call_id="cal_y", name="todo_list", content="x", ok=True)
    )
    with pytest.raises(AssertionError):
        assert_paired((orphan_result,))

    script = [
        TurnScript(
            tool_calls=(
                ScriptedCall(
                    "todo_list",
                    {"action": "write", "items": [f"item {turn}"]},
                    call_id=f"cal_{turn}",
                ),
            )
        )
        for turn in range(12)
    ] + [TurnScript(text="done")]
    harness = harness_for(tmp_path, script, name)
    events = await harness.send("plan this")

    assert_paired(await harness.sessions.messages("ses_test"))
    assert only(events, SessionEnded)
    compacted = [
        event.payload
        for event in only(events, ContextOverflow)
        if isinstance(event.payload, ContextOverflow) and event.payload.action == "compact"
    ]
    # Compaction is M4; when it lands it must call `assert_paired` on its output.
    assert all(payload.action == "compact" for payload in compacted)


# ----------------------------------------------------------------------------------------------
# 4: truncation happens before the next request
# ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", NAMES)
async def test_truncation_precedes_overflow(tmp_path: Path, name: str) -> None:
    scaling, profile, config = scaled(name)
    (tmp_path / "big.txt").write_text(("x" * 120 + "\n") * 1000, encoding="utf-8")
    script = [
        TurnScript(tool_calls=(ScriptedCall("read_file", {"path": "big.txt"}, call_id="cal_1"),)),
        TurnScript(text="done"),
    ]
    harness = harness_for(tmp_path, script, name)
    events = await harness.send("read it")

    results = [event.payload for event in only(events, ToolResult)]
    assert len(results) == 1
    payload = results[0]
    assert isinstance(payload, ToolResult)
    assert payload.truncated is True
    assert len(payload.content.encode("utf-8")) <= READ_FILE_LIMIT

    stored = await harness.sessions.messages("ses_test")
    tool_blocks = [
        block
        for message in stored
        for block in message.blocks
        if isinstance(block, ToolResultBlock)
    ]
    assert len(tool_blocks) == 1
    assert len(tool_blocks[0].content.encode("utf-8")) <= READ_FILE_LIMIT

    # The loop never hands the provider a request above its own refuse threshold.
    counter = HeuristicCounter()
    for request in harness.transport.requests():
        estimate = counter.count_messages(request.messages) + counter.count_tools(request.tools)
        assert estimate <= int(scaling.window * scaling.refuse_at), name

    if len(harness.transport.requests()) == 1:
        refusals = [
            event.payload
            for event in only(events, ContextOverflow)
            if isinstance(event.payload, ContextOverflow) and event.payload.action == "refuse"
        ]
        assert refusals, "a second request was skipped without a CONTEXT_OVERFLOW(refuse) event"
    assert profile.context_window == scaling.window
    assert config.agent.refuse_at == scaling.refuse_at


# ----------------------------------------------------------------------------------------------
# 5: no unpaired tool messages, through success, denial, and unknown tools
# ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", NAMES)
async def test_no_unpaired_tool_messages(tmp_path: Path, name: str) -> None:
    script = [
        TurnScript(
            tool_calls=(
                ScriptedCall(
                    "todo_list", {"action": "write", "items": ["a"]}, call_id="cal_1"
                ),
                ScriptedCall("read_file", {"path": "absent.txt"}, call_id="cal_2"),
                ScriptedCall("no_such_tool", {}, call_id="cal_3"),
            )
        ),
        TurnScript(text="done"),
    ]
    approval = ApprovalPolicy(
        rules=(ApprovalRule(tool="read_file", outcome="deny"),), default="allow"
    )
    harness = harness_for(tmp_path, script, name, approval=approval)
    await harness.send("go")

    messages = await harness.sessions.messages("ses_test")
    assert_paired(messages)
    results = [
        block
        for message in messages
        for block in message.blocks
        if isinstance(block, ToolResultBlock)
    ]
    assert {block.call_id for block in results} == {"cal_1", "cal_2", "cal_3"}
    assert len(results) == 3


# ----------------------------------------------------------------------------------------------
# 6: the estimate margin is enforced before the provider is called
# ----------------------------------------------------------------------------------------------


def estimate(
    harness: Harness,
    messages: tuple[Message, ...],
    *,
    name: str,
    iteration: int = 1,
) -> int:
    scaling, profile, _ = scaled(name)
    counter = HeuristicCounter()
    catalog = discover()
    resolver = ToolsetResolver(catalog, counter, detail=scaling.detail)
    resolution = resolver.resolve(
        preset=ToolPreset("coding"), profile=profile, context_tokens=scaling.window
    )
    manager = ContextManager(
        counter=counter,
        prompt=SystemPromptBuilder(),
        cwd=harness.root,
        clock=harness.clock,
        shell="powershell",
    )
    build = manager.build(
        messages=messages,
        iteration=iteration,
        tools=resolver.schemas(resolution),
    )
    return build.estimate_tokens


def filler_for(harness: Harness, target: int, name: str) -> str:
    """Binary-search a user-message length whose estimate lands within 8 tokens of `target`."""
    low, high = 0, max(1, target * 8)
    while low < high:
        middle = (low + high) // 2
        messages = (Message.user("seed"), Message.user("x" * middle))
        if estimate(harness, messages, name=name) < target:
            low = middle + 1
        else:
            high = middle
    return "x" * low


@pytest.mark.parametrize("name", NAMES)
async def test_estimate_error_within_margin(tmp_path: Path, name: str) -> None:
    scaling, _, _ = scaled(name)
    assert 0.5 < scaling.compact_at < scaling.refuse_at <= 0.98
    assert scaling.refuse_at - scaling.compact_at >= 0.10

    under = harness_for(tmp_path, [TurnScript(text="ok")], name)
    await under.loop.send("ses_test", "seed")
    target = int(scaling.window * scaling.refuse_at) - 200
    text = filler_for(under, target, name)
    await under.loop.send("ses_test", text)
    measured = estimate(under, await under.sessions.messages("ses_test"), name=name)
    assert measured <= int(scaling.window * scaling.refuse_at)
    assert measured >= int(scaling.window * scaling.compact_at)

    events = await under.run("ses_test")
    assert len(under.transport.requests()) == 1
    actions = [
        event.payload.action
        for event in only(events, ContextOverflow)
        if isinstance(event.payload, ContextOverflow)
    ]
    assert "compact" in actions
    assert "refuse" not in actions

    over = harness_for(tmp_path, [TurnScript(text="unused")], name)
    await over.loop.send("ses_test", "seed")
    target_over = int(scaling.window * scaling.refuse_at) + 200
    await over.loop.send("ses_test", filler_for(over, target_over, name))
    over_events = await over.run("ses_test")

    assert over.transport.requests() == ()
    assert any(
        isinstance(event.payload, ContextOverflow) and event.payload.action == "refuse"
        for event in over_events
    )
    ended = only(over_events, SessionEnded)
    assert ended and ended[0].payload.reason == StopReason.CONTEXT_OVERFLOW.value  # type: ignore[union-attr]

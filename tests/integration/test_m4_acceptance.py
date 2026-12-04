"""M4 acceptance (PLAN.md §0.5, §12): a 60-turn session compacts and still finishes.

The model is scripted and the summarizer is extractive, so the only variables are context growth
and the compaction marker. The assertions are the milestone text: at least one compaction, a
completed session, and no unpaired tool call in the surviving transcript.
"""

from __future__ import annotations

from pathlib import Path

from hermes.agent.approval import ApprovalPolicy
from hermes.agent.stop import StopReason
from hermes.config.defaults import default_config
from hermes.context.compact import ForkChildStrategy
from hermes.core.events import AgentEvent, ContextCompacted, ContextOverflow, SessionEnded
from hermes.core.messages import Message, ToolCallBlock, ToolResultBlock
from hermes.llm.fake import ScriptedCall, TurnScript
from tests.helpers import build_harness

TURNS = 60


def only(events: list[AgentEvent], payload_type: type) -> list[AgentEvent]:
    return [event for event in events if isinstance(event.payload, payload_type)]


def assert_paired(messages: tuple[Message, ...]) -> None:
    open_calls: set[str] = set()
    for message in messages:
        for block in message.blocks:
            if isinstance(block, ToolCallBlock):
                open_calls.add(block.call_id)
            elif isinstance(block, ToolResultBlock):
                assert block.call_id in open_calls, f"orphan result {block.call_id}"
                open_calls.discard(block.call_id)
    assert not open_calls, f"unpaired calls: {sorted(open_calls)}"


def script() -> list[TurnScript]:
    turns = [
        TurnScript(
            tool_calls=(
                ScriptedCall("read_file", {"path": "log.txt"}, call_id=f"cal_{index}"),
            )
        )
        for index in range(TURNS)
    ]
    turns.append(TurnScript(text="finished"))
    return turns


async def test_sixty_turns_compact_and_finish(tmp_path: Path) -> None:
    (tmp_path / "log.txt").write_text(
        "\n".join(
            f"line {index:03d} with a little text to grow the context" for index in range(80)
        ),
        encoding="utf-8",
    )
    base = default_config()
    profile = base.profile("fake").model_copy(
        update={"context_window": 8_192, "max_output_tokens": 1_024}
    )
    agent = base.agent.model_copy(
        update={"compact_at": 0.70, "refuse_at": 0.95, "max_iterations": 90}
    )
    harness = build_harness(
        tmp_path,
        script(),
        config=base.model_copy(update={"agent": agent}),
        profile=profile,
        approval=ApprovalPolicy(default="allow"),
        compaction=ForkChildStrategy(),
    )

    events = await harness.send("read the log repeatedly")

    ended = only(events, SessionEnded)
    assert ended and ended[0].payload.reason == StopReason.COMPLETED.value  # type: ignore[union-attr]
    compacted = only(events, ContextCompacted)
    assert compacted, "the session never compacted"
    refusals = [
        event
        for event in only(events, ContextOverflow)
        if isinstance(event.payload, ContextOverflow) and event.payload.action == "refuse"
    ]
    assert not refusals

    for event in compacted:
        child_id = event.payload.child_session_id  # type: ignore[union-attr]
        assert await harness.sessions.get(child_id) is not None
        assert await harness.sessions.messages(child_id)

    surviving = await harness.sessions.messages("ses_test")
    assert_paired(surviving)
    assert len(surviving) < TURNS * 2, "compaction did not bound the working set"

"""Compaction: summarize whole turns into a child session (PLAN.md §10.4).

The strategy is a pure planner. It receives the session's messages together with their store
positions and returns what to remove, what to keep, and the summary text. The loop persists the
plan — creates the child session, appends the summary, moves the compaction marker — because
`context/` may not import `session/` (PLAN.md §1.1). That is why this is `plan()` rather than the
`compact(state)` sketched in §10.4: the sketch put a session type in this layer.

Turns are the unit, never messages. A turn begins at a user message and runs to the next one, so an
assistant tool call and its tool results are always in the same turn and compaction cannot split a
pair (§10.3). If the history holds no whole turn to remove, the plan is `None` and the loop keeps
going with a larger prompt rather than corrupting the transcript.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar, Protocol

from hermes.core.messages import Message, Role, TextBlock, ToolCallBlock, ToolResultBlock
from hermes.core.tokens import TokenCounter

__all__ = [
    "CompactionPlan",
    "CompactionStrategy",
    "ExtractiveSummarizer",
    "ForkChildStrategy",
    "IndexedMessage",
    "Summarizer",
]

SUMMARY_PREFIX = "Summary of earlier conversation, compacted to fit the context window:"
USER_CLIP = 240
ASSISTANT_CLIP = 240
TOOL_CLIP = 120


@dataclass(frozen=True, slots=True)
class IndexedMessage:
    """A message and the store position that identifies it (a message row id in SQLite)."""

    position: int
    message: Message


@dataclass(frozen=True, slots=True)
class CompactionPlan:
    summary: str
    removed: tuple[IndexedMessage, ...]
    kept: tuple[IndexedMessage, ...]
    tokens_before: int
    tokens_after: int

    @property
    def last_removed_position(self) -> int:
        return self.removed[-1].position


class Summarizer(Protocol):
    """The seam a model-backed summarizer plugs into; the default is deterministic."""

    async def summarize(
        self, messages: Sequence[Message], *, max_tokens: int, counter: TokenCounter
    ) -> str: ...


class ExtractiveSummarizer:
    """Deterministic, offline summary: one clipped line per message, trimmed to a token budget.

    A model-backed summarizer produces better prose, but it needs a provider call inside a turn that
    is already at its context limit, and it makes the §10 matrix untestable offline. This one is a
    pure function of the transcript, so compaction is reproducible and the acceptance tests are
    exact.
    """

    name: ClassVar[str] = "extractive"

    async def summarize(
        self, messages: Sequence[Message], *, max_tokens: int, counter: TokenCounter
    ) -> str:
        lines = [SUMMARY_PREFIX]
        for message in messages:
            line = _describe(message)
            if line:
                lines.append(f"- {line}")
        while len(lines) > 1 and counter.count("\n".join(lines)) > max_tokens:
            lines.pop()
        if len(lines) == 1:
            lines.append(f"- {len(messages)} messages compacted; no text to summarize.")
        return "\n".join(lines)


class CompactionStrategy(ABC):
    name: ClassVar[str]

    @abstractmethod
    async def plan(
        self,
        history: Sequence[IndexedMessage],
        *,
        budget: int,
        counter: TokenCounter,
    ) -> CompactionPlan | None:
        """Return what to compact, or `None` when nothing can go without splitting a turn."""


class ForkChildStrategy(CompactionStrategy):
    """Keep the newest whole turns, summarize the rest into a child session (PLAN.md §10.4)."""

    name: ClassVar[str] = "fork_child"

    def __init__(
        self,
        *,
        summarizer: Summarizer | None = None,
        keep_recent_turns: int = 6,
        summary_max_tokens: int = 800,
    ) -> None:
        if keep_recent_turns < 1:
            raise ValueError("keep_recent_turns must be at least 1")
        if summary_max_tokens < 64:
            raise ValueError("summary_max_tokens must be at least 64")
        self._summarizer = summarizer or ExtractiveSummarizer()
        self._keep = keep_recent_turns
        self._summary_max_tokens = summary_max_tokens

    async def plan(
        self,
        history: Sequence[IndexedMessage],
        *,
        budget: int,
        counter: TokenCounter,
    ) -> CompactionPlan | None:
        prefix, turns = _split_turns(history)
        # A lone turn cannot be compacted without splitting it, and a single turn bigger than the
        # window is a truncation problem, not a summarization one.
        if len(turns) < 2:
            return None

        tokens_before = counter.count_messages([item.message for item in history])
        last_user = next(
            (index for index in range(len(turns) - 1, -1, -1)
             if turns[index][0].message.role is Role.USER),
            None,
        )
        max_keep = min(self._keep, len(turns) - 1)
        # Start from the configured tail and keep fewer whole steps only when the window demands
        # it. On an 8k model six steps can be larger than the whole budget; refusing to compact
        # because the preferred tail does not fit is how a long session overflows. The newest user
        # message is always kept verbatim: it is the instruction the model is still working on.
        for keep in range(max_keep, -1, -1):
            keep_indices = set(range(len(turns) - keep, len(turns)))
            if last_user is not None:
                keep_indices.add(last_user)
            kept_turns = [turn for index, turn in enumerate(turns) if index in keep_indices]
            removed_turns = [turn for index, turn in enumerate(turns) if index not in keep_indices]
            removed = (*prefix, *(item for turn in removed_turns for item in turn))
            if not removed:
                continue
            summary = await self._summarizer.summarize(
                [item.message for item in removed],
                max_tokens=self._summary_max_tokens,
                counter=counter,
            )
            kept = tuple(item for turn in kept_turns for item in turn)
            tokens_after = counter.count_messages(
                [Message.system(summary), *(item.message for item in kept)]
            )
            fits = tokens_after <= budget or keep == 0
            if tokens_after < tokens_before and fits:
                return CompactionPlan(
                    summary=summary,
                    removed=tuple(removed),
                    kept=kept,
                    tokens_before=tokens_before,
                    tokens_after=tokens_after,
                )
        return None


def _split_turns(
    history: Sequence[IndexedMessage],
) -> tuple[tuple[IndexedMessage, ...], tuple[tuple[IndexedMessage, ...], ...]]:
    """Split into compaction units: a user message, or an assistant step plus its tool results.

    The agent loop runs many assistant steps under one user message, so splitting only at user
    messages would make a long tool loop un-compactable. System messages (old summaries) are the
    removable prefix: the new summary supersedes them, so they never accumulate.
    """
    prefix: list[IndexedMessage] = []
    turns: list[list[IndexedMessage]] = []
    for item in history:
        role = item.message.role
        if role is Role.SYSTEM:
            prefix.append(item)
        elif role in (Role.USER, Role.ASSISTANT):
            turns.append([item])
        elif turns:
            turns[-1].append(item)
        else:
            prefix.append(item)
    return tuple(prefix), tuple(tuple(turn) for turn in turns)


def _describe(message: Message) -> str:
    """One line for the summary: role plus the first useful text, clipped."""
    parts: list[str] = []
    for block in message.blocks:
        if isinstance(block, TextBlock):
            parts.append(block.text)
        elif isinstance(block, ToolCallBlock):
            parts.append(f"called {block.name}({block.raw_arguments})")
        elif isinstance(block, ToolResultBlock):
            parts.append(f"{block.name} returned: {block.content}")
    text = " ".join(" ".join(parts).split())
    if not text:
        return ""
    clip = (
        TOOL_CLIP
        if message.role is Role.TOOL
        else USER_CLIP
        if message.role is Role.USER
        else ASSISTANT_CLIP
    )
    suffix = "..." if len(text) > clip else ""
    return f"{message.role.value}: {text[:clip]}{suffix}"

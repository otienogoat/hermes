"""The `session_search` tool: formatting, empty results, and the unavailable path."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from hermes.core.recall import RecallHit, RecallKind
from hermes.tools.builtin.session_search import SessionSearch, SessionSearchArgs
from hermes.tools.spec import ApprovalKind, ToolErrorCode
from tests.helpers import tool_context

WHEN = datetime(2026, 11, 20, 9, 30, tzinfo=UTC)


class FakeRecall:
    def __init__(self, hits: tuple[RecallHit, ...]) -> None:
        self.hits = hits
        self.calls: list[tuple[str, int]] = []

    async def search(self, query: str, *, limit: int = 10) -> tuple[RecallHit, ...]:
        self.calls.append((query, limit))
        return self.hits[:limit]


def hit(session_id: str, position: int, snippet: str) -> RecallHit:
    return RecallHit(
        session_id=session_id,
        position=position,
        kind=RecallKind.MESSAGE,
        label="user",
        ts=WHEN,
        snippet=snippet,
    )


async def test_hits_are_rendered_with_session_and_date(tmp_path: Path) -> None:
    recall = FakeRecall((hit("ses_a", 3, "the [deploy] key"),))
    ctx = tool_context(tmp_path, recall=recall)

    result = await SessionSearch().run(ctx, SessionSearchArgs(query="deploy key", limit=5))

    assert result.ok
    assert "1 match(es) for 'deploy key'" in result.content
    assert "ses_a #3 [message:user] 2026-11-20: the [deploy] key" in result.content
    assert recall.calls == [("deploy key", 5)]


async def test_no_hits_is_success_not_failure(tmp_path: Path) -> None:
    ctx = tool_context(tmp_path, recall=FakeRecall(()))
    result = await SessionSearch().run(ctx, SessionSearchArgs(query="nothing here"))
    assert result.ok
    assert result.content == "no matches for 'nothing here'"


async def test_missing_recall_is_unavailable(tmp_path: Path) -> None:
    ctx = tool_context(tmp_path, recall=None)
    result = await SessionSearch().run(ctx, SessionSearchArgs(query="anything"))
    assert not result.ok
    assert result.failure is not None
    assert result.failure.code is ToolErrorCode.UNAVAILABLE


def test_spec_is_read_only() -> None:
    assert SessionSearch.spec.approval is ApprovalKind.NEVER
    assert SessionSearch.spec.concurrency_safe is True
    assert SessionSearch.spec.idempotent is True

"""`web_search`: HTML parsing, provider selection, and the rendered result shape.

The network is replaced at the module boundary; the parser is exercised against a fixture that
mirrors DuckDuckGo's markup, including its redirect wrapper.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from hermes.core.result import Err, Ok
from hermes.tools.builtin import web_search as module
from hermes.tools.builtin.web_search import WebSearch, WebSearchArgs
from hermes.tools.spec import ToolErrorCode, ToolFailure, ToolOutput
from hermes.tools.web.fetch import FetchResult
from hermes.tools.web.search import SearchHit, parse_duckduckgo, search_web
from tests.helpers import tool_context

RESULTS_HTML = (
    '<html><body><div class="result">'
    '<h2><a class="result__a" '
    'href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fdocs.python.org%2F3%2F&amp;rut=x">'
    "Python docs</a></h2>"
    '<a class="result__snippet">The <b>official</b> documentation.</a>'
    "</div><div class=\"result\">"
    '<h2><a class="result__a" href="https://example.org/guide">A guide</a></h2>'
    '<a class="result__snippet">How to do the thing.</a>'
    "</div></body></html>"
)


def hit(index: int = 1) -> SearchHit:
    return SearchHit(title=f"Title {index}", url=f"https://e{index}.com", snippet="Snippet")


async def run(root: Path, *, query: str = "python", limit: int = 5) -> ToolOutput:
    return await WebSearch().run(
        tool_context(root), WebSearchArgs(query=query, limit=limit)
    )


def test_parser_unwraps_redirects_and_keeps_order() -> None:
    hits = parse_duckduckgo(RESULTS_HTML)

    assert [item.title for item in hits] == ["Python docs", "A guide"]
    assert hits[0].url == "https://docs.python.org/3/"
    assert hits[0].snippet == "The official documentation."
    assert hits[1].url == "https://example.org/guide"


def test_parser_keeps_a_title_that_has_no_snippet() -> None:
    hits = parse_duckduckgo('<a class="result__a" href="https://one.example">One</a>')

    assert hits == (SearchHit(title="One", url="https://one.example", snippet=""),)


def test_provider_none_is_unavailable() -> None:
    result = search_web(
        "python",
        provider="none",
        endpoint="https://example.com/",
        limit=5,
        timeout_s=1.0,
        max_bytes=1024,
        user_agent="test",
    )

    assert isinstance(result, Err)
    assert result.error.code is ToolErrorCode.UNAVAILABLE


def test_a_provider_error_status_is_retryable(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_fetch(*_: object, **__: object) -> object:
        return Ok(
            FetchResult(
                url="https://search.example/",
                status=503,
                content_type="text/html",
                charset="utf-8",
                body=b"busy",
                truncated=False,
            )
        )

    monkeypatch.setattr("hermes.tools.web.search.fetch_url", fake_fetch)
    result = search_web(
        "python",
        provider="duckduckgo",
        endpoint="https://search.example/",
        limit=5,
        timeout_s=1.0,
        max_bytes=1024,
        user_agent="test",
    )

    assert isinstance(result, Err)
    assert result.error.retryable is True


def test_hits_are_capped_at_the_requested_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_fetch(*_: object, **__: object) -> object:
        return Ok(
            FetchResult(
                url="https://search.example/",
                status=200,
                content_type="text/html",
                charset="utf-8",
                body=RESULTS_HTML.encode("utf-8"),
                truncated=False,
            )
        )

    monkeypatch.setattr("hermes.tools.web.search.fetch_url", fake_fetch)
    result = search_web(
        "python",
        provider="duckduckgo",
        endpoint="https://search.example/",
        limit=1,
        timeout_s=1.0,
        max_bytes=1024,
        user_agent="test",
    )

    assert isinstance(result, Ok)
    assert len(result.value) == 1


async def test_the_tool_renders_numbered_hits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_search(*_: object, **__: object) -> object:
        return Ok((hit(1), hit(2)))

    monkeypatch.setattr(module, "search_web", fake_search)

    output = await run(tmp_path)

    assert output.ok
    assert "2 result(s)" in output.content
    assert "1. Title 1" in output.content
    assert "https://e2.com" in output.content


async def test_an_empty_search_is_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_search(*_: object, **__: object) -> object:
        return Ok(())

    monkeypatch.setattr(module, "search_web", fake_search)

    output = await run(tmp_path, query="nothing at all")

    assert output.ok
    assert "no results" in output.content


async def test_a_provider_failure_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_search(*_: object, **__: object) -> object:
        return Err(ToolFailure(ToolErrorCode.UNAVAILABLE, "search provider returned HTTP 503"))

    monkeypatch.setattr(module, "search_web", fake_search)

    output = await run(tmp_path)

    assert not output.ok
    assert output.failure is not None
    assert output.failure.code is ToolErrorCode.UNAVAILABLE


def test_spec_is_network_approved_and_names_the_query() -> None:
    spec = WebSearch.spec

    assert spec.approval.value == "network"
    assert spec.subject == "query"
    assert spec.concurrency_safe is True
    assert spec.idempotent is True

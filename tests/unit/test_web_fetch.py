"""`web_fetch`: rendering, truncation, statuses, and the fetch-level scheme guard.

No test here touches the network: `fetch_url` is replaced at the tool's module boundary, and the
real function is only called for inputs rejected before a socket is opened.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from hermes.core.result import Err, Ok
from hermes.tools.builtin import web_fetch as module
from hermes.tools.builtin.web_fetch import WebFetch, WebFetchArgs
from hermes.tools.spec import ToolErrorCode, ToolFailure, ToolOutput
from hermes.tools.web.fetch import FetchResult, fetch_url, html_to_text
from tests.helpers import tool_context


def page(
    body: str,
    *,
    status: int = 200,
    content_type: str = "text/html",
    charset: str | None = "utf-8",
    truncated: bool = False,
) -> FetchResult:
    return FetchResult(
        url="https://example.com/final",
        status=status,
        content_type=content_type,
        charset=charset,
        body=body.encode("utf-8"),
        truncated=truncated,
    )


def serve(monkeypatch: pytest.MonkeyPatch, result: object) -> None:
    def fake_fetch(url: str, **_: object) -> object:
        return result

    monkeypatch.setattr(module, "fetch_url", fake_fetch)


async def run(
    root: Path, *, url: str = "https://example.com", extract_text: bool = True
) -> ToolOutput:
    return await WebFetch().run(
        tool_context(root), WebFetchArgs(url=url, extract_text=extract_text)
    )


async def test_html_is_rendered_as_text_with_its_title(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    serve(
        monkeypatch,
        Ok(
            page(
                "<html><head><title>Example &amp; Co</title></head>"
                "<body><h1>Hello</h1><p>World</p></body></html>"
            )
        ),
    )

    output = await run(tmp_path)

    assert output.ok
    assert "status: 200" in output.content
    assert "Example & Co" in output.content
    assert "Hello" in output.content
    assert "<h1>" not in output.content


async def test_extract_text_false_keeps_the_raw_body(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    serve(monkeypatch, Ok(page("<html><body><p>raw</p></body></html>")))

    output = await run(tmp_path, extract_text=False)

    assert output.ok
    assert "<p>raw</p>" in output.content


async def test_non_html_is_returned_verbatim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    serve(monkeypatch, Ok(page('{"ok": true}', content_type="application/json")))

    output = await run(tmp_path)

    assert output.ok
    assert '{"ok": true}' in output.content


async def test_an_error_status_is_a_result_not_a_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    serve(monkeypatch, Ok(page("missing", status=404, content_type="text/plain")))

    output = await run(tmp_path)

    assert output.ok
    assert "status: 404" in output.content
    assert "missing" in output.content


async def test_a_transport_failure_keeps_its_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    serve(
        monkeypatch,
        Err(ToolFailure(ToolErrorCode.UNAVAILABLE, "fetch failed: name resolution")),
    )

    output = await run(tmp_path)

    assert not output.ok
    assert output.failure is not None
    assert output.failure.code is ToolErrorCode.UNAVAILABLE


async def test_truncation_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    serve(monkeypatch, Ok(page("x" * 500, truncated=True)))

    output = await run(tmp_path)

    assert output.ok
    assert output.truncated
    assert "truncated: true" in output.content


@pytest.mark.parametrize(
    "url", ["file:///C:/Windows/win.ini", "ftp://example.com/x", "example.com"]
)
def test_only_http_and_https_reach_a_socket(url: str) -> None:
    result = fetch_url(url, timeout_s=1.0, max_bytes=1024, user_agent="test")

    assert isinstance(result, Err)
    assert result.error.code is ToolErrorCode.INVALID_ARGUMENTS


def test_html_to_text_drops_scripts_and_keeps_blocks() -> None:
    title, text = html_to_text(
        "<html><head><title>T</title><style>p{color:red}</style></head>"
        "<body><script>alert(1)</script><p>one</p><p>two <b>bold</b></p></body></html>"
    )

    assert title == "T"
    assert text == "one\ntwo bold"


def test_spec_is_network_approved_and_names_the_url() -> None:
    spec = WebFetch.spec

    assert spec.approval.value == "network"
    assert spec.subject == "url"
    assert spec.concurrency_safe is True
    assert spec.idempotent is True

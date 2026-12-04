"""Web search behind a provider seam.

The provider is configuration, not code: `tools.web.search_provider: none | duckduckgo` selects it,
and `search_endpoint` makes the HTML provider usable against a self-hosted instance or a test
server. Only the HTML endpoint is implemented; an API-key provider is a later row, not a hidden
default.

Parsing is `html.parser`, not a regex: DuckDuckGo's markup is nested, and a regex over it breaks on
the first attribute reordering.
"""

from __future__ import annotations

from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Final
from urllib.parse import parse_qs, urlencode, urlsplit

from hermes.core.result import Err, Ok, Result
from hermes.tools.spec import ToolErrorCode, ToolFailure
from hermes.tools.web.fetch import fetch_url

RETRYABLE_STATUSES: Final = frozenset({429, 500, 502, 503, 504})


@dataclass(frozen=True, slots=True)
class SearchHit:
    title: str
    url: str
    snippet: str

    def render(self) -> str:
        lines = [self.title, self.url]
        if self.snippet:
            lines.append(self.snippet)
        return "\n".join(lines)


class _DuckDuckGoParser(HTMLParser):
    """Collect `result__a` titles and `result__snippet` text, in document order."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.hits: list[SearchHit] = []
        self._capture: str | None = None
        self._buffer: list[str] = []
        self._href = ""
        self._pending_title = ""
        self._pending_url = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag != "a":
            return
        values = dict(attrs)
        classes = (values.get("class") or "").split()
        if "result__a" in classes:
            self._start("title", values.get("href") or "")
        elif "result__snippet" in classes:
            self._start("snippet", "")

    def handle_endtag(self, tag: str) -> None:
        if tag != "a" or self._capture is None:
            return
        text = " ".join("".join(self._buffer).split())
        if self._capture == "title":
            self._flush_pending()
            self._pending_title = text
            self._pending_url = _decode_redirect(self._href)
        elif self._pending_title:
            self.hits.append(
                SearchHit(title=self._pending_title, url=self._pending_url, snippet=text)
            )
            self._pending_title = ""
            self._pending_url = ""
        self._capture = None
        self._buffer = []

    def handle_data(self, data: str) -> None:
        if self._capture is not None:
            self._buffer.append(data)

    def close(self) -> None:
        super().close()
        self._flush_pending()

    def _start(self, kind: str, href: str) -> None:
        self._capture = kind
        self._buffer = []
        self._href = href

    def _flush_pending(self) -> None:
        if not self._pending_title:
            return
        self.hits.append(
            SearchHit(title=self._pending_title, url=self._pending_url, snippet="")
        )
        self._pending_title = ""
        self._pending_url = ""


def _decode_redirect(href: str) -> str:
    """DuckDuckGo wraps result links as `/l/?uddg=<encoded target>`; unwrap the target."""
    if href.startswith("//"):
        href = f"https:{href}"
    parts = urlsplit(href)
    if parts.netloc.endswith("duckduckgo.com") and parts.path.startswith("/l/"):
        target = parse_qs(parts.query).get("uddg", [])
        if target:
            return target[0]
    return href


def parse_duckduckgo(document: str) -> tuple[SearchHit, ...]:
    parser = _DuckDuckGoParser()
    parser.feed(document)
    parser.close()
    return tuple(parser.hits)


def search_web(
    query: str,
    *,
    provider: str,
    endpoint: str,
    limit: int,
    timeout_s: float,
    max_bytes: int,
    user_agent: str,
) -> Result[tuple[SearchHit, ...], ToolFailure]:
    if provider == "none":
        return Err(
            ToolFailure(
                ToolErrorCode.UNAVAILABLE,
                "web search is disabled by configuration",
                hint="set tools.web.search_provider in config.yaml",
            )
        )
    if provider != "duckduckgo":
        return Err(
            ToolFailure(
                ToolErrorCode.UNAVAILABLE, f"unknown search provider: {provider}"
            )
        )

    separator = "&" if "?" in endpoint else "?"
    url = f"{endpoint}{separator}{urlencode({'q': query})}"
    fetched = fetch_url(
        url,
        timeout_s=timeout_s,
        max_bytes=max_bytes,
        user_agent=user_agent,
    )
    if isinstance(fetched, Err):
        return Err(fetched.error)
    result = fetched.value
    if result.status >= 400:
        return Err(
            ToolFailure(
                ToolErrorCode.UNAVAILABLE,
                f"search provider returned HTTP {result.status}",
                retryable=result.status in RETRYABLE_STATUSES,
            )
        )
    hits = parse_duckduckgo(result.text())
    return Ok(hits[:limit])

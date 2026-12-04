"""One HTTP GET, with the platform facts made explicit.

`urllib` is stdlib, so no dependency is added for the most common agent action (reading docs).
The call is blocking, so the tool runs it in a worker thread; nothing here touches the event loop.

Two decisions worth stating:

- **Any HTTP status is a result.** A 404 is information, like a non-zero exit from `terminal`; only
  a transport failure (DNS, refused connection, timeout) is a tool failure.
- **HTML is converted to text, never rendered.** There is no JS engine and no headless browser;
  `extract_text` is a parser over the served bytes.
"""

from __future__ import annotations

from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Final
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from hermes.core.result import Err, Ok, Result
from hermes.tools.spec import ToolErrorCode, ToolFailure

ALLOWED_SCHEMES: Final = frozenset({"http", "https"})
HTML_TYPES: Final = frozenset({"text/html", "application/xhtml+xml"})
_ACCEPT: Final = (
    "text/html,application/xhtml+xml,text/plain;q=0.9,application/json;q=0.8,*/*;q=0.5"
)


@dataclass(frozen=True, slots=True)
class FetchResult:
    """What the server said, after the byte cap was applied."""

    url: str
    status: int
    content_type: str
    charset: str | None
    body: bytes
    truncated: bool

    def text(self) -> str:
        """Decode with the declared charset, falling back to UTF-8 with replacement.

        A wrong or unknown charset must not raise: the bytes are already the answer, and the model
        can still read most of a mis-decoded page.
        """
        try:
            return self.body.decode(self.charset or "utf-8", errors="replace")
        except LookupError:
            return self.body.decode("utf-8", errors="replace")


def fetch_url(
    url: str,
    *,
    timeout_s: float,
    max_bytes: int,
    user_agent: str,
) -> Result[FetchResult, ToolFailure]:
    """Fetch `url`, returning every HTTP status as `Ok` and only transport problems as `Err`."""
    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    if scheme not in ALLOWED_SCHEMES:
        return Err(
            ToolFailure(
                ToolErrorCode.INVALID_ARGUMENTS,
                f"unsupported scheme: {scheme or '(none)'}",
                hint="only http and https are allowed",
            )
        )
    if not parts.netloc:
        return Err(
            ToolFailure(ToolErrorCode.INVALID_ARGUMENTS, f"missing host: {url}")
        )

    request = Request(url, headers={"User-Agent": user_agent, "Accept": _ACCEPT})
    try:
        with urlopen(request, timeout=timeout_s) as response:
            return Ok(_collect(response, url, max_bytes))
    except HTTPError as exc:
        try:
            return Ok(_collect(exc, url, max_bytes))
        finally:
            exc.close()
    except TimeoutError:
        return Err(
            ToolFailure(
                ToolErrorCode.TIMEOUT,
                f"timed out after {timeout_s:g}s: {url}",
                retryable=True,
            )
        )
    except URLError as exc:
        return Err(
            ToolFailure(
                ToolErrorCode.UNAVAILABLE,
                f"fetch failed: {exc.reason}",
                retryable=True,
                hint="check the URL and this machine's network access",
            )
        )
    except OSError as exc:
        return Err(
            ToolFailure(ToolErrorCode.UNAVAILABLE, f"fetch failed: {exc}", retryable=True)
        )


def _collect(response: object, url: str, max_bytes: int) -> FetchResult:
    headers = response.headers  # type: ignore[attr-defined]
    body = response.read(max_bytes + 1)  # type: ignore[attr-defined]
    truncated = len(body) > max_bytes
    if truncated:
        body = body[:max_bytes]
    raw_status = getattr(response, "status", None) or getattr(response, "code", None)
    status = raw_status if isinstance(raw_status, int) and raw_status > 0 else 200
    final_url = response.geturl()  # type: ignore[attr-defined]
    return FetchResult(
        url=final_url or url,
        status=status,
        content_type=headers.get_content_type() if headers else "",
        charset=headers.get_content_charset() if headers else None,
        body=body,
        truncated=truncated,
    )


class _TextExtractor(HTMLParser):
    SKIP: Final = frozenset({"script", "style", "noscript", "template", "svg", "iframe"})
    BLOCK: Final = frozenset(
        {
            "address",
            "article",
            "aside",
            "blockquote",
            "br",
            "dd",
            "div",
            "dl",
            "dt",
            "fieldset",
            "figcaption",
            "figure",
            "footer",
            "form",
            "h1",
            "h2",
            "h3",
            "h4",
            "h5",
            "h6",
            "header",
            "hr",
            "li",
            "main",
            "nav",
            "ol",
            "p",
            "pre",
            "section",
            "table",
            "tbody",
            "td",
            "th",
            "thead",
            "tr",
            "ul",
        }
    )

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title_parts: list[str] = []
        self.parts: list[str] = []
        self._skip = 0
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        del attrs
        if tag == "title":
            self._in_title = True
            return
        if tag in self.SKIP:
            self._skip += 1
            return
        if tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False
            return
        if tag in self.SKIP:
            self._skip = max(0, self._skip - 1)
            return
        if tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title_parts.append(data)
            return
        if not self._skip:
            self.parts.append(data)


def html_to_text(document: str) -> tuple[str, str]:
    """Return `(title, body)` with tags dropped, block boundaries kept, and blanks collapsed."""
    parser = _TextExtractor()
    parser.feed(document)
    parser.close()
    title = " ".join("".join(parser.title_parts).split())
    lines = [" ".join(line.split()) for line in "".join(parser.parts).splitlines()]
    body = "\n".join(line for line in lines if line)
    return title, body

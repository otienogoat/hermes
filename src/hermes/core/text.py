"""Text helpers: ANSI stripping, byte-aware truncation, secret redaction, one-line previews.

Kept in `core` because three layers need them: tools truncate output, events redact previews, and
the CLI strips colour codes from child-process output.
"""

from __future__ import annotations

import re

ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_SECRET_RE = re.compile(
    r"(?i)\b(api[_-]?key|token|secret|password|authorization|bearer)\b\s*[:=]?\s*([A-Za-z0-9._\-]{8,})"
)
_SK_RE = re.compile(r"\bsk-[A-Za-z0-9\-_]{12,}\b")


def strip_ansi(text: str) -> str:
    return ANSI_RE.sub("", text)


def truncate_bytes(text: str, max_bytes: int) -> tuple[str, bool]:
    """Truncate on a character boundary so the result is always valid UTF-8.

    Returns ``(text, truncated)``. Never raises on binary-ish input: callers pass decoded text.
    """
    if max_bytes <= 0:
        return "", bool(text)
    encoded = text.encode("utf-8", errors="replace")
    if len(encoded) <= max_bytes:
        return text, False
    cut = encoded[:max_bytes].decode("utf-8", errors="ignore")
    return cut, True


def redact(text: str) -> str:
    """Mask values that look like credentials. Best effort by design: previews only."""
    redacted = _SK_RE.sub("sk-***", text)
    return _SECRET_RE.sub(lambda m: f"{m.group(1)}=***", redacted)


def one_line(text: str, limit: int = 200) -> str:
    """Collapse whitespace, strip ANSI, redact, and cap length for event previews."""
    collapsed = " ".join(strip_ansi(text).split())
    clipped = collapsed if len(collapsed) <= limit else collapsed[: limit - 1] + "\u2026"
    return redact(clipped)

"""Console construction for every terminal surface.

Our own markers are ASCII (AGENTS.md §3), but model and file content is not ours to constrain: a
smart quote or an emoji from a tool result must become `?`, never a `UnicodeEncodeError` that ends
the turn. The audited Windows console is code page 437, and a redirected stream is often cp1252;
neither can encode everything a model emits. Setting `errors="replace"` on the process stream keeps
Rich's rendering total.
"""

from __future__ import annotations

import sys
from contextlib import suppress
from typing import TextIO

from rich.console import Console


def make_console(file: TextIO | None = None) -> Console:
    """Return a console whose stream replaces unencodable characters instead of raising."""
    stream = sys.stdout if file is None else file
    reconfigure = getattr(stream, "reconfigure", None)
    if callable(reconfigure):
        # A detached or already-closed stream still gets a Console; the process is ending.
        with suppress(OSError, ValueError):
            reconfigure(errors="replace")
    return Console(file=stream)

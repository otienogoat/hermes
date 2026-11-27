"""Terminal backends.

`base.py` is the ABC the tool layer consumes; `local.py` is the PowerShell 5.1 baseline. SSH and
Docker arrive in M5 and are capability-gated, so nothing above this package may assume a particular
transport.
"""

from __future__ import annotations

from hermes.tools.terminal.base import (
    DEFAULT_MAX_OUTPUT_BYTES,
    DEFAULT_TIMEOUT_S,
    TerminalBackend,
    TerminalResult,
    UnknownTerminalSession,
    decode_output,
)
from hermes.tools.terminal.local import LocalTerminalBackend

__all__ = [
    "DEFAULT_MAX_OUTPUT_BYTES",
    "DEFAULT_TIMEOUT_S",
    "LocalTerminalBackend",
    "TerminalBackend",
    "TerminalResult",
    "UnknownTerminalSession",
    "decode_output",
]

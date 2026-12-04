"""Time-ordered identifiers.

Format: ``<prefix>_<11 hex chars of milliseconds><12 hex chars of randomness>``. Hex keeps ids
readable in logs and sortable by creation time, which matters for event logs and session listings.
Not a ULID: no canonical spec to implement, and 23 chars is short enough for a CLI.
"""

from __future__ import annotations

import secrets
import time

SESSION = "ses"
TURN = "trn"
EVENT = "evt"
CALL = "cal"
RECEIPT = "rcp"
CRON = "crn"


def _new(prefix: str) -> str:
    millis = int(time.time() * 1000) & 0xFFFFFFFFFF
    return f"{prefix}_{millis:011x}{secrets.token_hex(6)}"


def new_session_id() -> str:
    return _new(SESSION)


def new_turn_id() -> str:
    return _new(TURN)


def new_event_id() -> str:
    return _new(EVENT)


def new_call_id() -> str:
    return _new(CALL)


def new_receipt_id() -> str:
    return _new(RECEIPT)


def new_cron_id() -> str:
    return _new(CRON)

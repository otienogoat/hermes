"""Structured logging.

`structlog`-style key/value logging over the stdlib, because the stack table pins no logging
dependency. Every log line is ``event key=value key=value``; ``configure_logging`` is called once by
the composition root and never by a library module.
"""

from __future__ import annotations

import logging
import sys
from typing import Protocol, TextIO

from hermes.core.text import redact


class Logger(Protocol):
    def debug(self, event: str, **fields: object) -> None: ...
    def info(self, event: str, **fields: object) -> None: ...
    def warning(self, event: str, **fields: object) -> None: ...
    def error(self, event: str, **fields: object) -> None: ...


class _FieldsFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        fields: dict[str, object] = getattr(record, "fields", {})
        rendered = " ".join(
            f"{key}={redact(str(value))}" for key, value in sorted(fields.items())
        )
        head = f"{record.levelname.lower():<7} {record.getMessage()}"
        return f"{head} {rendered}".rstrip()


class StdLogger:
    """Adapter over `logging.Logger` that accepts keyword fields."""

    def __init__(self, name: str) -> None:
        self._log = logging.getLogger(name)

    def _emit(self, level: int, event: str, fields: dict[str, object]) -> None:
        if self._log.isEnabledFor(level):
            self._log.log(level, event, extra={"fields": fields})

    def debug(self, event: str, **fields: object) -> None:
        self._emit(logging.DEBUG, event, fields)

    def info(self, event: str, **fields: object) -> None:
        self._emit(logging.INFO, event, fields)

    def warning(self, event: str, **fields: object) -> None:
        self._emit(logging.WARNING, event, fields)

    def error(self, event: str, **fields: object) -> None:
        self._emit(logging.ERROR, event, fields)


class NullLogger:
    def debug(self, event: str, **fields: object) -> None:
        del event, fields

    def info(self, event: str, **fields: object) -> None:
        del event, fields

    def warning(self, event: str, **fields: object) -> None:
        del event, fields

    def error(self, event: str, **fields: object) -> None:
        del event, fields


def get_logger(name: str) -> Logger:
    return StdLogger(f"hermes.{name}")


_CONFIGURED = False


def configure_logging(level: str = "INFO", *, stream: TextIO | None = None) -> None:
    """Install one stderr handler. Idempotent so the CLI can call it from tests repeatedly."""
    global _CONFIGURED
    root = logging.getLogger("hermes")
    if _CONFIGURED:
        root.setLevel(level.upper())
        return
    handler = logging.StreamHandler(stream or sys.stderr)
    handler.setFormatter(_FieldsFormatter())
    root.addHandler(handler)
    root.setLevel(level.upper())
    root.propagate = False
    _CONFIGURED = True

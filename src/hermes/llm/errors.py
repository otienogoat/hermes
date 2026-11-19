"""LLM error taxonomy.

Every error carries what a retry decision needs (`retryable`, `status`, `retry_after_s`) and what
support needs (`request_id`). No bare strings, no swallowed exceptions: `llm/retry.py` converts
these into a terminal `StreamEvent`, and the loop converts that into an `Error` event.
"""

from __future__ import annotations

from typing import ClassVar


class LLMError(Exception):
    code: ClassVar[str] = "llm_error"
    default_retryable: ClassVar[bool] = False


class TransportError(LLMError):
    code: ClassVar[str] = "transport_error"

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        retryable: bool | None = None,
        request_id: str | None = None,
        retry_after_s: float | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status = status
        self.retryable = self.default_retryable if retryable is None else retryable
        self.request_id = request_id
        self.retry_after_s = retry_after_s

    def __str__(self) -> str:
        parts = [self.message]
        if self.status is not None:
            parts.append(f"status={self.status}")
        if self.request_id:
            parts.append(f"request_id={self.request_id}")
        return " ".join(parts)


class AuthError(TransportError):
    code: ClassVar[str] = "auth_error"


class RateLimitError(TransportError):
    code: ClassVar[str] = "rate_limit"
    default_retryable: ClassVar[bool] = True


class ServerError(TransportError):
    code: ClassVar[str] = "server_error"
    default_retryable: ClassVar[bool] = True


class TimeoutError_(TransportError):
    code: ClassVar[str] = "timeout"
    default_retryable: ClassVar[bool] = True


class ConnectionError_(TransportError):
    code: ClassVar[str] = "connection"
    default_retryable: ClassVar[bool] = True


class ContextOverflowError(TransportError):
    code: ClassVar[str] = "context_overflow"


class ContentFilterError(TransportError):
    code: ClassVar[str] = "content_filter"


class ProtocolError(TransportError):
    """Malformed stream data. Retryable at most once: twice means a bug, not a blip."""

    code: ClassVar[str] = "protocol"

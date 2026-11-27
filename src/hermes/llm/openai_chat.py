"""OpenAI-compatible chat-completions transport.

This is the only module allowed to know provider types (AGENTS.md Rule 3): everything above
`llm/openai_chat.py` sees `Message`, `ToolSchema`, `ChatRequest` and `StreamEvent`. The conversion
points are deliberately small and named, so a provider quirk is fixed in one place.

Two rules from PLAN.md §4.3/§4.5 shape the code:

* **`max_retries=0` on the SDK client.** The SDK's own retry is invisible to the loop and could
  re-send a request after tokens were already emitted. Retrying belongs to `llm/retry.py`, which
  only retries before the first chunk.
* **Failures before the first chunk raise a typed `TransportError`; failures after it yield
  `StreamEvent(kind=ERROR)`.** `retry_stream` relies on exactly that distinction.

The client is built lazily on the first `stream()` call (Rule 9): construction validates nothing
and opens no socket, so `hermes doctor` can inspect capabilities without a key.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Mapping, Sequence
from types import MappingProxyType
from typing import ClassVar, cast

from openai import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    AsyncStream,
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    PermissionDeniedError,
)
from openai import (
    RateLimitError as OpenAIRateLimitError,
)
from openai.types.chat import ChatCompletionChunk

from hermes.core.events import FinishReason
from hermes.core.messages import (
    Message,
    Role,
    TextBlock,
    ToolCallBlock,
    ToolResultBlock,
    ToolSchema,
)
from hermes.llm.errors import (
    AuthError,
    ConnectionError_,
    ContextOverflowError,
    RateLimitError,
    ServerError,
    TimeoutError_,
    TransportError,
)
from hermes.llm.transport import Transport, TransportCapabilities
from hermes.llm.types import ChatRequest, StreamEvent, StreamKind, UsageStats

FINISH_REASONS: Mapping[str, FinishReason] = MappingProxyType(
    {
        "stop": FinishReason.STOP,
        "length": FinishReason.LENGTH,
        "tool_calls": FinishReason.TOOL_CALLS,
        "function_call": FinishReason.TOOL_CALLS,
        "content_filter": FinishReason.CONTENT_FILTER,
    }
)

TERMINAL_STATUS = frozenset({400, 401, 403, 404, 405, 422})


class OpenAIChatTransport(Transport):
    name: ClassVar[str] = "openai"
    capabilities: ClassVar[TransportCapabilities] = TransportCapabilities(
        native_tools=True,
        parallel_tool_calls=False,
        streaming=True,
        json_mode=True,
        reasoning=True,
        prompt_cache="prefix",
        max_context=1_000_000,
        max_output=32_000,
        tokenizer="heuristic",
    )

    DEFAULT_BASE_URL: ClassVar[str | None] = None
    DEFAULT_HEADERS: ClassVar[Mapping[str, str]] = MappingProxyType({})
    INCLUDE_USAGE: ClassVar[bool] = True

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        base_url: str | None = None,
        timeout_s: float = 120.0,
        max_retries: int = 0,
        extra_headers: Mapping[str, str] | None = None,
        client: AsyncOpenAI | None = None,
    ) -> None:
        if max_retries != 0:
            raise ValueError("max_retries must be 0; retrying belongs to llm/retry.py")
        self._api_key = api_key
        self._model = model
        self._base_url = base_url or self.DEFAULT_BASE_URL
        self._timeout_s = timeout_s
        headers = dict(self.DEFAULT_HEADERS)
        headers.update(extra_headers or {})
        self._headers = headers
        self._client = client
        self._owns_client = client is None

    # ------------------------------------------------------------------ transport contract

    async def stream(self, request: ChatRequest) -> AsyncIterator[StreamEvent]:
        params = self._request_params(request)
        yielded = False
        pending: dict[int, tuple[str, str]] = {}
        saw_finish = False
        try:
            client = self._ensure_client()
            raw = await client.chat.completions.create(**params)  # type: ignore[call-overload]
            stream = cast("AsyncStream[ChatCompletionChunk]", raw)
            async for chunk in stream:
                for event in self._from_provider_chunk(chunk):
                    if event.kind is StreamKind.TOOL_CALL_START:
                        pending[event.index] = (event.call_id or "", event.name or "")
                    if event.kind is StreamKind.FINISH:
                        saw_finish = True
                        for call_index, (call_id, name) in sorted(pending.items()):
                            yield StreamEvent(
                                kind=StreamKind.TOOL_CALL_END,
                                index=call_index,
                                call_id=call_id or None,
                                name=name or None,
                            )
                        pending.clear()
                    yielded = True
                    yield event
            if not saw_finish:
                if pending:
                    for call_index, (call_id, name) in sorted(pending.items()):
                        yield StreamEvent(
                            kind=StreamKind.TOOL_CALL_END,
                            index=call_index,
                            call_id=call_id or None,
                            name=name or None,
                        )
                    reason = FinishReason.TOOL_CALLS
                else:
                    reason = FinishReason.STOP
                yield StreamEvent(kind=StreamKind.FINISH, finish_reason=reason)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # provider exceptions are foreign; convert them here
            error = self._map_error(exc)
            if not yielded:
                raise error from exc
            yield StreamEvent(kind=StreamKind.ERROR, error=error)

    async def close(self) -> None:
        if self._client is not None and self._owns_client:
            await self._client.close()
        self._client = None

    # ------------------------------------------------------------------ provider conversion

    def _ensure_client(self) -> AsyncOpenAI:
        if self._client is None:
            self._client = AsyncOpenAI(
                api_key=self._api_key,
                base_url=self._base_url,
                timeout=self._timeout_s,
                max_retries=0,
                default_headers=self._headers or None,
            )
        return self._client

    def _request_params(self, request: ChatRequest) -> dict[str, object]:
        params: dict[str, object] = {
            "model": request.model or self._model,
            "messages": self._to_provider_messages(request.messages),
            "temperature": request.temperature,
            "max_tokens": request.max_output_tokens,
            "stream": True,
        }
        if request.top_p is not None:
            params["top_p"] = request.top_p
        if request.seed is not None:
            params["seed"] = request.seed
        if request.stop:
            params["stop"] = list(request.stop)
        if request.tools:
            params["tools"] = self._to_provider_tools(request.tools)
            params["tool_choice"] = request.tool_choice
        if request.response_format == "json_object":
            params["response_format"] = {"type": "json_object"}
        if self.INCLUDE_USAGE:
            params["stream_options"] = {"include_usage": True}
        return params

    def _to_provider_messages(
        self, messages: Sequence[Message]
    ) -> list[dict[str, object]]:
        out: list[dict[str, object]] = []
        for message in messages:
            if message.role is Role.TOOL:
                out.extend(self._tool_messages(message))
                continue
            if message.role is Role.ASSISTANT:
                out.append(self._assistant_message(message))
                continue
            out.append({"role": message.role.value, "content": message.text()})
        return out

    def _to_provider_tools(self, tools: Sequence[ToolSchema]) -> list[dict[str, object]]:
        return [schema.to_dict() for schema in tools]

    def _assistant_message(self, message: Message) -> dict[str, object]:
        text = "".join(
            block.text for block in message.blocks if isinstance(block, TextBlock)
        )
        calls: list[dict[str, object]] = []
        for block in message.blocks:
            if not isinstance(block, ToolCallBlock):
                continue
            calls.append(
                {
                    "id": block.call_id,
                    "type": "function",
                    "function": {"name": block.name, "arguments": block.raw_arguments},
                }
            )
        payload: dict[str, object] = {"role": "assistant", "content": text or None}
        if calls:
            payload["tool_calls"] = calls
        return payload

    def _tool_messages(self, message: Message) -> list[dict[str, object]]:
        out: list[dict[str, object]] = []
        for block in message.blocks:
            if not isinstance(block, ToolResultBlock):
                continue
            out.append(
                {
                    "role": "tool",
                    "tool_call_id": block.call_id,
                    "content": block.content,
                }
            )
        return out

    def _from_provider_chunk(self, chunk: object) -> list[StreamEvent]:
        events: list[StreamEvent] = []
        usage = _attr(chunk, "usage")
        if usage is not None:
            events.append(StreamEvent(kind=StreamKind.USAGE, usage=_usage_from(usage)))

        choices = _attr(chunk, "choices")
        if not isinstance(choices, list):
            return events
        for choice in choices:
            index = _as_int(_attr(choice, "index"))
            delta = _attr(choice, "delta")
            if delta is not None:
                events.extend(self._delta_events(index, delta))
            finish = _attr(choice, "finish_reason")
            if isinstance(finish, str):
                events.append(
                    StreamEvent(
                        kind=StreamKind.FINISH,
                        finish_reason=FINISH_REASONS.get(finish, FinishReason.STOP),
                    )
                )
        return events

    def _delta_events(self, index: int, delta: object) -> list[StreamEvent]:
        events: list[StreamEvent] = []
        text = _attr(delta, "content")
        if isinstance(text, str) and text:
            events.append(StreamEvent(kind=StreamKind.TEXT, index=index, text=text))
        reasoning = _attr(delta, "reasoning")
        if not isinstance(reasoning, str) or not reasoning:
            reasoning = _attr(delta, "reasoning_content")
        if isinstance(reasoning, str) and reasoning:
            events.append(StreamEvent(kind=StreamKind.REASONING, index=index, text=reasoning))
        calls = _attr(delta, "tool_calls")
        if isinstance(calls, list):
            for call in calls:
                events.extend(_tool_call_events(call))
        return events

    def _map_error(self, exc: Exception) -> TransportError:
        """Convert an SDK exception into the closed error taxonomy (PLAN.md §4.6)."""
        message = str(exc) or type(exc).__name__
        request_id = _as_str(_attr(exc, "request_id"))
        retry_after = _retry_after(exc)

        if isinstance(exc, APITimeoutError):
            return TimeoutError_(message, request_id=request_id)
        if isinstance(exc, APIConnectionError):
            return ConnectionError_(message, request_id=request_id)
        if isinstance(exc, OpenAIRateLimitError):
            return RateLimitError(
                message,
                status=429,
                request_id=request_id,
                retry_after_s=retry_after,
            )
        if isinstance(exc, AuthenticationError):
            return AuthError(message, status=401, request_id=request_id)
        if isinstance(exc, PermissionDeniedError):
            return AuthError(message, status=403, request_id=request_id)
        if isinstance(exc, InternalServerError):
            status = _as_int(_attr(exc, "status_code"))
            return ServerError(message, status=status or 500, request_id=request_id)
        if isinstance(exc, BadRequestError):
            if "context length" in message.lower() or "too long" in message.lower():
                return ContextOverflowError(message, status=400, request_id=request_id)
            return TransportError(message, status=400, retryable=False, request_id=request_id)
        if isinstance(exc, APIStatusError):
            return _status_error(
                _as_int(_attr(exc, "status_code")),
                message,
                request_id=request_id,
                retry_after=retry_after,
            )
        if isinstance(exc, APIError):
            return TransportError(message, retryable=False, request_id=request_id)
        return TransportError(f"{type(exc).__name__}: {message}", retryable=False)


def _status_error(
    status: int,
    message: str,
    *,
    request_id: str | None,
    retry_after: float | None,
) -> TransportError:
    if status == 429:
        return RateLimitError(
            message, status=status, request_id=request_id, retry_after_s=retry_after
        )
    if status >= 500:
        return ServerError(message, status=status, request_id=request_id)
    if status in TERMINAL_STATUS:
        return TransportError(message, status=status, retryable=False, request_id=request_id)
    return TransportError(message, status=status, request_id=request_id)


def _tool_call_events(call: object) -> list[StreamEvent]:
    index = _as_int(_attr(call, "index"))
    call_id = _as_str(_attr(call, "id"))
    function = _attr(call, "function")
    name = _as_str(_attr(function, "name")) if function is not None else ""
    arguments = _as_str(_attr(function, "arguments")) if function is not None else ""
    events: list[StreamEvent] = []
    if call_id or name:
        events.append(
            StreamEvent(
                kind=StreamKind.TOOL_CALL_START,
                index=index,
                call_id=call_id or None,
                name=name or None,
            )
        )
    if arguments:
        events.append(
            StreamEvent(
                kind=StreamKind.TOOL_CALL_ARGS,
                index=index,
                call_id=call_id or None,
                args_fragment=arguments,
            )
        )
    return events


def _usage_from(usage: object) -> UsageStats:
    details = _attr(usage, "prompt_tokens_details")
    cached = _as_int(_attr(details, "cached_tokens")) if details is not None else 0
    cost = _attr(usage, "cost")
    if cost is None:
        cost = _attr(usage, "total_cost")
    return UsageStats(
        prompt_tokens=_as_int(_attr(usage, "prompt_tokens")),
        completion_tokens=_as_int(_attr(usage, "completion_tokens")),
        cached_tokens=cached,
        cost_usd=float(cost) if isinstance(cost, (int, float)) else None,
    )


def _retry_after(exc: Exception) -> float | None:
    response = _attr(exc, "response")
    headers = _attr(response, "headers")
    if headers is None:
        return None
    value = None
    getter = getattr(headers, "get", None)
    if callable(getter):
        value = getter("retry-after")
    if value is None:
        return None
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return None
    return seconds if seconds >= 0 else None


def _attr(obj: object, name: str) -> object:
    return getattr(obj, name, None)


def _as_str(value: object) -> str:
    return value if isinstance(value, str) else ""


def _as_int(value: object) -> int:
    return value if isinstance(value, int) else 0

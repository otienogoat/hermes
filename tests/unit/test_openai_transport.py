"""OpenAI-compatible transport: parity with the fake transport, plus the provider quirks.

The parity tests are the important ones. `FakeTransport` is the executable specification of the
event contract (§4.2); if both transports accumulate to the same turn for the same scripted reply,
the real transport cannot drift from the loop's expectations without a test failing.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Sequence
from types import SimpleNamespace

import pytest

from hermes.core.events import FinishReason
from hermes.core.messages import Message, TextBlock, ToolCallBlock, ToolResultBlock, ToolSchema
from hermes.llm.errors import RateLimitError, ServerError, TransportError
from hermes.llm.fake import FakeTransport, ScriptedCall, TurnScript
from hermes.llm.openai_chat import OpenAIChatTransport, _status_error
from hermes.llm.openrouter import OpenRouterTransport
from hermes.llm.parse import AccumulatedTurn, StreamAccumulator
from hermes.llm.types import ChatRequest, StreamEvent, StreamKind, UsageStats


class StubCompletions:
    def __init__(
        self,
        chunks: Sequence[object],
        *,
        error: Exception | None = None,
    ) -> None:
        self._chunks = chunks
        self._error = error
        self.kwargs: dict[str, object] = {}

    async def create(self, **kwargs: object) -> AsyncIterator[object]:
        self.kwargs = dict(kwargs)
        if self._error is not None:
            raise self._error
        return _iterate(self._chunks)


async def _iterate(chunks: Sequence[object]) -> AsyncIterator[object]:
    for chunk in chunks:
        yield chunk


class StubClient:
    def __init__(self, completions: StubCompletions) -> None:
        self.chat = SimpleNamespace(completions=completions)
        self.closed = False

    async def close(self) -> None:
        self.closed = True


def transport_for(completions: StubCompletions) -> OpenAIChatTransport:
    return OpenAIChatTransport(api_key="test", model="test/model", client=StubClient(completions))  # type: ignore[arg-type]


def request(*, tools: tuple[ToolSchema, ...] = ()) -> ChatRequest:
    return ChatRequest(
        model="test/model",
        messages=(Message.system("be brief"), Message.user("hello")),
        tools=tools,
        max_output_tokens=64,
        temperature=0.0,
    )


def chunk(
    *,
    content: str | None = None,
    reasoning: str | None = None,
    tool_calls: list[object] | None = None,
    finish: str | None = None,
    usage: object | None = None,
) -> object:
    delta = SimpleNamespace(content=content, reasoning=reasoning, tool_calls=tool_calls)
    choices = [] if usage is not None and content is None and finish is None else [
        SimpleNamespace(index=0, delta=delta, finish_reason=finish)
    ]
    return SimpleNamespace(choices=choices, usage=usage)


def tool_call(
    *,
    call_id: str | None = None,
    name: str | None = None,
    arguments: str | None = None,
    index: int = 0,
) -> object:
    function = SimpleNamespace(name=name, arguments=arguments)
    return SimpleNamespace(index=index, id=call_id, function=function)


async def accumulate(events: AsyncIterator[StreamEvent]) -> AccumulatedTurn:
    accumulator = StreamAccumulator()
    async for event in events:
        accumulator.consume(event)
    return accumulator.finish()


async def collect(events: AsyncIterator[StreamEvent]) -> list[StreamEvent]:
    return [event async for event in events]


# ----------------------------------------------------------------------------------------------
# parity with the fake transport
# ----------------------------------------------------------------------------------------------

USAGE = UsageStats(prompt_tokens=11, completion_tokens=5, cached_tokens=3)


async def test_text_turn_matches_the_fake_transport() -> None:
    fake = FakeTransport(
        [TurnScript(text="hello there", usage=USAGE, chunk_size=4)]
    )
    fake_turn = await accumulate(fake.stream(request()))

    stub = StubCompletions(
        [
            chunk(content="hello "),
            chunk(content="there"),
            chunk(finish="stop"),
            chunk(usage=SimpleNamespace(prompt_tokens=11, completion_tokens=5)),
        ]
    )
    real_turn = await accumulate(transport_for(stub).stream(request()))

    assert real_turn.text == fake_turn.text == "hello there"
    assert real_turn.finish_reason is fake_turn.finish_reason is FinishReason.STOP
    assert real_turn.usage is not None and fake_turn.usage is not None
    assert real_turn.usage.prompt_tokens == fake_turn.usage.prompt_tokens == 11
    assert real_turn.usage.completion_tokens == fake_turn.usage.completion_tokens == 5


async def test_tool_call_turn_matches_the_fake_transport() -> None:
    raw = json.dumps({"path": "a.txt"})
    fake = FakeTransport(
        [
            TurnScript(
                tool_calls=(
                    ScriptedCall("read_file", {"path": "a.txt"}, call_id="cal_1"),
                ),
                usage=USAGE,
                chunk_size=3,
            )
        ]
    )
    fake_turn = await accumulate(fake.stream(request()))

    stub = StubCompletions(
        [
            chunk(
                tool_calls=[
                    tool_call(
                        call_id="cal_1",
                        name="read_file",
                        arguments=raw[:4],
                    )
                ]
            ),
            chunk(tool_calls=[tool_call(arguments=raw[4:])]),
            chunk(finish="tool_calls"),
            chunk(usage=SimpleNamespace(prompt_tokens=11, completion_tokens=5)),
        ]
    )
    real_turn = await accumulate(transport_for(stub).stream(request()))

    assert len(real_turn.calls) == len(fake_turn.calls) == 1
    assert real_turn.calls[0].call_id == fake_turn.calls[0].call_id == "cal_1"
    assert real_turn.calls[0].name == fake_turn.calls[0].name == "read_file"
    assert real_turn.calls[0].arguments == fake_turn.calls[0].arguments == {"path": "a.txt"}
    assert real_turn.calls[0].parse_error is None
    assert real_turn.finish_reason is fake_turn.finish_reason is FinishReason.TOOL_CALLS


async def test_usage_chunk_after_finish_is_still_captured() -> None:
    stub = StubCompletions(
        [
            chunk(content="ok"),
            chunk(finish="stop"),
            chunk(
                usage=SimpleNamespace(
                    prompt_tokens=20,
                    completion_tokens=2,
                    prompt_tokens_details=SimpleNamespace(cached_tokens=9),
                    cost=0.0004,
                )
            ),
        ]
    )
    turn = await accumulate(transport_for(stub).stream(request()))

    assert turn.usage is not None
    assert turn.usage.prompt_tokens == 20
    assert turn.usage.cached_tokens == 9
    assert turn.usage.cost_usd == pytest.approx(0.0004)


async def test_reasoning_delta_is_mapped() -> None:
    stub = StubCompletions([chunk(reasoning="thinking"), chunk(finish="stop")])
    events = await collect(transport_for(stub).stream(request()))

    assert [event.kind for event in events] == [StreamKind.REASONING, StreamKind.FINISH]
    assert events[0].text == "thinking"


async def test_tool_calls_are_closed_before_finish() -> None:
    stub = StubCompletions(
        [
            chunk(tool_calls=[tool_call(call_id="cal_1", name="todo_list", arguments="{}")]),
            chunk(finish="tool_calls"),
        ]
    )
    events = await collect(transport_for(stub).stream(request()))

    kinds = [event.kind for event in events]
    assert kinds == [
        StreamKind.TOOL_CALL_START,
        StreamKind.TOOL_CALL_ARGS,
        StreamKind.TOOL_CALL_END,
        StreamKind.FINISH,
    ]
    assert events[2].call_id == "cal_1"
    assert events[2].name == "todo_list"


# ----------------------------------------------------------------------------------------------
# request conversion
# ----------------------------------------------------------------------------------------------

async def test_request_shape_is_provider_correct() -> None:
    schema = ToolSchema(
        name="read_file",
        description="read a file",
        parameters={"type": "object", "properties": {}, "required": []},
    )
    stub = StubCompletions([chunk(finish="stop")])
    await collect(transport_for(stub).stream(request(tools=(schema,))))

    params = stub.kwargs
    assert params["model"] == "test/model"
    assert params["stream"] is True
    assert params["max_tokens"] == 64
    assert params["temperature"] == 0.0
    assert params["tool_choice"] == "auto"
    assert params["stream_options"] == {"include_usage": True}
    assert params["tools"] == [schema.to_dict()]
    assert "seed" not in params
    assert "top_p" not in params


async def test_messages_are_converted_per_role() -> None:
    messages = (
        Message.system("sys"),
        Message.user("hi"),
        Message.assistant(
            (
                TextBlock(text="calling"),
                ToolCallBlock(
                    call_id="cal_1",
                    name="read_file",
                    arguments={"path": "a"},
                    raw_arguments='{"path": "a"}',
                ),
            )
        ),
        Message.tool_result(
            ToolResultBlock(call_id="cal_1", name="read_file", content="data", ok=True)
        ),
    )
    stub = StubCompletions([chunk(finish="stop")])
    await collect(
        transport_for(stub).stream(
            ChatRequest(model="test/model", messages=messages, stream=True)
        )
    )

    converted = stub.kwargs["messages"]
    assert isinstance(converted, list)
    assert converted[0] == {"role": "system", "content": "sys"}
    assert converted[1] == {"role": "user", "content": "hi"}
    assert converted[2]["role"] == "assistant"
    assert converted[2]["content"] == "calling"
    assert converted[2]["tool_calls"] == [
        {
            "id": "cal_1",
            "type": "function",
            "function": {"name": "read_file", "arguments": '{"path": "a"}'},
        }
    ]
    assert converted[3] == {
        "role": "tool",
        "tool_call_id": "cal_1",
        "content": "data",
    }


# ----------------------------------------------------------------------------------------------
# failure contract
# ----------------------------------------------------------------------------------------------

async def test_error_before_first_chunk_is_raised_as_transport_error() -> None:
    stub = StubCompletions([], error=RuntimeError("connection refused"))
    with pytest.raises(TransportError):
        await collect(transport_for(stub).stream(request()))


async def test_error_after_first_chunk_is_an_event_not_an_exception() -> None:
    class BrokenAfterText(StubCompletions):
        async def create(self, **kwargs: object) -> AsyncIterator[object]:
            self.kwargs = dict(kwargs)
            return self._broken()

        async def _broken(self) -> AsyncIterator[object]:
            yield chunk(content="partial")
            raise RuntimeError("socket closed")

    stub = BrokenAfterText([])
    events = await collect(transport_for(stub).stream(request()))

    assert events[0].kind is StreamKind.TEXT
    assert events[-1].kind is StreamKind.ERROR
    assert isinstance(events[-1].error, TransportError)


def test_status_mapping_covers_the_taxonomy() -> None:
    assert isinstance(_status_error(429, "slow", request_id=None, retry_after=2.0), RateLimitError)
    assert isinstance(_status_error(503, "down", request_id=None, retry_after=None), ServerError)
    terminal = _status_error(401, "no", request_id="req_1", retry_after=None)
    assert not terminal.retryable
    assert terminal.request_id == "req_1"


def test_max_retries_must_be_zero() -> None:
    with pytest.raises(ValueError):
        OpenAIChatTransport(api_key="k", model="m", max_retries=1)


def test_openrouter_sets_base_url_and_headers() -> None:
    transport = OpenRouterTransport(api_key="k", model="m")
    assert transport.name == "openrouter"
    assert transport._base_url == OpenRouterTransport.BASE_URL
    assert dict(transport._headers)["X-Title"] == "hermes"

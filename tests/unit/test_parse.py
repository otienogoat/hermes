"""Stream accumulation and text-mode tool parsing (Mistake 6)."""

from __future__ import annotations

from hermes.core.events import FinishReason
from hermes.llm.parse import StreamAccumulator, TextToolParser
from hermes.llm.types import StreamEvent, StreamKind, UsageStats


def event(kind: StreamKind, **fields: object) -> StreamEvent:
    return StreamEvent(kind=kind, **fields)  # type: ignore[arg-type]


def test_accumulates_text_and_reasoning() -> None:
    accumulator = StreamAccumulator()
    accumulator.consume(event(StreamKind.TEXT, text="Hel"))
    accumulator.consume(event(StreamKind.TEXT, text="lo"))
    accumulator.consume(event(StreamKind.REASONING, text="think"))
    turn = accumulator.finish()
    assert turn.text == "Hello"
    assert turn.reasoning == "think"
    assert turn.finish_reason is FinishReason.STOP


def test_usage_and_finish_are_captured() -> None:
    accumulator = StreamAccumulator()
    usage = UsageStats(prompt_tokens=3, completion_tokens=2)
    accumulator.consume(event(StreamKind.USAGE, usage=usage))
    accumulator.consume(event(StreamKind.FINISH, finish_reason=FinishReason.LENGTH))
    turn = accumulator.finish()
    assert turn.usage == usage
    assert turn.finish_reason is FinishReason.LENGTH


def test_tool_arguments_are_joined_across_fragments() -> None:
    accumulator = StreamAccumulator()
    accumulator.consume(
        event(StreamKind.TOOL_CALL_START, index=0, call_id="cal_1", name="read_file")
    )
    accumulator.consume(
        event(StreamKind.TOOL_CALL_ARGS, index=0, call_id="cal_1", args_fragment='{"path"')
    )
    accumulator.consume(
        event(StreamKind.TOOL_CALL_ARGS, index=0, call_id="cal_1", args_fragment=':"a.txt"}')
    )
    accumulator.consume(event(StreamKind.TOOL_CALL_END, index=0, call_id="cal_1"))
    turn = accumulator.finish()
    assert len(turn.calls) == 1
    call = turn.calls[0]
    assert call.name == "read_file"
    assert call.arguments == {"path": "a.txt"}
    assert call.parse_error is None
    assert turn.finish_reason is FinishReason.TOOL_CALLS


def test_invalid_json_is_reported_not_repaired() -> None:
    accumulator = StreamAccumulator()
    accumulator.consume(
        event(StreamKind.TOOL_CALL_START, index=0, call_id="cal_1", name="read_file")
    )
    accumulator.consume(
        event(StreamKind.TOOL_CALL_ARGS, index=0, call_id="cal_1", args_fragment='{"path":')
    )
    accumulator.consume(event(StreamKind.TOOL_CALL_END, index=0, call_id="cal_1"))
    call = accumulator.finish().calls[0]
    assert call.parse_error is not None
    assert call.parse_error.startswith("invalid json")
    assert call.arguments == {}


def test_truncated_call_is_reported_as_truncated() -> None:
    accumulator = StreamAccumulator()
    accumulator.consume(
        event(StreamKind.TOOL_CALL_START, index=0, call_id="cal_1", name="read_file")
    )
    accumulator.consume(
        event(StreamKind.TOOL_CALL_ARGS, index=0, call_id="cal_1", args_fragment='{"path":"a"')
    )
    turn = accumulator.finish()
    assert turn.calls[0].parse_error == "truncated tool arguments"
    assert turn.finish_reason is FinishReason.TOOL_CALLS


def test_non_object_arguments_are_rejected() -> None:
    accumulator = StreamAccumulator()
    accumulator.consume(event(StreamKind.TOOL_CALL_START, index=0, call_id="cal_1", name="x"))
    accumulator.consume(
        event(StreamKind.TOOL_CALL_ARGS, index=0, call_id="cal_1", args_fragment="[1, 2]")
    )
    accumulator.consume(event(StreamKind.TOOL_CALL_END, index=0, call_id="cal_1"))
    assert accumulator.finish().calls[0].parse_error == "arguments must be a JSON object"


def test_empty_arguments_are_reported() -> None:
    accumulator = StreamAccumulator()
    accumulator.consume(event(StreamKind.TOOL_CALL_START, index=0, call_id="cal_1", name="x"))
    accumulator.consume(event(StreamKind.TOOL_CALL_END, index=0, call_id="cal_1"))
    assert accumulator.finish().calls[0].parse_error == "empty arguments"


def test_stream_error_is_carried_into_the_turn() -> None:
    from hermes.llm.errors import ServerError

    error = ServerError("boom", status=500)
    accumulator = StreamAccumulator()
    accumulator.consume(event(StreamKind.TEXT, text="partial"))
    accumulator.consume(event(StreamKind.ERROR, error=error))
    turn = accumulator.finish()
    assert turn.error is error
    assert turn.text == "partial"


def test_calls_are_ordered_by_index() -> None:
    accumulator = StreamAccumulator()
    for index, name in ((1, "second"), (0, "first")):
        accumulator.consume(
            event(StreamKind.TOOL_CALL_START, index=index, call_id=f"cal_{index}", name=name)
        )
        accumulator.consume(
            event(StreamKind.TOOL_CALL_END, index=index, call_id=f"cal_{index}", name=name)
        )
    assert [call.name for call in accumulator.finish().calls] == ["first", "second"]


def test_text_parser_extracts_one_fenced_call() -> None:
    parser = TextToolParser()
    text = (
        "I will read the file.\n"
        "```tool\n"
        '{"name": "read_file", "arguments": {"path": "a.txt"}}\n'
        "```\n"
        "Trailing prose is ignored."
    )
    call = parser.parse(text)
    assert call is not None
    assert call.name == "read_file"
    assert call.arguments == {"path": "a.txt"}
    assert call.parse_error is None


def test_text_parser_returns_none_without_a_block() -> None:
    assert TextToolParser().parse("just prose") is None


def test_text_parser_reports_missing_name() -> None:
    call = TextToolParser().parse('```tool\n{"arguments": {"path": "a"}}\n```')
    assert call is not None
    assert call.name == ""
    assert call.parse_error == "text tool block is missing a name"


def test_text_parser_only_takes_the_first_block() -> None:
    text = (
        '```tool\n{"name": "read_file", "arguments": {"path": "a"}}\n```\n'
        '```tool\n{"name": "read_file", "arguments": {"path": "b"}}\n```'
    )
    call = TextToolParser().parse(text)
    assert call is not None
    assert call.arguments == {"path": "a"}

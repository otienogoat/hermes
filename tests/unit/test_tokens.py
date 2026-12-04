"""Token counting: Mistake 7 (the cache) and the counter registry."""

from __future__ import annotations

import pytest

from hermes.core.messages import Message, TextBlock, ToolCallBlock, ToolResultBlock, ToolSchema
from hermes.llm.tokens import HeuristicCounter, TiktokenCounter, build_counter


def test_empty_text_counts_zero() -> None:
    assert HeuristicCounter().count("") == 0


def test_identical_text_hits_the_cache() -> None:
    counter = HeuristicCounter()
    first = counter.count("the same text")
    hits_before, misses_before = counter.cache_stats()
    second = counter.count("the same text")
    hits_after, misses_after = counter.cache_stats()
    assert first == second
    assert hits_after == hits_before + 1
    assert misses_after == misses_before


def test_repeated_turn_reuses_every_entry() -> None:
    counter = HeuristicCounter()
    messages = (Message.user("hello"), Message.system("rules"))
    counter.count_messages(messages)
    hits_before, _ = counter.cache_stats()
    counter.count_messages(messages)
    hits_after, _ = counter.cache_stats()
    assert hits_after - hits_before >= 2


def test_cache_evicts_beyond_capacity() -> None:
    counter = HeuristicCounter(max_entries=2)
    counter.count("one")
    counter.count("two")
    counter.count("three")
    hits_before, _ = counter.cache_stats()
    counter.count("one")
    hits_after, _ = counter.cache_stats()
    assert hits_after == hits_before


def test_message_count_includes_every_block_kind() -> None:
    counter = HeuristicCounter()
    messages = (
        Message.user("hi"),
        Message.assistant(
            (
                TextBlock(text="reading"),
                ToolCallBlock(
                    call_id="cal_1", name="read_file", arguments={"path": "a"}, raw_arguments="{}"
                ),
            )
        ),
        Message.tool_result(
            ToolResultBlock(call_id="cal_1", name="read_file", content="data", ok=True)
        ),
    )
    assert counter.count_messages(messages) > 0


def test_tool_schema_count_grows_with_schema_size() -> None:
    counter = HeuristicCounter()
    small = ToolSchema(name="a", description="d", parameters={"type": "object"})
    large = ToolSchema(
        name="b",
        description="d",
        parameters={"type": "object", "properties": {"path": {"type": "string"}}},
    )
    assert counter.count_tools((small,)) <= counter.count_tools((large,))


def test_heuristic_rejects_zero_ratio() -> None:
    with pytest.raises(ValueError):
        HeuristicCounter(chars_per_token=0)


def test_build_counter_maps_declared_tokenizers() -> None:
    assert isinstance(build_counter("heuristic"), HeuristicCounter)
    assert isinstance(build_counter("cohere"), HeuristicCounter)
    assert isinstance(build_counter("unknown-tokenizer"), HeuristicCounter)


def test_hf_requires_a_model_id() -> None:
    with pytest.raises(RuntimeError) as excinfo:
        build_counter("hf")
    assert "hf_model" in str(excinfo.value)


def test_tiktoken_counter_requires_the_optional_extra() -> None:
    pytest.importorskip("tiktoken")
    counter = TiktokenCounter()
    assert counter.count("hello world") > 0

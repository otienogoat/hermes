"""The `memory` tool: argument validation, projection side effect, and failure modes."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from hermes.core.clock import FakeClock
from hermes.memory.sqlite import SqliteMemoryStore
from hermes.memory.store import MemoryDoc
from hermes.tools.builtin.memory import Memory, MemoryArgs
from hermes.tools.spec import ApprovalKind, ToolErrorCode
from tests.helpers import tool_context


async def make_store(tmp_path: Path) -> SqliteMemoryStore:
    store = SqliteMemoryStore(tmp_path / "memory.db", clock=FakeClock())
    await store.start()
    return store


async def test_write_then_read_roundtrips_and_projects(tmp_path: Path) -> None:
    store = await make_store(tmp_path)
    try:
        ctx = tool_context(tmp_path, memory=store, memory_dir=tmp_path / "projection")
        tool = Memory()

        written = await tool.run(ctx, MemoryArgs(action="write", key="build", value="pytest -q"))
        assert written.ok
        assert "stored memory/build" in written.content
        assert (tmp_path / "projection" / "MEMORY.md").exists()

        read = await tool.run(ctx, MemoryArgs(action="read", key="build"))
        assert read.ok
        assert read.content == "pytest -q"
    finally:
        await store.close()


async def test_write_without_projection_dir_touches_no_files(tmp_path: Path) -> None:
    store = await make_store(tmp_path)
    try:
        ctx = tool_context(tmp_path, memory=store, memory_dir=None)
        result = await Memory().run(ctx, MemoryArgs(action="write", key="k", value="v"))
        assert result.ok
        assert not (tmp_path / "MEMORY.md").exists()
    finally:
        await store.close()


async def test_read_of_a_missing_key_is_not_found(tmp_path: Path) -> None:
    store = await make_store(tmp_path)
    try:
        ctx = tool_context(tmp_path, memory=store)
        result = await Memory().run(ctx, MemoryArgs(action="read", key="absent"))
        assert not result.ok
        assert result.failure is not None
        assert result.failure.code is ToolErrorCode.NOT_FOUND
    finally:
        await store.close()


async def test_list_shows_keys_and_previews(tmp_path: Path) -> None:
    store = await make_store(tmp_path)
    try:
        ctx = tool_context(tmp_path, memory=store)
        tool = Memory()
        await tool.run(ctx, MemoryArgs(action="write", key="build", value="pytest -q\nsecond line"))
        result = await tool.run(ctx, MemoryArgs(action="list"))
        assert result.ok
        assert "build: pytest -q" in result.content
        assert "second line" not in result.content
    finally:
        await store.close()


@pytest.mark.parametrize(
    "args",
    [
        MemoryArgs(action="write", key="Bad Key", value="v"),
        MemoryArgs(action="write", key="build"),
        MemoryArgs(action="read"),
    ],
)
async def test_invalid_arguments_are_reported(tmp_path: Path, args: MemoryArgs) -> None:
    store = await make_store(tmp_path)
    try:
        ctx = tool_context(tmp_path, memory=store)
        result = await Memory().run(ctx, args)
        assert not result.ok
        assert result.failure is not None
        assert result.failure.code is ToolErrorCode.INVALID_ARGUMENTS
    finally:
        await store.close()


async def test_oversized_value_is_rejected(tmp_path: Path) -> None:
    store = await make_store(tmp_path)
    try:
        ctx = tool_context(tmp_path, memory=store)
        result = await Memory().run(
            ctx, MemoryArgs(action="write", key="big", value="x" * 9000)
        )
        assert not result.ok
        assert result.failure is not None
        assert result.failure.code is ToolErrorCode.INVALID_ARGUMENTS
        assert await store.get(MemoryDoc.MEMORY, "big") is None
    finally:
        await store.close()


async def test_missing_store_is_unavailable(tmp_path: Path) -> None:
    ctx = tool_context(tmp_path, memory=None)
    result = await Memory().run(ctx, MemoryArgs(action="list"))
    assert not result.ok
    assert result.failure is not None
    assert result.failure.code is ToolErrorCode.UNAVAILABLE


def test_spec_is_destructive_and_forbids_extra_arguments() -> None:
    assert Memory.spec.approval is ApprovalKind.DESTRUCTIVE
    assert Memory.spec.tags == frozenset({"memory"})
    with pytest.raises(ValidationError):
        MemoryArgs(action="list", unexpected=True)

"""`SqliteMemoryStore` and its markdown projections.

The M3 acceptance claim is "`MEMORY.md` regenerates byte-identically from the DB", so the rendering
tests compare bytes across a close/reopen cycle, not just strings in one process.
"""

from __future__ import annotations

from pathlib import Path

from hermes.core.clock import FakeClock
from hermes.memory.render import FILENAMES, render, write_projections
from hermes.memory.sqlite import SqliteMemoryStore
from hermes.memory.store import MemoryDoc


async def open_store(path: Path, clock: FakeClock) -> SqliteMemoryStore:
    store = SqliteMemoryStore(path, clock=clock)
    await store.start()
    return store


async def test_put_then_get_roundtrips(tmp_path: Path) -> None:
    store = await open_store(tmp_path / "memory.db", FakeClock())
    try:
        entry = await store.put(MemoryDoc.MEMORY, "build-command", "pytest -q")
        assert entry.key == "build-command"
        assert entry.value == "pytest -q"

        stored = await store.get(MemoryDoc.MEMORY, "build-command")
        assert stored is not None
        assert stored.value == "pytest -q"
        assert stored.doc is MemoryDoc.MEMORY
    finally:
        await store.close()


async def test_update_preserves_created_at_and_moves_updated_at(tmp_path: Path) -> None:
    clock = FakeClock()
    store = await open_store(tmp_path / "memory.db", clock)
    try:
        created = await store.put(MemoryDoc.MEMORY, "fact", "first")
        clock.advance(60)
        updated = await store.put(MemoryDoc.MEMORY, "fact", "second")

        assert updated.value == "second"
        assert updated.created_at == created.created_at
        assert updated.updated_at > created.updated_at
    finally:
        await store.close()


async def test_documents_do_not_share_keys(tmp_path: Path) -> None:
    store = await open_store(tmp_path / "memory.db", FakeClock())
    try:
        await store.put(MemoryDoc.MEMORY, "tone", "terse")
        await store.put(MemoryDoc.SOUL, "tone", "warm")

        memory_entry = await store.get(MemoryDoc.MEMORY, "tone")
        soul_entry = await store.get(MemoryDoc.SOUL, "tone")
        assert memory_entry is not None and memory_entry.value == "terse"
        assert soul_entry is not None and soul_entry.value == "warm"
        assert await store.get(MemoryDoc.USER, "tone") is None
    finally:
        await store.close()


async def test_entries_are_sorted_by_key(tmp_path: Path) -> None:
    store = await open_store(tmp_path / "memory.db", FakeClock())
    try:
        for key in ("zebra", "alpha", "middle"):
            await store.put(MemoryDoc.MEMORY, key, key.upper())
        keys = [entry.key for entry in await store.entries(MemoryDoc.MEMORY)]
        assert keys == ["alpha", "middle", "zebra"]
    finally:
        await store.close()


async def test_delete_reports_whether_a_row_existed(tmp_path: Path) -> None:
    store = await open_store(tmp_path / "memory.db", FakeClock())
    try:
        await store.put(MemoryDoc.MEMORY, "temporary", "value")
        assert await store.delete(MemoryDoc.MEMORY, "temporary") is True
        assert await store.delete(MemoryDoc.MEMORY, "temporary") is False
        assert await store.entries(MemoryDoc.MEMORY) == ()
    finally:
        await store.close()


async def test_entries_survive_a_restart(tmp_path: Path) -> None:
    path = tmp_path / "memory.db"
    first = await open_store(path, FakeClock())
    try:
        await first.put(MemoryDoc.USER, "language", "python")
    finally:
        await first.close()

    second = await open_store(path, FakeClock())
    try:
        entry = await second.get(MemoryDoc.USER, "language")
        assert entry is not None and entry.value == "python"
    finally:
        await second.close()


async def test_projection_is_byte_identical_after_restart(tmp_path: Path) -> None:
    path = tmp_path / "memory.db"
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"

    first = await open_store(path, FakeClock())
    try:
        await first.put(MemoryDoc.MEMORY, "build", "pytest -q")
        await first.put(MemoryDoc.MEMORY, "lint", "ruff check src tests")
        await first.put(MemoryDoc.USER, "editor", "vim")
        await write_projections(first, first_dir)
    finally:
        await first.close()

    second = await open_store(path, FakeClock())
    try:
        await write_projections(second, second_dir)
    finally:
        await second.close()

    for name in FILENAMES.values():
        assert (first_dir / name).read_bytes() == (second_dir / name).read_bytes(), name


async def test_render_is_a_pure_function_of_the_rows(tmp_path: Path) -> None:
    store = await open_store(tmp_path / "memory.db", FakeClock())
    try:
        await store.put(MemoryDoc.MEMORY, "b", "second")
        await store.put(MemoryDoc.MEMORY, "a", "first\nwith two lines")
        entries = await store.entries(MemoryDoc.MEMORY)

        assert render(MemoryDoc.MEMORY, entries) == render(
            MemoryDoc.MEMORY, tuple(reversed(entries))
        )
        text = render(MemoryDoc.MEMORY, entries)
        assert text.startswith("# Memory\n")
        assert text.index("## a") < text.index("## b")
        assert text.endswith("\n") and not text.endswith("\n\n")
    finally:
        await store.close()


async def test_empty_document_still_renders(tmp_path: Path) -> None:
    store = await open_store(tmp_path / "memory.db", FakeClock())
    try:
        await write_projections(store, tmp_path / "projection")
        text = (tmp_path / "projection" / "MEMORY.md").read_text(encoding="utf-8")
        assert text.startswith("# Memory\n")
        assert "## " not in text
    finally:
        await store.close()

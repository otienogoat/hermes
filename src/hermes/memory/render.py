"""Projections: `MEMORY.md`, `USER.md`, `SOUL.md` rendered from the database.

A projection is a pure function of the rows: keys are sorted, no timestamp or count appears in the
output, and the trailing newline is fixed. That is what makes "regenerates byte-for-byte" a testable
claim instead of a hope (PLAN.md §0.5, M3 acceptance).

The header says the file is generated, because a human *will* open it and edit it. The database
wins; the next write overwrites the edit.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from pathlib import Path

from hermes.memory.store import MemoryDoc, MemoryEntry, MemoryStore

FILENAMES: dict[MemoryDoc, str] = {
    MemoryDoc.MEMORY: "MEMORY.md",
    MemoryDoc.USER: "USER.md",
    MemoryDoc.SOUL: "SOUL.md",
}

TITLES: dict[MemoryDoc, str] = {
    MemoryDoc.MEMORY: "Memory",
    MemoryDoc.USER: "User",
    MemoryDoc.SOUL: "Soul",
}

GENERATED_NOTE = "<!-- generated from the session database; edits are overwritten -->"


def render(doc: MemoryDoc, entries: Sequence[MemoryEntry]) -> str:
    """One document, deterministic: sorted keys, LF newlines, exactly one trailing newline."""
    lines = [f"# {TITLES[doc]}", "", GENERATED_NOTE]
    for entry in sorted(entries, key=lambda item: item.key):
        lines.extend(("", f"## {entry.key}", "", entry.value.rstrip("\n")))
    return "\n".join(lines) + "\n"


async def write_projections(store: MemoryStore, directory: Path) -> tuple[Path, ...]:
    """Render all three documents into `directory`; returns the paths written, in doc order."""
    await asyncio.to_thread(directory.mkdir, parents=True, exist_ok=True)
    written: list[Path] = []
    for doc in MemoryDoc:
        text = render(doc, await store.entries(doc))
        path = directory / FILENAMES[doc]
        await asyncio.to_thread(_write, path, text)
        written.append(path)
    return tuple(written)


def _write(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8", newline="\n")

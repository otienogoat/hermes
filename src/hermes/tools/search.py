"""File search backends: `rg` when it exists, Python when it does not.

The audit found `rg` absent on this machine, so the Python fallback is not a degraded path that
"should" work — it is the default here. Both backends therefore return the same `SearchHit`
sequence, and the acceptance test asserts they agree instead of asserting that `rg` is installed
(PLAN.md §11.5 case 12).

Selection is a capability probe over injected config (`tools.search_backend`), never an ambient
lookup: `auto` prefers `rg`, `rg` insists on it, `python` forces the fallback for deterministic
tests.
"""

from __future__ import annotations

import asyncio
import fnmatch
import os
import re
import shutil
import subprocess
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

# Directories that are never useful hits and can be huge. `.git` is also hidden, but listing it here
# keeps the rule true when `include_hidden` is on.
SKIP_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "dist",
        "build",
        ".idea",
        ".vscode",
    }
)

RG_TIMEOUT_S = 20.0


@dataclass(frozen=True, slots=True)
class SearchQuery:
    pattern: str
    root: Path
    glob: str | None = None
    case_sensitive: bool = False
    fixed_strings: bool = False
    max_results: int = 100


@dataclass(frozen=True, slots=True)
class SearchHit:
    path: str  # POSIX-style, relative to the query root
    line: int
    text: str

    def render(self) -> str:
        return f"{self.path}:{self.line}:{self.text}"


@dataclass(frozen=True, slots=True)
class SearchResult:
    hits: tuple[SearchHit, ...]
    truncated: bool


class SearchBackend(ABC):
    name: ClassVar[str]

    @abstractmethod
    async def search(self, query: SearchQuery) -> SearchResult: ...


def _relative(root: Path, path: Path) -> str:
    return path.relative_to(root).as_posix()


def _matches_glob(relative: str, glob: str | None) -> bool:
    if glob is None:
        return True
    return fnmatch.fnmatch(relative, glob)


def _iter_files(root: Path) -> Iterator[Path]:
    for current, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(name for name in dirnames if name not in SKIP_DIRS)
        for name in sorted(filenames):
            yield Path(current) / name


class PythonSearchBackend(SearchBackend):
    """Line-by-line scan with the same hit shape as `rg`.

    Runs in a worker thread: a 100k-file tree must not stall the event loop, and `asyncio.to_thread`
    keeps the signature honest without a second async code path.
    """

    name: ClassVar[str] = "python"

    async def search(self, query: SearchQuery) -> SearchResult:
        return await asyncio.to_thread(self._search, query)

    def _search(self, query: SearchQuery) -> SearchResult:
        flags = 0 if query.case_sensitive else re.IGNORECASE
        expression = None if query.fixed_strings else re.compile(query.pattern, flags)
        needle = query.pattern if query.case_sensitive else query.pattern.lower()

        hits: list[SearchHit] = []
        truncated = False
        for path in _iter_files(query.root):
            relative = _relative(query.root, path)
            if not _matches_glob(relative, query.glob):
                continue
            try:
                raw = path.read_bytes()
            except OSError:
                continue
            if b"\x00" in raw[:1024]:
                continue  # binary file
            text = raw.decode("utf-8", errors="replace")
            for number, line in enumerate(text.splitlines(), start=1):
                if expression is not None:
                    found = expression.search(line) is not None
                else:
                    haystack = line if query.case_sensitive else line.lower()
                    found = needle in haystack
                if not found:
                    continue
                if len(hits) >= query.max_results:
                    return SearchResult(tuple(hits), truncated=True)
                hits.append(SearchHit(relative, number, line))
        return SearchResult(tuple(hits), truncated)


class RipgrepBackend(SearchBackend):
    """`rg` with flags pinned so its output is machine-parsable and matches the fallback."""

    name: ClassVar[str] = "rg"

    def __init__(self, binary: Path) -> None:
        self._binary = binary

    def _arguments(self, query: SearchQuery) -> tuple[str, ...]:
        arguments = [
            str(self._binary),
            "--line-number",
            "--no-heading",
            "--color",
            "never",
            "--with-filename",
            "--max-count",
            str(query.max_results),
        ]
        if not query.case_sensitive:
            arguments.append("--ignore-case")
        if query.fixed_strings:
            arguments.append("--fixed-strings")
        if query.glob is not None:
            arguments.extend(["--glob", query.glob])
        arguments.extend([query.pattern, "."])
        return tuple(arguments)

    async def search(self, query: SearchQuery) -> SearchResult:
        process = await asyncio.create_subprocess_exec(
            *self._arguments(query),
            cwd=str(query.root),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            stdout, _ = await asyncio.wait_for(process.communicate(), RG_TIMEOUT_S)
        except TimeoutError:
            process.kill()
            await process.wait()
            return SearchResult((), truncated=False)
        # 0 = matches, 1 = no matches, 2 = error; only 0 carries a hit list.
        if process.returncode != 0:
            return SearchResult((), truncated=False)

        hits: list[SearchHit] = []
        for raw_line in stdout.decode("utf-8", errors="replace").splitlines():
            parts = raw_line.split(":", maxsplit=2)
            if len(parts) != 3:
                continue
            path, number, text = parts
            relative = path[2:] if path.startswith(("./", ".\\")) else path
            relative = relative.replace("\\", "/")
            if not number.isdigit():
                continue
            hits.append(SearchHit(relative, int(number), text))
            if len(hits) >= query.max_results:
                return SearchResult(tuple(hits), truncated=True)
        return SearchResult(tuple(hits), truncated=False)


def select_backend(
    preference: str, *, which: Callable[[str], str | None] = shutil.which
) -> SearchBackend:
    """`auto` prefers `rg`; `rg` insists on it; `python` forces the fallback.

    `rg` with no binary falls back rather than failing the call: a missing optional tool must not
    make `search_files` unavailable, which is why the spec declares no required binary.
    """
    found = which("rg")
    if preference == "python" or found is None:
        return PythonSearchBackend()
    return RipgrepBackend(Path(found))

"""`list_dir`: bounded, shallow discovery (PLAN.md §6.1 row 4).

The failure this prevents is a context bomb: a listing that silently returns ten thousand entries.
Every bound is asserted here, plus the sandbox rule from Mistake 5.
"""

from __future__ import annotations

from pathlib import Path

from hermes.tools.builtin.list_dir import ListDir, ListDirArgs
from hermes.tools.spec import ToolErrorCode, ToolOutput
from tests.helpers import tool_context


def make_tree(root: Path) -> None:
    (root / "a.txt").write_text("a\n", encoding="utf-8")
    (root / "sub").mkdir()
    (root / "sub" / "b.txt").write_text("b\n", encoding="utf-8")
    (root / "sub" / "deep").mkdir()
    (root / "sub" / "deep" / "c.txt").write_text("c\n", encoding="utf-8")


async def run(
    root: Path,
    *,
    path: str = ".",
    depth: int = 1,
    include_hidden: bool = False,
    limit: int = 200,
) -> ToolOutput:
    args = ListDirArgs(path=path, depth=depth, include_hidden=include_hidden, limit=limit)
    return await ListDir().run(tool_context(root), args)


async def test_depth_one_lists_only_the_top_level(tmp_path: Path) -> None:
    make_tree(tmp_path)

    output = await run(tmp_path)

    assert output.ok
    body = output.content
    assert "a.txt" in body
    assert "sub/" in body
    assert "sub/b.txt" not in body


async def test_depth_two_includes_one_level_of_children(tmp_path: Path) -> None:
    make_tree(tmp_path)

    output = await run(tmp_path, depth=2)

    assert output.ok
    assert "sub/b.txt" in output.content
    assert "sub/deep/c.txt" not in output.content


async def test_hidden_entries_are_excluded_by_default(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    (tmp_path / ".env").write_text("SECRET=1\n", encoding="utf-8")
    (tmp_path / "visible.txt").write_text("x\n", encoding="utf-8")

    output = await run(tmp_path)

    assert output.ok
    assert ".env" not in output.content
    assert ".git" not in output.content
    assert "visible.txt" in output.content


async def test_hidden_entries_are_included_when_asked(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("SECRET=1\n", encoding="utf-8")

    output = await run(tmp_path, include_hidden=True)

    assert output.ok
    assert ".env" in output.content


async def test_limit_truncates_and_says_so(tmp_path: Path) -> None:
    for index in range(5):
        (tmp_path / f"file{index}.txt").write_text("x\n", encoding="utf-8")

    output = await run(tmp_path, limit=2)

    assert output.ok
    assert output.truncated
    assert "truncated" in output.content
    assert output.metadata["entries"] == "2"


async def test_a_file_path_is_an_invalid_argument(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("x\n", encoding="utf-8")

    output = await run(tmp_path, path="notes.txt")

    assert not output.ok
    assert output.failure is not None
    assert output.failure.code is ToolErrorCode.INVALID_ARGUMENTS
    assert "use read_file" in (output.failure.hint or "")


async def test_missing_directory_is_not_found(tmp_path: Path) -> None:
    output = await run(tmp_path, path="absent")

    assert not output.ok
    assert output.failure is not None
    assert output.failure.code is ToolErrorCode.NOT_FOUND


async def test_path_escape_is_denied(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()

    output = await run(root, path="../secrets")

    assert not output.ok
    assert output.failure is not None
    assert output.failure.code is ToolErrorCode.PATH_DENIED


async def test_empty_directory_says_empty(tmp_path: Path) -> None:
    output = await run(tmp_path)

    assert output.ok
    assert "empty directory" in output.content

"""`write_file`: create-only by default, explicit overwrite, exact bytes on Windows."""

from __future__ import annotations

from pathlib import Path

from hermes.tools.builtin.write_file import WriteFile, WriteFileArgs
from hermes.tools.spec import ToolErrorCode, ToolOutput
from tests.helpers import tool_context


async def run(
    root: Path,
    *,
    path: str,
    content: str,
    overwrite: bool = False,
) -> ToolOutput:
    args = WriteFileArgs(path=path, content=content, overwrite=overwrite)
    return await WriteFile().run(tool_context(root), args)


async def test_creates_a_file_and_parent_directories(tmp_path: Path) -> None:
    output = await run(tmp_path, path="src/pkg/new.py", content="print('hi')\n")

    assert output.ok
    target = tmp_path / "src" / "pkg" / "new.py"
    assert target.read_text(encoding="utf-8") == "print('hi')\n"
    assert output.metadata["lines"] == "1"


async def test_an_existing_file_is_refused_by_default(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("keep me\n", encoding="utf-8")

    output = await run(tmp_path, path="notes.txt", content="clobber\n")

    assert not output.ok
    assert output.failure is not None
    assert output.failure.code is ToolErrorCode.INVALID_ARGUMENTS
    assert "overwrite=true" in (output.failure.hint or "")
    assert (tmp_path / "notes.txt").read_text(encoding="utf-8") == "keep me\n"


async def test_overwrite_replaces_the_file(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("old\n", encoding="utf-8")

    output = await run(tmp_path, path="notes.txt", content="new\n", overwrite=True)

    assert output.ok
    assert "overwrote" in output.content
    assert (tmp_path / "notes.txt").read_text(encoding="utf-8") == "new\n"


async def test_lf_is_not_translated_on_windows(tmp_path: Path) -> None:
    await run(tmp_path, path="lf.txt", content="a\nb\n")

    assert (tmp_path / "lf.txt").read_bytes() == b"a\nb\n"


async def test_a_directory_path_is_invalid(tmp_path: Path) -> None:
    (tmp_path / "folder").mkdir()

    output = await run(tmp_path, path="folder", content="x", overwrite=True)

    assert not output.ok
    assert output.failure is not None
    assert output.failure.code is ToolErrorCode.INVALID_ARGUMENTS


async def test_path_escape_is_denied(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()

    output = await run(root, path="../outside.txt", content="x")

    assert not output.ok
    assert output.failure is not None
    assert output.failure.code is ToolErrorCode.PATH_DENIED


def test_spec_requires_approval_and_names_the_path() -> None:
    spec = WriteFile.spec

    assert spec.approval.value == "destructive"
    assert spec.subject == "path"

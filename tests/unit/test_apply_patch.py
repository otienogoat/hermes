"""`apply_patch`: exact-text replacement, all-or-nothing, CRLF-preserving.

PLAN.md §11.5 case 14 is the Windows contract this file exists to hold.
"""

from __future__ import annotations

import codecs
from pathlib import Path

from hermes.tools.builtin.apply_patch import ApplyPatch, ApplyPatchArgs, PatchEdit
from hermes.tools.spec import ToolErrorCode, ToolOutput
from tests.helpers import tool_context


async def run(root: Path, edits: list[PatchEdit]) -> ToolOutput:
    return await ApplyPatch().run(tool_context(root), ApplyPatchArgs(edits=edits))


def edit(
    path: str,
    old: str,
    new: str,
    *,
    replace_all: bool = False,
) -> PatchEdit:
    return PatchEdit(path=path, old_text=old, new_text=new, replace_all=replace_all)


async def test_replaces_a_unique_block_and_leaves_the_rest_alone(tmp_path: Path) -> None:
    original = "alpha\nbeta\ngamma\n"
    target = tmp_path / "notes.txt"
    target.write_text(original, encoding="utf-8")

    output = await run(tmp_path, [edit("notes.txt", "beta\n", "BETA\n")])

    assert output.ok
    assert target.read_text(encoding="utf-8") == "alpha\nBETA\ngamma\n"
    assert output.metadata["replacements"] == "1"


async def test_ambiguous_text_is_refused_without_writing(tmp_path: Path) -> None:
    target = tmp_path / "notes.txt"
    target.write_text("same\nsame\n", encoding="utf-8")

    output = await run(tmp_path, [edit("notes.txt", "same\n", "other\n")])

    assert not output.ok
    assert output.failure is not None
    assert output.failure.code is ToolErrorCode.INVALID_ARGUMENTS
    assert "2 places" in output.failure.message
    assert target.read_text(encoding="utf-8") == "same\nsame\n"


async def test_replace_all_replaces_every_occurrence(tmp_path: Path) -> None:
    target = tmp_path / "notes.txt"
    target.write_text("same\nsame\n", encoding="utf-8")

    output = await run(
        tmp_path, [edit("notes.txt", "same\n", "other\n", replace_all=True)]
    )

    assert output.ok
    assert target.read_text(encoding="utf-8") == "other\nother\n"
    assert output.metadata["replacements"] == "2"


async def test_missing_text_is_an_invalid_argument(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("alpha\n", encoding="utf-8")

    output = await run(tmp_path, [edit("notes.txt", "absent\n", "x\n")])

    assert not output.ok
    assert output.failure is not None
    assert output.failure.code is ToolErrorCode.INVALID_ARGUMENTS
    assert "not found" in output.failure.message


async def test_one_bad_edit_leaves_every_file_unchanged(tmp_path: Path) -> None:
    first = tmp_path / "first.txt"
    second = tmp_path / "second.txt"
    first.write_text("one\n", encoding="utf-8")
    second.write_text("two\n", encoding="utf-8")

    output = await run(
        tmp_path,
        [
            edit("first.txt", "one\n", "ONE\n"),
            edit("second.txt", "absent\n", "x\n"),
        ],
    )

    assert not output.ok
    assert first.read_text(encoding="utf-8") == "one\n"
    assert second.read_text(encoding="utf-8") == "two\n"


async def test_multiple_files_are_patched_together(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("a\n", encoding="utf-8")
    (tmp_path / "b.txt").write_text("b\n", encoding="utf-8")

    output = await run(
        tmp_path,
        [edit("a.txt", "a\n", "A\n"), edit("b.txt", "b\n", "B\n")],
    )

    assert output.ok
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "A\n"
    assert (tmp_path / "b.txt").read_text(encoding="utf-8") == "B\n"
    assert output.metadata["files"] == "2"


async def test_crlf_is_preserved_when_the_patch_uses_lf(tmp_path: Path) -> None:
    """PLAN.md §11.5 case 14: read a CRLF file, patch with LF, keep every EOL."""
    target = tmp_path / "crlf.txt"
    target.write_bytes(b"line one\r\nline two\r\nline three\r\n")

    output = await run(tmp_path, [edit("crlf.txt", "line two\n", "line TWO\n")])

    assert output.ok
    assert target.read_bytes() == b"line one\r\nline TWO\r\nline three\r\n"


async def test_a_utf8_bom_is_preserved(tmp_path: Path) -> None:
    target = tmp_path / "bom.txt"
    target.write_bytes(codecs.BOM_UTF8 + b"alpha\nbeta\n")

    output = await run(tmp_path, [edit("bom.txt", "alpha\n", "ALPHA\n")])

    assert output.ok
    assert target.read_bytes() == codecs.BOM_UTF8 + b"ALPHA\nbeta\n"


async def test_a_missing_file_is_not_found(tmp_path: Path) -> None:
    output = await run(tmp_path, [edit("absent.txt", "a\n", "b\n")])

    assert not output.ok
    assert output.failure is not None
    assert output.failure.code is ToolErrorCode.NOT_FOUND


async def test_non_utf8_content_is_refused(tmp_path: Path) -> None:
    (tmp_path / "latin.txt").write_bytes(b"caf\xe9\n")

    output = await run(tmp_path, [edit("latin.txt", "caf", "CAF")])

    assert not output.ok
    assert output.failure is not None
    assert output.failure.code is ToolErrorCode.INVALID_ARGUMENTS


async def test_path_escape_is_denied(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()

    output = await run(root, [edit("../outside.txt", "a\n", "b\n")])

    assert not output.ok
    assert output.failure is not None
    assert output.failure.code is ToolErrorCode.PATH_DENIED


def test_spec_is_destructive_and_not_concurrency_safe() -> None:
    spec = ApplyPatch.spec

    assert spec.approval.value == "destructive"
    assert spec.concurrency_safe is False
    assert spec.idempotent is False

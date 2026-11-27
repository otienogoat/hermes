"""`search_files`: content search with a stable hit shape and two interchangeable backends.

The audit found `rg` missing on this machine, so the Python backend is the real path here, not a
degraded one. The parity test asserts both produce the same hits when `rg` exists, and skips
otherwise (PLAN.md §11.5 case 12).
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from hermes.config.models import ToolConfig
from hermes.tools.builtin.search_files import SearchFiles, SearchFilesArgs
from hermes.tools.search import (
    PythonSearchBackend,
    RipgrepBackend,
    SearchQuery,
    select_backend,
)
from hermes.tools.spec import ToolErrorCode, ToolOutput
from tests.helpers import tool_context


async def run(
    root: Path,
    *,
    pattern: str,
    path: str = ".",
    glob: str | None = None,
    case_sensitive: bool = False,
    fixed_strings: bool = False,
    max_results: int = 100,
) -> ToolOutput:
    args = SearchFilesArgs(
        pattern=pattern,
        path=path,
        glob=glob,
        case_sensitive=case_sensitive,
        fixed_strings=fixed_strings,
        max_results=max_results,
    )
    ctx = tool_context(root, config=ToolConfig(search_backend="python"))
    return await SearchFiles().run(ctx, args)


async def test_hits_render_as_path_line_text(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("first\nneedle here\nthird\n", encoding="utf-8")

    output = await run(tmp_path, pattern="needle")

    assert output.ok
    assert "notes.txt:2:needle here" in output.content
    assert output.metadata["backend"] == "python"


async def test_search_is_case_insensitive_by_default(tmp_path: Path) -> None:
    (tmp_path / "mixed.txt").write_text("Hello\nhello\n", encoding="utf-8")

    insensitive = await run(tmp_path, pattern="hello")
    sensitive = await run(tmp_path, pattern="hello", case_sensitive=True)

    assert insensitive.ok and sensitive.ok
    assert "mixed.txt:1:Hello" in insensitive.content
    assert "mixed.txt:2:hello" in insensitive.content
    assert "mixed.txt:1:Hello" not in sensitive.content
    assert "mixed.txt:2:hello" in sensitive.content


async def test_glob_limits_the_files_searched(tmp_path: Path) -> None:
    (tmp_path / "code.py").write_text("needle\n", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("needle\n", encoding="utf-8")

    output = await run(tmp_path, pattern="needle", glob="*.py")

    assert output.ok
    assert "code.py" in output.content
    assert "notes.txt" not in output.content


async def test_fixed_strings_does_not_interpret_regex(tmp_path: Path) -> None:
    (tmp_path / "data.txt").write_text("axb\n", encoding="utf-8")

    regex = await run(tmp_path, pattern="a.b")
    literal = await run(tmp_path, pattern="a.b", fixed_strings=True)

    assert regex.ok and literal.ok
    assert "data.txt:1:axb" in regex.content
    assert "no matches" in literal.content


async def test_invalid_regex_is_an_invalid_argument(tmp_path: Path) -> None:
    output = await run(tmp_path, pattern="[")

    assert not output.ok
    assert output.failure is not None
    assert output.failure.code is ToolErrorCode.INVALID_ARGUMENTS
    assert "fixed_strings=true" in (output.failure.hint or "")


async def test_max_results_truncates_and_says_so(tmp_path: Path) -> None:
    (tmp_path / "many.txt").write_text("needle\n" * 5, encoding="utf-8")

    output = await run(tmp_path, pattern="needle", max_results=2)

    assert output.ok
    assert output.truncated
    assert output.metadata["hits"] == "2"


async def test_binary_files_are_skipped(tmp_path: Path) -> None:
    (tmp_path / "blob.bin").write_bytes(b"needle\x00\x01\x02")
    (tmp_path / "text.txt").write_text("needle\n", encoding="utf-8")

    output = await run(tmp_path, pattern="needle")

    assert output.ok
    assert "text.txt" in output.content
    assert "blob.bin" not in output.content


async def test_no_matches_is_a_successful_empty_result(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("nothing to see\n", encoding="utf-8")

    output = await run(tmp_path, pattern="absent")

    assert output.ok
    assert "no matches" in output.content


async def test_a_file_path_is_not_found(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("needle\n", encoding="utf-8")

    output = await run(tmp_path, pattern="needle", path="notes.txt")

    assert not output.ok
    assert output.failure is not None
    assert output.failure.code is ToolErrorCode.NOT_FOUND


async def test_path_escape_is_denied(tmp_path: Path) -> None:
    root = tmp_path / "project"
    root.mkdir()

    output = await run(root, pattern="needle", path="../secrets")

    assert not output.ok
    assert output.failure is not None
    assert output.failure.code is ToolErrorCode.PATH_DENIED


def test_select_backend_honours_the_preference() -> None:
    def present(_: str) -> str | None:
        return "C:/tools/rg.exe"

    def absent(_: str) -> str | None:
        return None

    assert isinstance(select_backend("python", which=present), PythonSearchBackend)
    assert isinstance(select_backend("auto", which=present), RipgrepBackend)
    assert isinstance(select_backend("auto", which=absent), PythonSearchBackend)
    assert isinstance(select_backend("rg", which=absent), PythonSearchBackend)


async def test_backends_agree_when_ripgrep_is_available(tmp_path: Path) -> None:
    binary = shutil.which("rg")
    if binary is None:
        pytest.skip("ripgrep is absent on this machine; the Python backend is the default")

    (tmp_path / "a.txt").write_text("needle one\nother\n", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.txt").write_text("two needle\n", encoding="utf-8")
    query = SearchQuery(pattern="needle", root=tmp_path, max_results=100)

    python_result = await PythonSearchBackend().search(query)
    rg_result = await RipgrepBackend(Path(binary)).search(query)

    python_hits = sorted(hit.render() for hit in python_result.hits)
    rg_hits = sorted(hit.render() for hit in rg_result.hits)
    assert rg_hits == python_hits

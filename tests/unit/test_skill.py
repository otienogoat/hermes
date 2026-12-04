"""`skill`: discovery, frontmatter, and the two actions (PLAN.md §6.1 row 15).

The tool is a reader, so these tests are about *what text the model sees*: a clean body on load, a
name/description line on list, and a failure that names the file when the repository is malformed.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from hermes.tools.builtin.skill import SkillArgs, SkillTool
from hermes.tools.skills import (
    SKILL_FILE,
    Skill,
    SkillProblem,
    parse_skill,
    read_skill,
)
from tests.helpers import tool_context

BODY = "# Review checklist\n\n- read the diff\n- run the tests\n"


def make_skill(root: Path, name: str, text: str) -> Path:
    directory = root / "skills" / name
    directory.mkdir(parents=True)
    path = directory / SKILL_FILE
    path.write_text(text, encoding="utf-8")
    return path


def test_parse_strips_frontmatter_and_keeps_body() -> None:
    parsed = parse_skill(
        "pdf",
        Path("skills/pdf/SKILL.md"),
        "---\ndescription: Fill PDF forms\nname: pdf\n---\n# Steps\n\nUse the tool.\n",
    )

    assert isinstance(parsed, Skill)
    assert parsed.description == "Fill PDF forms"
    assert parsed.body == "# Steps\n\nUse the tool."


def test_description_falls_back_to_first_heading() -> None:
    parsed = parse_skill("review", Path("x"), BODY)

    assert isinstance(parsed, Skill)
    assert parsed.description == "Review checklist"
    assert parsed.body == BODY.strip("\n")


def test_unterminated_frontmatter_is_a_problem_not_an_exception() -> None:
    parsed = parse_skill("broken", Path("x"), "---\ndescription: x\n# body\n")

    assert isinstance(parsed, SkillProblem)
    assert "unterminated" in parsed.reason


def test_frontmatter_name_must_match_directory() -> None:
    parsed = parse_skill("pdf", Path("x"), "---\nname: other\n---\nbody\n")

    assert isinstance(parsed, SkillProblem)
    assert "does not match" in parsed.reason


def test_invalid_yaml_is_reported_with_the_name() -> None:
    parsed = parse_skill("broken", Path("x"), "---\ndescription: [unclosed\n---\nbody\n")

    assert isinstance(parsed, SkillProblem)
    assert parsed.name == "broken"
    assert "invalid frontmatter" in parsed.reason


def test_empty_body_is_rejected() -> None:
    parsed = parse_skill("empty", Path("x"), "---\ndescription: x\n---\n\n")

    assert isinstance(parsed, SkillProblem)
    assert "empty body" in parsed.reason


def test_read_skill_refuses_oversized_file(tmp_path: Path) -> None:
    path = make_skill(tmp_path, "big", BODY)

    parsed = read_skill(path, name="big", max_bytes=8)

    assert isinstance(parsed, SkillProblem)
    assert "larger than 8 bytes" in parsed.reason


async def test_list_reports_names_and_descriptions(tmp_path: Path) -> None:
    make_skill(tmp_path, "pdf", "---\ndescription: Fill PDF forms\n---\nbody\n")
    make_skill(tmp_path, "review", BODY)

    output = await SkillTool().run(tool_context(tmp_path), SkillArgs(action="list"))

    assert output.ok
    assert "pdf: Fill PDF forms" in output.content
    assert "review: Review checklist" in output.content
    assert output.metadata["skills"] == "2"


async def test_list_reports_a_malformed_skill_without_failing(tmp_path: Path) -> None:
    make_skill(tmp_path, "good", BODY)
    make_skill(tmp_path, "bad", "---\nname: other\n---\nbody\n")

    output = await SkillTool().run(tool_context(tmp_path), SkillArgs(action="list"))

    assert output.ok
    assert "- good: Review checklist" in output.content
    assert "bad: frontmatter name 'other' does not match the directory" in output.content


async def test_load_returns_the_body_only(tmp_path: Path) -> None:
    make_skill(tmp_path, "pdf", "---\ndescription: Fill PDF forms\n---\n# Steps\n\nUse it.\n")

    output = await SkillTool().run(tool_context(tmp_path), SkillArgs(action="load", name="pdf"))

    assert output.ok
    assert output.content == "# Steps\n\nUse it."
    assert "description" not in output.content
    assert output.metadata["skill"] == "pdf"


async def test_unknown_skill_fails_with_the_available_names(tmp_path: Path) -> None:
    make_skill(tmp_path, "pdf", BODY)

    output = await SkillTool().run(tool_context(tmp_path), SkillArgs(action="load", name="nope"))

    assert not output.ok
    assert output.failure is not None
    assert output.failure.code == "not_found"
    assert output.failure.hint == "available: pdf"


async def test_missing_skills_directory_is_an_explicit_failure(tmp_path: Path) -> None:
    output = await SkillTool().run(tool_context(tmp_path), SkillArgs(action="list"))

    assert not output.ok
    assert output.failure is not None
    assert "skills directory not found" in output.failure.message


def test_name_is_required_to_load() -> None:
    with pytest.raises(ValueError, match="name is required when action=load"):
        SkillArgs(action="load")


def test_traversal_name_is_rejected_by_the_schema() -> None:
    with pytest.raises(ValueError, match="name must match"):
        SkillArgs(action="load", name="../../etc/passwd")

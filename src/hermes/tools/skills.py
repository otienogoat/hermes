"""Markdown skills: discovery and frontmatter, with no I/O at import time.

A skill is project content, not an install (PLAN.md §6.1 row 15): one directory per skill, one
`SKILL.md` inside it, optional YAML frontmatter with a `description`. Keeping the parser here rather
than in the tool means `hermes tools` and a unit test can use it without a `ToolContext`.

Every failure is a value (`SkillProblem`), never an exception: a malformed file in a repository must
produce a line the model can read, not a crashed tool call.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import yaml

SKILL_FILE = "SKILL.md"
SKILL_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_DELIMITER = "---"
_MAX_DESCRIPTION = 200


@dataclass(frozen=True, slots=True)
class Skill:
    name: str
    description: str
    path: Path
    body: str


@dataclass(frozen=True, slots=True)
class SkillProblem:
    name: str
    reason: str

    def render(self) -> str:
        return f"{self.name}: {self.reason}"


def read_skill(path: Path, *, name: str, max_bytes: int) -> Skill | SkillProblem:
    """Parse one `SKILL.md`. The caller has already resolved `path` through the sandbox."""
    if not SKILL_NAME_RE.match(name):
        return SkillProblem(name, "directory name must match ^[a-z0-9][a-z0-9_-]{0,63}$")
    try:
        size = path.stat().st_size
    except OSError as exc:
        return SkillProblem(name, f"cannot read: {exc.strerror or exc}")
    if size > max_bytes:
        return SkillProblem(name, f"larger than {max_bytes} bytes")
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return SkillProblem(name, f"cannot read: {exc.strerror or exc}")
    return parse_skill(name, path, text)


def parse_skill(name: str, path: Path, text: str) -> Skill | SkillProblem:
    """Split optional frontmatter from the body and normalise the description."""
    stripped = text.lstrip("\ufeff")
    lines = stripped.splitlines()
    meta: Mapping[str, object] = {}
    body = stripped.strip("\n")
    if lines and lines[0].strip() == _DELIMITER:
        closing = next(
            (index for index in range(1, len(lines)) if lines[index].strip() == _DELIMITER),
            None,
        )
        if closing is None:
            return SkillProblem(name, "unterminated frontmatter (no closing ---)")
        parsed = _frontmatter(name, "\n".join(lines[1:closing]))
        if isinstance(parsed, SkillProblem):
            return parsed
        meta = parsed
        body = "\n".join(lines[closing + 1 :]).strip("\n")

    declared = meta.get("name")
    if isinstance(declared, str) and declared != name:
        return SkillProblem(name, f"frontmatter name {declared!r} does not match the directory")

    description = meta.get("description")
    if not isinstance(description, str):
        description = _first_heading(body)
    description = " ".join(description.split())[:_MAX_DESCRIPTION]
    if not body.strip():
        return SkillProblem(name, "empty body")
    return Skill(name=name, description=description, path=path, body=body)


def _frontmatter(name: str, block: str) -> Mapping[str, object] | SkillProblem:
    try:
        loaded = yaml.safe_load(block)
    except yaml.YAMLError as exc:
        first = str(exc).splitlines()[0]
        return SkillProblem(name, f"invalid frontmatter: {first}")
    if loaded is None:
        return {}
    if not isinstance(loaded, Mapping):
        return SkillProblem(name, "frontmatter must be a mapping")
    return {str(key): value for key, value in loaded.items()}


def _first_heading(body: str) -> str:
    for line in body.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return ""


def skill_directories(root: Path) -> tuple[Path, ...]:
    """Direct children of `root` that look like skills, sorted by name. Missing root is empty."""
    try:
        children = sorted(root.iterdir(), key=lambda path: path.name)
    except OSError:
        return ()
    return tuple(child for child in children if child.is_dir())


def describe(skill: Skill) -> str:
    suffix = f": {skill.description}" if skill.description else ""
    return f"{skill.name}{suffix}"

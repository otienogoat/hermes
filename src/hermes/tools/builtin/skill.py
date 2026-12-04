"""`skill`: list or load a markdown skill from the project (PLAN.md §6.1 row 15).

A skill is how a project extends the prompt without a plugin: `skills/<name>/SKILL.md`, optionally
prefixed by YAML frontmatter with a `description`. Loading returns the body, which becomes part of
the transcript and therefore part of the next request.

Read-only by construction: `approval=never`, and every path goes through `ToolContext.resolve_path`
so `skills.dir` cannot become a way to read outside the project.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from hermes.core.result import Err, Result
from hermes.tools.base import Tool, ToolContext
from hermes.tools.registry import register
from hermes.tools.skills import (
    SKILL_FILE,
    SKILL_NAME_RE,
    Skill,
    SkillProblem,
    describe,
    read_skill,
    skill_directories,
)
from hermes.tools.spec import (
    ApprovalKind,
    ToolErrorCode,
    ToolFailure,
    ToolOutput,
    ToolSpec,
)


class SkillArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["list", "load"] = Field(
        default="list",
        description="list the skills in this project, or load one by name.",
    )
    name: str | None = Field(
        default=None,
        min_length=1,
        max_length=64,
        description="Skill directory name. Required when action=load.",
    )

    @model_validator(mode="after")
    def _name_shape(self) -> SkillArgs:
        if self.action == "load" and self.name is None:
            raise ValueError("name is required when action=load")
        if self.name is not None and not SKILL_NAME_RE.match(self.name):
            raise ValueError("name must match ^[a-z0-9][a-z0-9_-]{0,63}$")
        return self


@register
class SkillTool(Tool):
    spec = ToolSpec(
        name="skill",
        summary="List or load a markdown skill that extends how you work in this project.",
        description=(
            "Skills are project-authored instructions stored at "
            "`<skills.dir>/<name>/SKILL.md`. Call with action=list to discover them, then "
            "action=load and a name to read one. The body becomes part of your context; nothing "
            "is executed and nothing outside the project can be read."
        ),
        parameters=SkillArgs,
        approval=ApprovalKind.NEVER,
        timeout_s=10.0,
        max_output_bytes=64 * 1024,
        concurrency_safe=True,
        idempotent=True,
        tags=frozenset({"prompt", "filesystem"}),
    )

    async def run(self, ctx: ToolContext, args: BaseModel) -> ToolOutput:
        if not isinstance(args, SkillArgs):
            return ToolOutput.failed(
                ToolFailure(ToolErrorCode.INVALID_ARGUMENTS, "expected SkillArgs")
            )
        if args.action == "load":
            return self._load(ctx, args.name or "")
        return self._list(ctx)

    # ------------------------------------------------------------------ actions

    def _list(self, ctx: ToolContext) -> ToolOutput:
        root = self._root(ctx)
        if isinstance(root, Err):
            return ToolOutput.failed(root.error)
        directories = skill_directories(root.value)
        if not directories:
            return ToolOutput.success(
                f"no skills found in {self._display_root(ctx)}\n"
                "hint: create skills/<name>/SKILL.md to add one"
            )

        found: list[str] = []
        problems: list[str] = []
        for directory in directories:
            parsed = self._read(ctx, directory.name)
            if isinstance(parsed, Skill):
                found.append(f"- {describe(parsed)}")
            elif isinstance(parsed, SkillProblem):
                problems.append(f"- {parsed.render()}")
        lines = [f"skills in {self._display_root(ctx)} ({len(directories)}):", *found]
        if problems:
            lines.append("invalid:")
            lines.extend(problems)
        return ToolOutput.success("\n".join(lines), metadata={"skills": str(len(found))})

    def _load(self, ctx: ToolContext, name: str) -> ToolOutput:
        root = self._root(ctx)
        if isinstance(root, Err):
            return ToolOutput.failed(root.error)
        parsed = self._read(ctx, name)
        if isinstance(parsed, Skill):
            return ToolOutput.success(parsed.body, metadata={"skill": parsed.name})
        if isinstance(parsed, SkillProblem):
            return ToolOutput.failed(
                ToolFailure(
                    ToolErrorCode.NOT_FOUND,
                    f"skill {name!r} cannot be loaded: {parsed.reason}",
                    hint=self._available_hint(ctx),
                )
            )
        return ToolOutput.failed(
            ToolFailure(
                ToolErrorCode.NOT_FOUND,
                f"skill {name!r} not found",
                hint=self._available_hint(ctx),
            )
        )

    # ------------------------------------------------------------------ helpers

    def _root(self, ctx: ToolContext) -> Result[Path, ToolFailure]:
        resolved = ctx.resolve_path(str(ctx.config.skills.dir), mode="read")
        if isinstance(resolved, Err):
            return resolved
        root = resolved.value
        if not root.exists():
            return Err(
                ToolFailure(
                    ToolErrorCode.NOT_FOUND,
                    f"skills directory not found: {self._display_root(ctx)}",
                    hint="create skills/<name>/SKILL.md, or set tools.skills.dir",
                )
            )
        return resolved

    def _read(self, ctx: ToolContext, name: str) -> Skill | SkillProblem | None:
        raw = f"{ctx.config.skills.dir}/{name}/{SKILL_FILE}"
        resolved = ctx.resolve_path(raw, mode="read")
        if isinstance(resolved, Err):
            return SkillProblem(name, resolved.error.message)
        if not resolved.value.is_file():
            return None
        return read_skill(
            resolved.value, name=name, max_bytes=ctx.config.skills.max_skill_bytes
        )

    def _available_hint(self, ctx: ToolContext) -> str:
        root = ctx.resolve_path(str(ctx.config.skills.dir), mode="read")
        if isinstance(root, Err):
            return "run skill(action='list')"
        names = [directory.name for directory in skill_directories(root.value)]
        return f"available: {', '.join(names)}" if names else "no skills exist yet"

    @staticmethod
    def _display_root(ctx: ToolContext) -> str:
        return str(ctx.config.skills.dir)

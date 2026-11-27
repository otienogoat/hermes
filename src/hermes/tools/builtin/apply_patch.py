"""`apply_patch`: exact-text replacement that preserves line endings.

A unified-diff parser is a large, fragile surface; this tool takes the smaller contract that
actually matters for an agent: replace a uniquely identified block of text, optionally across
several files. Every hunk is validated against the file's current content before anything is
written, so a patch either applies completely or not at all.

CRLF is the Windows case that must not regress (PLAN.md §11.5 case 14): the file's dominant EOL is
detected, matching happens on LF-normalized text, and the original EOL is restored on write. A
model that sends `\\n` therefore cannot rewrite every line of a CRLF file.
"""

from __future__ import annotations

import codecs
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from hermes.core.result import Err, Ok, Result
from hermes.tools.base import Tool, ToolContext
from hermes.tools.registry import register
from hermes.tools.spec import (
    ApprovalKind,
    ToolErrorCode,
    ToolFailure,
    ToolOutput,
    ToolSpec,
)


class PatchEdit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(description="File to edit, relative to the project root.")
    old_text: str = Field(
        min_length=1,
        description="Exact text to replace, including enough context to be unique.",
    )
    new_text: str = Field(description="Replacement text.")
    replace_all: bool = Field(
        default=False,
        description="Replace every occurrence instead of requiring exactly one.",
    )


class ApplyPatchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    edits: list[PatchEdit] = Field(
        min_length=1,
        description="Edits applied in order; all are validated before any file is written.",
    )


def _replace(text: str, edit: PatchEdit) -> Result[tuple[str, int], ToolFailure]:
    needle = edit.old_text.replace("\r\n", "\n")
    replacement = edit.new_text.replace("\r\n", "\n")
    count = text.count(needle)
    if count == 0:
        return Err(
            ToolFailure(
                ToolErrorCode.INVALID_ARGUMENTS,
                "old_text not found",
                hint="read the file and copy the exact text, including indentation",
            )
        )
    if count > 1 and not edit.replace_all:
        return Err(
            ToolFailure(
                ToolErrorCode.INVALID_ARGUMENTS,
                f"old_text matches {count} places",
                hint="add surrounding context or set replace_all=true",
            )
        )
    updated = (
        text.replace(needle, replacement)
        if edit.replace_all
        else text.replace(needle, replacement, 1)
    )
    return Ok((updated, count if edit.replace_all else 1))


def _detect_eol(text: str) -> str:
    return "\r\n" if "\r\n" in text else "\n"


@register
class ApplyPatch(Tool):
    spec = ToolSpec(
        name="apply_patch",
        summary="Replace exact text in one or more files, preserving line endings.",
        description=(
            "Applies one or more edits, each replacing an exact old_text with new_text. By default "
            "old_text must occur exactly once; set replace_all for every occurrence. All edits are "
            "validated before any file is written, and the file's CRLF/LF line endings are "
            "preserved. Use write_file to create a new file."
        ),
        parameters=ApplyPatchArgs,
        approval=ApprovalKind.DESTRUCTIVE,
        timeout_s=30.0,
        max_output_bytes=8 * 1024,
        idempotent=False,
        concurrency_safe=False,
        tags=frozenset({"fs", "write", "patch"}),
    )

    async def run(self, ctx: ToolContext, args: BaseModel) -> ToolOutput:
        if not isinstance(args, ApplyPatchArgs):
            return ToolOutput.failed(
                ToolFailure(ToolErrorCode.INVALID_ARGUMENTS, "expected ApplyPatchArgs")
            )

        grouped, failure = self._group(ctx, args.edits)
        if failure is not None:
            return ToolOutput.failed(failure)

        plans: list[tuple[Path, bytes]] = []
        report: list[str] = []
        total = 0
        for target, edits in grouped.items():
            prepared = self._prepare(target, edits)
            if isinstance(prepared, Err):
                return ToolOutput.failed(prepared.error)
            payload, replacements = prepared.value
            plans.append((target, payload))
            report.append(f"{edits[0].path}: {replacements} replacement(s)")
            total += replacements

        for target, payload in plans:
            try:
                target.write_bytes(payload)
            except OSError as exc:
                return ToolOutput.failed(
                    ToolFailure(ToolErrorCode.TOOL_CRASHED, f"write failed: {exc}")
                )

        header = f"applied {total} replacement(s) to {len(plans)} file(s)"
        return ToolOutput.success(
            header + "\n" + "\n".join(report),
            metadata={"files": str(len(plans)), "replacements": str(total)},
        )

    @staticmethod
    def _group(
        ctx: ToolContext, edits: list[PatchEdit]
    ) -> tuple[dict[Path, list[PatchEdit]], ToolFailure | None]:
        grouped: dict[Path, list[PatchEdit]] = {}
        for edit in edits:
            resolved = ctx.resolve_path(edit.path, mode="write")
            if isinstance(resolved, Err):
                return {}, resolved.error
            target = resolved.value
            if not target.is_file():
                return {}, ToolFailure(
                    ToolErrorCode.NOT_FOUND,
                    f"not a file: {edit.path}",
                    hint="use write_file to create it",
                )
            grouped.setdefault(target, []).append(edit)
        return grouped, None

    @staticmethod
    def _prepare(
        target: Path, edits: list[PatchEdit]
    ) -> Result[tuple[bytes, int], ToolFailure]:
        try:
            raw = target.read_bytes()
        except OSError as exc:
            return Err(ToolFailure(ToolErrorCode.NOT_FOUND, f"read failed: {exc}"))

        has_bom = raw.startswith(codecs.BOM_UTF8)
        if has_bom:
            raw = raw[len(codecs.BOM_UTF8) :]
        try:
            original = raw.decode("utf-8")
        except UnicodeDecodeError:
            return Err(
                ToolFailure(
                    ToolErrorCode.INVALID_ARGUMENTS,
                    f"not valid UTF-8: {edits[0].path}",
                )
            )

        eol = _detect_eol(original)
        text = original.replace("\r\n", "\n")
        replacements = 0
        for edit in edits:
            outcome = _replace(text, edit)
            if isinstance(outcome, Err):
                return Err(outcome.error)
            text, count = outcome.value
            replacements += count

        rendered = text.replace("\n", eol) if eol == "\r\n" else text
        payload = rendered.encode("utf-8")
        if has_bom:
            payload = codecs.BOM_UTF8 + payload
        return Ok((payload, replacements))

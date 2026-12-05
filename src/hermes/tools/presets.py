"""Named toolsets and the baseline.

A preset is a set of names, not a set of classes: the resolver filters it against the catalog, so a
tool that has not shipped yet is simply absent rather than a crash.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum


class ToolPreset(StrEnum):
    READONLY = "readonly"
    MINIMAL = "minimal"
    MINIMAL_PLUS = "minimal_plus"
    CODING = "coding"
    CODING_PLUS = "coding_plus"
    FULL = "full"


PRESETS: Mapping[ToolPreset, frozenset[str]] = {
    # The delegate's preset: look, search, and recall; nothing that changes the project.
    # (PLAN.md §6.1 row 14.)
    ToolPreset.READONLY: frozenset(
        {"read_file", "list_dir", "search_files", "session_search", "skill", "todo_list", "clarify"}
    ),
    ToolPreset.MINIMAL: frozenset(
        {"read_file", "list_dir", "apply_patch", "terminal", "todo_list", "clarify"}
    ),
    ToolPreset.MINIMAL_PLUS: frozenset(
        {
            "read_file",
            "list_dir",
            "apply_patch",
            "terminal",
            "todo_list",
            "clarify",
            "write_file",
            "search_files",
            "process_manage",
            "memory",
        }
    ),
    ToolPreset.CODING: frozenset(
        {
            "read_file",
            "list_dir",
            "apply_patch",
            "terminal",
            "todo_list",
            "clarify",
            "write_file",
            "search_files",
            "process_manage",
            "memory",
            "session_search",
            "web_fetch",
        }
    ),
    ToolPreset.CODING_PLUS: frozenset(
        {
            "read_file",
            "list_dir",
            "apply_patch",
            "terminal",
            "todo_list",
            "clarify",
            "write_file",
            "search_files",
            "process_manage",
            "memory",
            "session_search",
            "web_fetch",
            "web_search",
            "delegate",
            "skill",
            "cronjob_manage",
            "execute_code",
        }
    ),
    ToolPreset.FULL: frozenset(
        {
            "read_file",
            "list_dir",
            "apply_patch",
            "terminal",
            "todo_list",
            "clarify",
            "write_file",
            "search_files",
            "process_manage",
            "memory",
            "session_search",
            "web_fetch",
            "web_search",
            "delegate",
            "skill",
            "cronjob_manage",
            "execute_code",
            "tool_search",
            "tool_describe",
            "tool_call",
        }
    ),
}

LADDER: tuple[ToolPreset, ...] = (
    ToolPreset.MINIMAL,
    ToolPreset.MINIMAL_PLUS,
    ToolPreset.CODING,
    ToolPreset.CODING_PLUS,
    ToolPreset.FULL,
)
"""Drop order, least essential last.

`READONLY` is deliberately absent: it exists for a delegate's *starting set*, not for the parent's
budget ladder. Ranking its members first would drop `apply_patch` before `skill` at an 8k window,
which leaves a coding agent unable to edit anything — the opposite of what the cap is for.
"""


def rank(name: str) -> int:
    """How essential a tool is: the first preset that includes it, lower is more essential."""
    for index, preset in enumerate(LADDER):
        if name in PRESETS[preset]:
            return index
    return len(LADDER)

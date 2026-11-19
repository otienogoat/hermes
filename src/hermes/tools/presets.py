"""Named toolsets and the baseline.

A preset is a set of names, not a set of classes: the resolver filters it against the catalog, so a
tool that has not shipped yet is simply absent rather than a crash.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum


class ToolPreset(StrEnum):
    MINIMAL = "minimal"
    MINIMAL_PLUS = "minimal_plus"
    CODING = "coding"
    CODING_PLUS = "coding_plus"
    FULL = "full"


PRESETS: Mapping[ToolPreset, frozenset[str]] = {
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
            "mcp_bridge",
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


def rank(name: str) -> int:
    """How essential a tool is: the first preset that includes it, lower is more essential."""
    for index, preset in enumerate(LADDER):
        if name in PRESETS[preset]:
            return index
    return len(LADDER)

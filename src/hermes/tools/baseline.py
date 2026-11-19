"""Tools that no budget, preset, or profile may remove.

If these do not fit the context window, the profile is invalid and the session refuses to start
(PLAN.md §A0.2). Silently dropping `read_file` would leave the agent unable to look at anything,
which is worse than refusing.
"""

from __future__ import annotations

BASELINE: frozenset[str] = frozenset({"read_file", "todo_list", "clarify"})

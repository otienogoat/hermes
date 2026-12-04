"""Toolset resolution: (preset, profile, context) → tool names.

Pure function, no I/O, no clock, no cache. Same inputs must produce the same names, because the
result is part of a prompt snapshot and therefore part of a reviewable diff.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from hermes.config.models import LLMProfile
from hermes.core.messages import ToolSchema
from hermes.core.tokens import TokenCounter
from hermes.tools.baseline import BASELINE
from hermes.tools.catalog import ToolCatalog
from hermes.tools.presets import PRESETS, ToolPreset, rank
from hermes.tools.spec import SchemaDetail

SCHEMA_SHARE = 0.20
"""Tool schemas may consume at most this fraction of the effective context (§A0.2).

Defined here, not in `llm/limits.py`: the resolver is a tool-layer pure function and the layer map
forbids `tools/` from importing `llm/` (PLAN.md §1.1).
"""

LOCAL_TIER_TOOLS: frozenset[str] = frozenset({"web_search"})
"""Tools a `tier: local` profile never receives (PLAN.md §6.1 row 13)."""

TOOL_CAPS: tuple[tuple[int, int], ...] = (
    (8_192, 6),
    (16_384, 10),
    (32_768, 12),
    (65_536, 16),
    (131_072, 24),
)
"""Upper bounds on tool count by effective context window (§A0.2).

Ordered ascending by window: the first entry whose window is at least the effective context wins.
Above the last entry the cap is unlimited. A cap and the schema budget are independent: either can
drop a tool, and the same reverse-preset order decides which one.
"""


def tool_cap(context_tokens: int) -> int | None:
    """Max tools allowed at this context window, or `None` when unlimited (§A0.2)."""
    for window, cap in TOOL_CAPS:
        if context_tokens <= window:
            return cap
    return None


@dataclass(frozen=True, slots=True)
class Resolution:
    names: tuple[str, ...]
    dropped: tuple[str, ...]
    missing: tuple[str, ...]
    schema_tokens: int
    budget_tokens: int
    over_budget: bool


class ToolsetResolver:
    def __init__(
        self,
        catalog: ToolCatalog,
        counter: TokenCounter,
        *,
        schema_share: float = SCHEMA_SHARE,
        detail: SchemaDetail = "full",
    ) -> None:
        self._catalog = catalog
        self._counter = counter
        self._share = schema_share
        self._detail: SchemaDetail = detail

    def resolve(
        self,
        *,
        preset: ToolPreset,
        profile: LLMProfile,
        context_tokens: int,
        required: Sequence[str] = (),
    ) -> Resolution:
        budget = max(0, int(context_tokens * self._share))
        requested = set(PRESETS[preset]) | BASELINE | set(required)
        # A local profile keeps web_fetch (the app does the request) but loses web_search: the
        # provider is a hosted service the model cannot reach, so its schema is pure budget cost
        # (PLAN.md §6.1 row 13).
        if profile.tier == "local":
            requested -= LOCAL_TIER_TOOLS

        names: set[str] = set()
        missing: list[str] = []
        for name in sorted(requested):
            entry = self._catalog.get(name)
            if entry is None:
                if name in BASELINE:
                    missing.append(name)
                continue
            if entry.availability.ok:
                names.add(name)

        tokens = self._tokens(names)
        cap = tool_cap(context_tokens)
        dropped: list[str] = []
        while tokens > budget or (cap is not None and len(names) > cap):
            candidates = [name for name in names if name not in BASELINE]
            if not candidates:
                break
            # Lowest priority first: highest rank, then longest name, then name (a deterministic
            # final tiebreak so set iteration order cannot change the snapshot).
            victim = max(candidates, key=lambda name: (rank(name), len(name), name))
            names.discard(victim)
            dropped.append(victim)
            tokens = self._tokens(names)

        return Resolution(
            names=tuple(sorted(names)),
            dropped=tuple(dropped),
            missing=tuple(missing),
            schema_tokens=tokens,
            budget_tokens=budget,
            over_budget=tokens > budget,
        )

    def schemas(self, resolution: Resolution) -> tuple[ToolSchema, ...]:
        """The schemas for a resolution, using the resolver's configured detail level.

        The loop calls this instead of `catalog.specs()` so the detail policy (summary for small
        windows, full otherwise) stays a tool-layer decision.
        """
        return self._catalog.specs(resolution.names, detail=self._detail)

    def _tokens(self, names: set[str]) -> int:
        return self._counter.count_tools(
            self._catalog.specs(sorted(names), detail=self._detail)
        )

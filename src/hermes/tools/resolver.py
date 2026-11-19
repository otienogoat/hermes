"""Toolset resolution: (preset, profile, context) → tool names.

Pure function, no I/O, no clock, no cache. Same inputs must produce the same names, because the
result is part of a prompt snapshot and therefore part of a reviewable diff.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from hermes.config.models import LLMProfile
from hermes.llm.limits import SCHEMA_SHARE
from hermes.llm.tokens import TokenCounter
from hermes.tools.baseline import BASELINE
from hermes.tools.catalog import ToolCatalog
from hermes.tools.presets import PRESETS, ToolPreset, rank
from hermes.tools.spec import SchemaDetail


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
        del profile  # reserved: tier-specific policy lands with local-model tuning (Q1)
        budget = max(0, int(context_tokens * self._share))
        requested = set(PRESETS[preset]) | BASELINE | set(required)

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
        dropped: list[str] = []
        while tokens > budget:
            candidates = sorted(
                (name for name in names if name not in BASELINE),
                key=lambda name: (rank(name), -len(name)),
            )
            if not candidates:
                break
            victim = candidates[0]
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

    def _tokens(self, names: set[str]) -> int:
        return self._counter.count_tools(
            self._catalog.specs(sorted(names), detail=self._detail)
        )

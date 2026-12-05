"""Toolset resolution: presets, baseline, budget dropping, missing baseline.

The shipped catalog is deliberately small in M1 (three builtins), so the budget tests use a
synthetic catalog. Resolution is a pure function over names, and testing it against fabricated
entries keeps the test independent of which tools have shipped.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from hermes.config.defaults import default_config
from hermes.llm.tokens import HeuristicCounter
from hermes.tools.base import Tool, ToolContext
from hermes.tools.baseline import BASELINE
from hermes.tools.catalog import CatalogEntry, ToolCatalog
from hermes.tools.presets import PRESETS, ToolPreset, rank
from hermes.tools.resolver import ToolsetResolver, tool_cap
from hermes.tools.spec import Availability, ToolOutput, ToolSpec
from tests.helpers import discover


class TinyArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    value: str = Field(default="", description="Anything.")


class StubTool(Tool):
    spec = ToolSpec(name="stub_tool", summary="s", description="d", parameters=TinyArgs)

    async def run(self, ctx: ToolContext, args: BaseModel) -> ToolOutput:
        return ToolOutput.success("")


def synthetic_catalog(names: tuple[str, ...] | frozenset[str]) -> ToolCatalog:
    entries = {}
    for name in names:
        spec = ToolSpec(name=name, summary="s", description="d", parameters=TinyArgs)
        entries[name] = CatalogEntry(tool=StubTool(), spec=spec, availability=Availability(ok=True))
    return ToolCatalog(_entries=entries)


def resolver(catalog: ToolCatalog | None = None, *, schema_share: float = 0.2) -> ToolsetResolver:
    return ToolsetResolver(
        catalog or synthetic_catalog(BASELINE | PRESETS[ToolPreset.CODING]),
        HeuristicCounter(),
        schema_share=schema_share,
    )


def test_coding_preset_includes_baseline_and_preset_tools() -> None:
    resolution = resolver().resolve(
        preset=ToolPreset.CODING,
        profile=default_config().profile("fake"),
        context_tokens=100_000,
    )
    assert set(resolution.names) >= BASELINE
    assert set(PRESETS[ToolPreset.CODING]) <= set(resolution.names)
    assert resolution.dropped == ()


def test_minimal_preset_is_a_subset_of_coding() -> None:
    profile = default_config().profile("fake")
    minimal = resolver().resolve(
        preset=ToolPreset.MINIMAL, profile=profile, context_tokens=100_000
    )
    coding = resolver().resolve(
        preset=ToolPreset.CODING, profile=profile, context_tokens=100_000
    )
    assert set(minimal.names) <= set(coding.names)


def test_execute_code_ships_only_in_coding_plus_and_full() -> None:
    """Q6 is closed, but the tool needs Docker or an explicit subprocess opt-in.

    The default `coding` preset therefore stays without it.
    """
    assert "execute_code" not in PRESETS[ToolPreset.READONLY]
    assert "execute_code" not in PRESETS[ToolPreset.MINIMAL]
    assert "execute_code" not in PRESETS[ToolPreset.MINIMAL_PLUS]
    assert "execute_code" not in PRESETS[ToolPreset.CODING]
    assert "execute_code" in PRESETS[ToolPreset.CODING_PLUS]
    assert "execute_code" in PRESETS[ToolPreset.FULL]


def test_cronjob_manage_ships_only_in_coding_plus_and_full() -> None:
    """The scheduler runs under `serve`; a smaller preset should not spend schema budget on it."""
    assert "cronjob_manage" not in PRESETS[ToolPreset.MINIMAL]
    assert "cronjob_manage" not in PRESETS[ToolPreset.MINIMAL_PLUS]
    assert "cronjob_manage" not in PRESETS[ToolPreset.CODING]
    assert "cronjob_manage" in PRESETS[ToolPreset.CODING_PLUS]
    assert "cronjob_manage" in PRESETS[ToolPreset.FULL]


def test_shipped_catalog_still_resolves_baseline() -> None:
    catalog = discover()
    resolution = ToolsetResolver(catalog, HeuristicCounter()).resolve(
        preset=ToolPreset.CODING,
        profile=default_config().profile("fake"),
        context_tokens=100_000,
    )
    assert set(resolution.names) >= BASELINE
    assert "read_file" in resolution.names


def test_tools_not_in_the_catalog_are_absent_but_not_fatal() -> None:
    shipped = discover()
    absent = "cronjob_manage"  # declared in FULL, deliberately left out of this fabricated catalog
    catalog = synthetic_catalog(
        frozenset(BASELINE | PRESETS[ToolPreset.FULL]) - {absent}
    )
    resolution = ToolsetResolver(catalog, HeuristicCounter()).resolve(
        preset=ToolPreset.FULL,
        profile=default_config().profile("fake"),
        context_tokens=100_000,
    )
    assert absent not in resolution.names
    assert "read_file" in resolution.names
    assert resolution.missing == ()  # only a missing *baseline* tool is an error
    assert {"tool_search", "tool_describe", "tool_call"} <= shipped.names()  # M6


def test_missing_is_reserved_for_baseline_tools() -> None:
    resolution = resolver().resolve(
        preset=ToolPreset.FULL,
        profile=default_config().profile("fake"),
        context_tokens=100_000,
    )
    assert resolution.missing == ()


def test_missing_baseline_is_reported() -> None:
    empty = ToolsetResolver(ToolCatalog(), HeuristicCounter())
    resolution = empty.resolve(
        preset=ToolPreset.MINIMAL,
        profile=default_config().profile("fake"),
        context_tokens=100_000,
    )
    assert set(resolution.missing) == BASELINE
    assert resolution.names == ()


def test_budget_drops_lowest_rank_first_and_keeps_baseline() -> None:
    profile = default_config().profile("fake")
    full = resolver(schema_share=1.0).resolve(
        preset=ToolPreset.CODING, profile=profile, context_tokens=10_000_000
    )
    squeezed = resolver(schema_share=1.0).resolve(
        preset=ToolPreset.CODING,
        profile=profile,
        context_tokens=max(1, full.schema_tokens - 1),
    )
    assert squeezed.dropped
    assert set(squeezed.names) >= BASELINE
    assert squeezed.schema_tokens <= squeezed.budget_tokens
    assert not squeezed.over_budget


def test_dropped_tools_are_the_least_essential() -> None:
    profile = default_config().profile("fake")
    full = resolver(schema_share=1.0).resolve(
        preset=ToolPreset.CODING, profile=profile, context_tokens=10_000_000
    )
    squeezed = resolver(schema_share=1.0).resolve(
        preset=ToolPreset.CODING,
        profile=profile,
        context_tokens=max(1, full.schema_tokens - 1),
    )
    assert rank(squeezed.dropped[0]) >= rank("read_file")
    assert squeezed.dropped[0] not in BASELINE
    # Priority is full > coding_plus > coding > minimal_plus > minimal (§7.4).
    priorities = [(rank(name), len(name), name) for name in squeezed.dropped]
    assert priorities == sorted(priorities, reverse=True)


def test_resolver_is_pure() -> None:
    catalog = discover()
    first = ToolsetResolver(catalog, HeuristicCounter()).resolve(
        preset=ToolPreset.CODING, profile=default_config().profile("fake"), context_tokens=8_192
    )
    second = ToolsetResolver(catalog, HeuristicCounter()).resolve(
        preset=ToolPreset.CODING, profile=default_config().profile("fake"), context_tokens=8_192
    )
    assert first == second


def test_baseline_only_over_budget_is_flagged_not_dropped() -> None:
    resolution = resolver(schema_share=0.000001).resolve(
        preset=ToolPreset.MINIMAL,
        profile=default_config().profile("fake"),
        context_tokens=1_000_000,
    )
    assert set(resolution.names) == BASELINE
    assert set(resolution.dropped) == PRESETS[ToolPreset.MINIMAL] - BASELINE
    assert resolution.over_budget


def test_rank_ordinality() -> None:
    assert rank("read_file") == 0
    assert rank("skill") == 3  # coding_plus: offered, but dropped first at a small window
    assert rank("web_search") == 3
    assert rank("not_a_tool") == 5


def test_tool_cap_table_boundaries() -> None:
    assert tool_cap(8_192) == 6
    assert tool_cap(8_193) == 10
    assert tool_cap(16_384) == 10
    assert tool_cap(16_385) == 12
    assert tool_cap(32_768) == 12
    assert tool_cap(32_769) == 16
    assert tool_cap(65_536) == 16
    assert tool_cap(131_072) == 24
    assert tool_cap(131_073) is None


def test_cap_drops_lowest_rank_and_keeps_baseline() -> None:
    profile = default_config().profile("fake")
    catalog = synthetic_catalog(BASELINE | PRESETS[ToolPreset.CODING])
    resolution = ToolsetResolver(catalog, HeuristicCounter(), schema_share=1.0).resolve(
        preset=ToolPreset.CODING,
        profile=profile,
        context_tokens=8_192,
    )
    assert len(resolution.names) == 6
    assert set(resolution.names) >= BASELINE
    assert len(resolution.dropped) == len(PRESETS[ToolPreset.CODING] | BASELINE) - 6
    assert resolution.dropped[0] not in BASELINE
    assert not resolution.over_budget


def test_unavailable_tools_are_excluded() -> None:
    catalog = discover()
    entry = catalog.require("todo_list")
    patched = ToolCatalog(
        _entries={
            **catalog._entries,
            "todo_list": CatalogEntry(
                tool=entry.tool, spec=entry.spec, availability=Availability(ok=False)
            ),
        }
    )
    resolution = ToolsetResolver(patched, HeuristicCounter()).resolve(
        preset=ToolPreset.MINIMAL,
        profile=default_config().profile("fake"),
        context_tokens=100_000,
    )
    assert "todo_list" not in resolution.names
    assert "todo_list" not in resolution.missing


def test_required_tools_are_added() -> None:
    resolution = resolver().resolve(
        preset=ToolPreset.MINIMAL,
        profile=default_config().profile("fake"),
        context_tokens=100_000,
        required=("memory",),
    )
    assert "memory" in resolution.names
    assert "read_file" in resolution.names


def test_web_search_is_removed_for_a_local_profile() -> None:
    resolution = ToolsetResolver(discover(), HeuristicCounter()).resolve(
        preset=ToolPreset.FULL,
        profile=default_config().profile("fake"),
        context_tokens=262_144,
    )

    assert "web_search" not in resolution.names
    assert "web_fetch" in resolution.names


def test_web_search_is_available_to_a_hosted_profile() -> None:
    hosted = default_config().profile("fake").model_copy(update={"tier": "hosted"})
    resolution = ToolsetResolver(discover(), HeuristicCounter()).resolve(
        preset=ToolPreset.FULL,
        profile=hosted,
        context_tokens=262_144,
    )

    assert "web_search" in resolution.names

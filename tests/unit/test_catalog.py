"""Catalog: import-time registration, validation, availability, schema rendering."""

from __future__ import annotations

import pytest
from pydantic import BaseModel, ConfigDict, Field

from hermes.core.errors import DuplicateToolError
from hermes.tools import registry as registry_module
from hermes.tools.base import Tool, ToolContext
from hermes.tools.catalog import (
    CatalogEntry,
    CatalogProblem,
    FakeProbe,
    ToolCatalog,
    _validate,
)
from hermes.tools.registry import register, registered
from hermes.tools.spec import Availability, ToolOutput, ToolSpec


class DemoArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    value: str = Field(description="Anything.")


def demo_spec(name: str = "demo_tool") -> ToolSpec:
    return ToolSpec(
        name=name,
        summary="A demo tool.",
        description="A demo tool used by tests only.",
        parameters=DemoArgs,
    )


def test_builtins_register_at_import() -> None:
    from tests.helpers import discover

    names = discover().names()
    assert {"read_file", "todo_list", "clarify"} <= names


def test_registry_is_populated_by_import() -> None:
    from hermes.tools import builtin  # noqa: F401

    assert "read_file" in registered()


def test_duplicate_registration_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(registry_module, "_REGISTRY", {})

    class First(Tool):
        spec = demo_spec("duplicate_probe")

        async def run(self, ctx: ToolContext, args: BaseModel) -> ToolOutput:
            return ToolOutput.success("first")

    class Second(Tool):
        spec = demo_spec("duplicate_probe")

        async def run(self, ctx: ToolContext, args: BaseModel) -> ToolOutput:
            return ToolOutput.success("second")

    register(First)
    with pytest.raises(DuplicateToolError):
        register(Second)
    assert registry_module.registered()["duplicate_probe"] is First


def test_unknown_tool_lookup_returns_none() -> None:
    assert ToolCatalog().get("nope") is None


def test_require_raises_for_unknown_tool() -> None:
    with pytest.raises(KeyError):
        ToolCatalog().require("nope")


def test_specs_skip_unavailable_tools() -> None:
    from tests.helpers import discover

    catalog = discover()
    entry = catalog.require("read_file")
    unavailable = Availability(ok=False, reason="not here")
    patched = ToolCatalog(
        _entries={
            **catalog._entries,
            "read_file": CatalogEntry(tool=entry.tool, spec=entry.spec, availability=unavailable),
        }
    )
    assert "read_file" not in [schema.name for schema in patched.specs(["read_file"])]


def test_specs_unknown_name_is_skipped() -> None:
    from tests.helpers import discover

    assert discover().specs(["does_not_exist"]) == ()


def test_available_is_sorted_by_name() -> None:
    from tests.helpers import discover

    names = [entry.spec.name for entry in discover().available()]
    assert names == sorted(names)


def test_summary_detail_shortens_descriptions() -> None:
    from tests.helpers import discover

    catalog = discover()
    full = catalog.specs(["read_file"], detail="full")[0]
    summary = catalog.specs(["read_file"], detail="summary")[0]
    assert len(summary.description) <= len(full.description)
    properties = summary.parameters["properties"]
    assert isinstance(properties, dict)
    assert set(properties) == {"path", "start_line", "end_line"}
    assert all(set(spec) == {"type"} for spec in properties.values())


def test_an_allowlisted_plugin_with_no_manifest_is_reported() -> None:
    from tests.helpers import expect_ok

    catalog = expect_ok(ToolCatalog.discover(FakeProbe(), plugin_allowlist=["my_plugin"]))
    assert isinstance(catalog, ToolCatalog)
    assert any(problem.code == "plugin_unknown" for problem in catalog.problems())


def test_no_plugins_suppresses_the_plugin_scan() -> None:
    from tests.helpers import expect_ok

    catalog = expect_ok(
        ToolCatalog.discover(FakeProbe(), plugin_allowlist=["my_plugin"], no_plugins=True)
    )
    assert isinstance(catalog, ToolCatalog)
    assert catalog.problems() == ()


def test_validate_rejects_a_loose_parameters_model() -> None:
    class Loose(BaseModel):
        value: str = ""

    class Bad(Tool):
        spec = ToolSpec(name="bad_tool", summary="s", description="d", parameters=Loose)

        async def run(self, ctx: ToolContext, args: BaseModel) -> ToolOutput:
            return ToolOutput.success("")

    problems = _validate(Bad.spec, Bad)
    assert [problem.code for problem in problems] == ["invalid_tool"]
    assert problems[0].message == "parameters model must set extra='forbid'"


def test_validate_accepts_a_well_formed_tool() -> None:
    class Good(Tool):
        spec = demo_spec("good_tool")

        async def run(self, ctx: ToolContext, args: BaseModel) -> ToolOutput:
            return ToolOutput.success("")

    assert _validate(Good.spec, Good) == []


def test_catalog_problem_renders_tool_name() -> None:
    problem = CatalogProblem(code="bad", message="broken", tool="read_file")
    assert problem.render() == "bad: broken [read_file]"

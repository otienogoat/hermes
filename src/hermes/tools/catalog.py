"""Discovery and validation.

Builtins are imported once and self-register; plugins are imported only when named in
`plugins.allow` and never fetched from a network (Q2). Discovery is synchronous because every
availability probe (`shutil.which`, environment lookup) is synchronous — an async catalog would add
await points that buy nothing and make startup harder to reason about.
"""

from __future__ import annotations

import shutil
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol

from pydantic import BaseModel

from hermes.core.messages import ToolSchema
from hermes.core.result import Err, Ok, Result
from hermes.tools.base import Tool
from hermes.tools.registry import registered
from hermes.tools.spec import (
    DESCRIPTION_LIMIT,
    NAME_RE,
    SUMMARY_LIMIT,
    SUPPORTED_SPEC_VERSIONS,
    Availability,
    ToolSpec,
)

if TYPE_CHECKING:
    from hermes.extensions.loader import LoadedPlugin

CatalogSource = Literal["builtin", "plugin", "dynamic"]


@dataclass(frozen=True, slots=True)
class CatalogEntry:
    tool: Tool
    spec: ToolSpec
    availability: Availability
    source: CatalogSource = "builtin"
    origin: str | None = None


@dataclass(frozen=True, slots=True)
class CatalogProblem:
    code: str
    message: str
    tool: str | None = None

    def render(self) -> str:
        where = f" [{self.tool}]" if self.tool else ""
        return f"{self.code}: {self.message}{where}"


@dataclass(frozen=True, slots=True)
class CatalogError:
    problems: tuple[CatalogProblem, ...]

    def render(self) -> str:
        return "\n".join(problem.render() for problem in self.problems)


class PrerequisiteProbe(Protocol):
    def has_binary(self, name: str) -> bool: ...
    def binary_path(self, name: str) -> str | None: ...
    def env(self, name: str) -> str | None: ...
    def platform(self) -> str: ...


class SystemProbe:
    """Real filesystem probe. The environment arrives from `config/`, never from the process."""

    def __init__(self, env: Mapping[str, str]) -> None:
        self._env = dict(env)

    def has_binary(self, name: str) -> bool:
        return shutil.which(name) is not None

    def binary_path(self, name: str) -> str | None:
        return shutil.which(name)

    def env(self, name: str) -> str | None:
        return self._env.get(name)

    def platform(self) -> str:
        match sys.platform:
            case "win32":
                return "windows"
            case "darwin":
                return "darwin"
            case _:
                return "linux"


class FakeProbe:
    def __init__(
        self,
        *,
        binaries: Sequence[str] = (),
        env: Mapping[str, str] | None = None,
        platform: str = "windows",
    ) -> None:
        self._binaries = {name: f"C:/fake/{name}.exe" for name in binaries}
        self._env = dict(env or {})
        self._platform = platform

    def has_binary(self, name: str) -> bool:
        return name in self._binaries

    def binary_path(self, name: str) -> str | None:
        return self._binaries.get(name)

    def env(self, name: str) -> str | None:
        return self._env.get(name)

    def platform(self) -> str:
        return self._platform


@dataclass(frozen=True, slots=True)
class ToolCatalog:
    _entries: Mapping[str, CatalogEntry] = field(default_factory=dict)
    _problems: tuple[CatalogProblem, ...] = ()

    @classmethod
    def discover(
        cls,
        probe: PrerequisiteProbe,
        *,
        plugin_allowlist: Sequence[str] = (),
        no_plugins: bool = False,
        plugin_dirs: Sequence[Path] = (),
    ) -> Result[ToolCatalog, CatalogError]:
        # Import side effects: each builtin module self-registers via @register.
        from hermes.tools import builtin as _builtin  # noqa: F401

        problems: list[CatalogProblem] = []
        entries: dict[str, CatalogEntry] = {}
        for name, tool_cls in registered().items():
            spec = tool_cls.spec
            problems.extend(_validate(spec, tool_cls))
            tool = tool_cls()
            entries[name] = CatalogEntry(
                tool=tool, spec=spec, availability=tool.availability(probe)
            )

        if plugin_allowlist and not no_plugins:
            # Local import: `extensions.loader` imports `tools.base`, so keep the dependency at
            # call time to avoid a module-cycle with this adapter (M6 decision 9).
            from hermes.extensions.loader import discover_plugins

            loaded_plugins, plugin_problems = discover_plugins(
                allow=plugin_allowlist,
                dirs=plugin_dirs,
                no_plugins=no_plugins,
                probe=probe,
            )
            for problem in plugin_problems:
                problems.append(
                    CatalogProblem(
                        code=problem.code, message=problem.message, tool=problem.plugin
                    )
                )
            for plugin in loaded_plugins:
                problems.extend(_register_plugin(plugin, entries, probe))

        hard = tuple(problem for problem in problems if problem.code == "invalid_tool")
        if hard:
            return Err(CatalogError(hard))
        return Ok(cls(_entries=entries, _problems=tuple(problems)))

    def get(self, name: str) -> CatalogEntry | None:
        return self._entries.get(name)

    def require(self, name: str) -> CatalogEntry:
        entry = self._entries.get(name)
        if entry is None:
            raise KeyError(f"tool not in catalog: {name}")
        return entry

    def names(self) -> frozenset[str]:
        return frozenset(self._entries)

    def available(self) -> tuple[CatalogEntry, ...]:
        entries: list[CatalogEntry] = []
        for name in sorted(self._entries):
            entry = self._entries[name]
            if entry.availability.ok:
                entries.append(entry)
        return tuple(entries)

    def specs(
        self, names: Sequence[str], *, detail: Literal["summary", "full"] = "full"
    ) -> tuple[ToolSchema, ...]:
        out: list[ToolSchema] = []
        for name in names:
            entry = self._entries.get(name)
            if entry is None or not entry.availability.ok:
                continue
            description = (
                entry.spec.summary if detail == "summary" else entry.spec.description
            )
            out.append(
                ToolSchema(
                    name=entry.spec.name,
                    description=description,
                    parameters=entry.spec.json_schema(detail=detail),
                    strict=True,
                )
            )
        return tuple(out)

    def problems(self) -> tuple[CatalogProblem, ...]:
        return self._problems


def _register_plugin(
    plugin: LoadedPlugin,
    entries: dict[str, CatalogEntry],
    probe: PrerequisiteProbe,
) -> list[CatalogProblem]:
    """Add one loaded plugin's tools. Bad specs are reported, never fatal, and never shadow."""
    problems: list[CatalogProblem] = []
    for tool_cls in plugin.tool_classes:
        spec = tool_cls.spec
        if spec.name in entries:
            problems.append(
                CatalogProblem(
                    code="plugin_tool_collision",
                    message=f"plugin {plugin.manifest.name!r} shadows an existing tool",
                    tool=spec.name,
                )
            )
            continue
        validation = _validate(spec, tool_cls)
        if validation:
            problems.extend(
                CatalogProblem(
                    code="invalid_plugin_tool", message=item.message, tool=item.tool
                )
                for item in validation
            )
            continue
        tool = tool_cls()
        entries[spec.name] = CatalogEntry(
            tool=tool,
            spec=spec,
            availability=tool.availability(probe),
            source="plugin",
            origin=str(plugin.manifest_path),
        )
    return problems


def _validate(spec: ToolSpec, tool_cls: type[Tool]) -> list[CatalogProblem]:
    problems: list[CatalogProblem] = []

    def bad(code: str, message: str) -> None:
        problems.append(CatalogProblem(code="invalid_tool", message=message, tool=spec.name))

    if not NAME_RE.match(spec.name):
        bad("bad_name", "name must match ^[a-z][a-z0-9_]{2,40}$")
    if len(spec.summary) > SUMMARY_LIMIT:
        bad("summary_too_long", f"summary exceeds {SUMMARY_LIMIT} characters")
    if len(spec.description) > DESCRIPTION_LIMIT:
        bad("description_too_long", f"description exceeds {DESCRIPTION_LIMIT} characters")
    if spec.spec_version not in SUPPORTED_SPEC_VERSIONS:
        bad("bad_spec_version", f"unsupported spec_version {spec.spec_version}")
    if not (issubclass(spec.parameters, BaseModel) and spec.parameters is not BaseModel):
        bad("bad_parameters", "parameters must be a BaseModel subclass")
    elif spec.parameters.model_config.get("extra") != "forbid":
        bad("parameters_not_strict", "parameters model must set extra='forbid'")
    if tool_cls.spec is not spec:
        bad("classvar_mismatch", "class Tool.spec is not the registered spec")
    return problems

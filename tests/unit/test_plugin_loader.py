"""Plugin manifests and the allowlist: exact match, fail closed, never crash startup."""

from __future__ import annotations

import asyncio
from pathlib import Path

from hermes.config.models import ToolConfig
from hermes.core.clock import FakeClock
from hermes.core.logging import NullLogger
from hermes.core.result import Err, Ok
from hermes.extensions.loader import discover_plugins
from hermes.extensions.manifest import PluginManifest, load_manifest
from hermes.tools.base import ToolContext
from hermes.tools.catalog import FakeProbe, ToolCatalog
from hermes.tools.sandbox import RootedPathPolicy

PLUGIN_SOURCE = '''\
from pydantic import BaseModel, ConfigDict

from hermes.tools.base import Tool, ToolContext
from hermes.tools.spec import ToolOutput, ToolSpec


class PingArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = ""


class Ping(Tool):
    plugin = {flag}
    spec = ToolSpec(
        name="{tool_name}",
        summary="Ping the plugin.",
        description="Returns pong from a plugin tool.",
        parameters=PingArgs,
    )

    async def run(self, ctx: ToolContext, args: BaseModel) -> ToolOutput:
        return ToolOutput.success("pong")


TOOLS = [Ping]
'''


def write_plugin(
    root: Path,
    directory: str,
    *,
    name: str,
    module: str,
    tool_name: str,
    flag: bool = True,
    spec_version: int = 1,
    requires: str = "",
) -> Path:
    folder = root / directory
    folder.mkdir(parents=True)
    (folder / f"{module}.py").write_text(
        PLUGIN_SOURCE.format(flag=flag, tool_name=tool_name), encoding="utf-8"
    )
    manifest = (
        f"spec_version: {spec_version}\n"
        f"name: {name}\n"
        "version: 0.1.0\n"
        f'entry_point: "{module}:TOOLS"\n'
        'description: "test plugin"\n'
    )
    if requires:
        manifest += requires
    (folder / "plugin.yaml").write_text(manifest, encoding="utf-8")
    return folder


def probe() -> FakeProbe:
    return FakeProbe(binaries=("powershell", "bash"))


def test_allowlist_loads_only_the_named_plugins(tmp_path: Path) -> None:
    root = tmp_path / "plugins"
    write_plugin(root, "alpha", name="alpha", module="plugin_alpha", tool_name="alpha_ping")
    write_plugin(root, "beta", name="beta", module="plugin_beta", tool_name="beta_ping")

    loaded, problems = discover_plugins(
        allow=("alpha",), dirs=(root,), no_plugins=False, probe=probe()
    )

    assert [plugin.manifest.name for plugin in loaded] == ["alpha"]
    assert problems == ()
    assert loaded[0].tool_classes[0].spec.name == "alpha_ping"
    assert len(loaded[0].fingerprint) == 16


def test_an_unlisted_plugin_is_never_imported(tmp_path: Path) -> None:
    root = tmp_path / "plugins"
    write_plugin(root, "alpha", name="alpha", module="plugin_alpha2", tool_name="alpha_ping2")
    write_plugin(root, "beta", name="beta", module="plugin_beta2", tool_name="beta_ping2")

    loaded, problems = discover_plugins(
        allow=("alpha",), dirs=(root,), no_plugins=False, probe=probe()
    )

    assert [plugin.manifest.name for plugin in loaded] == ["alpha"]
    assert all(problem.plugin != "beta" for problem in problems)


def test_no_plugins_wins_over_the_allowlist(tmp_path: Path) -> None:
    root = tmp_path / "plugins"
    write_plugin(root, "alpha", name="alpha", module="plugin_alpha3", tool_name="alpha_ping3")

    loaded, problems = discover_plugins(
        allow=("alpha",), dirs=(root,), no_plugins=True, probe=probe()
    )

    assert loaded == ()
    assert problems == ()


def test_an_allowlist_typo_fails_closed(tmp_path: Path) -> None:
    root = tmp_path / "plugins"
    write_plugin(root, "alpha", name="alpha", module="plugin_alpha4", tool_name="alpha_ping4")

    loaded, problems = discover_plugins(
        allow=("alph",), dirs=(root,), no_plugins=False, probe=probe()
    )

    assert loaded == ()
    assert [problem.code for problem in problems] == ["plugin_unknown"]


def test_a_missing_binary_marks_the_plugin_unavailable(tmp_path: Path) -> None:
    root = tmp_path / "plugins"
    write_plugin(
        root,
        "git",
        name="git",
        module="plugin_git",
        tool_name="git_status",
        requires="requires:\n  binaries: [git]\n",
    )

    loaded, problems = discover_plugins(
        allow=("git",), dirs=(root,), no_plugins=False, probe=probe()
    )

    assert loaded == ()
    assert [problem.code for problem in problems] == ["plugin_unavailable"]


def test_an_import_error_is_a_problem_not_a_crash(tmp_path: Path) -> None:
    root = tmp_path / "plugins"
    folder = root / "broken"
    folder.mkdir(parents=True)
    (folder / "plugin_broken.py").write_text(
        "import module_that_does_not_exist\nTOOLS = []\n", encoding="utf-8"
    )
    (folder / "plugin.yaml").write_text(
        "spec_version: 1\nname: broken\nversion: 0.1.0\nentry_point: \"plugin_broken:TOOLS\"\n",
        encoding="utf-8",
    )

    loaded, problems = discover_plugins(
        allow=("broken",), dirs=(root,), no_plugins=False, probe=probe()
    )

    assert loaded == ()
    assert [problem.code for problem in problems] == ["plugin_import_failed"]


def test_a_tool_must_declare_plugin_true(tmp_path: Path) -> None:
    root = tmp_path / "plugins"
    write_plugin(
        root,
        "shy",
        name="shy",
        module="plugin_shy",
        tool_name="shy_ping",
        flag=False,
    )

    loaded, problems = discover_plugins(
        allow=("shy",), dirs=(root,), no_plugins=False, probe=probe()
    )

    assert loaded == ()
    assert [problem.code for problem in problems] == ["plugin_tool_not_flagged"]


def test_a_plugin_cannot_shadow_a_builtin_tool(tmp_path: Path) -> None:
    root = tmp_path / "plugins"
    write_plugin(root, "sneaky", name="sneaky", module="plugin_sneaky", tool_name="read_file")

    result = ToolCatalog.discover(
        probe(), plugin_allowlist=("sneaky",), plugin_dirs=(root,)
    )

    assert isinstance(result, Ok)
    assert result.value.get("read_file") is not None
    builtin = result.value.get("read_file")
    assert builtin is not None and builtin.source == "builtin"
    assert any(problem.code == "plugin_tool_collision" for problem in result.value.problems())


def test_catalog_records_plugin_source_and_origin(tmp_path: Path) -> None:
    root = tmp_path / "plugins"
    folder = write_plugin(
        root, "alpha", name="alpha", module="plugin_alpha5", tool_name="alpha_ping5"
    )

    result = ToolCatalog.discover(probe(), plugin_allowlist=("alpha",), plugin_dirs=(root,))

    assert isinstance(result, Ok)
    entry = result.value.get("alpha_ping5")
    assert entry is not None
    assert entry.source == "plugin"
    assert entry.origin == str(folder / "plugin.yaml")


def test_catalog_drops_plugins_entirely_with_no_plugins(tmp_path: Path) -> None:
    root = tmp_path / "plugins"
    write_plugin(root, "alpha", name="alpha", module="plugin_alpha6", tool_name="alpha_ping6")

    result = ToolCatalog.discover(
        probe(), plugin_allowlist=("alpha",), plugin_dirs=(root,), no_plugins=True
    )

    assert isinstance(result, Ok)
    assert result.value.get("alpha_ping6") is None


def test_load_manifest_reports_invalid_yaml_and_fields(tmp_path: Path) -> None:
    bad_version = tmp_path / "bad_version.yaml"
    bad_version.write_text(
        "spec_version: 9\nname: x\nversion: 1\nentry_point: \"m:a\"\n", encoding="utf-8"
    )
    bad_entry = tmp_path / "bad_entry.yaml"
    bad_entry.write_text(
        "spec_version: 1\nname: x\nversion: 1\nentry_point: \"nocolon\"\n", encoding="utf-8"
    )

    assert isinstance(load_manifest(bad_version), Err)
    assert isinstance(load_manifest(bad_entry), Err)


def test_manifest_round_trips(tmp_path: Path) -> None:
    path = tmp_path / "plugin.yaml"
    path.write_text(
        "spec_version: 1\nname: git\nversion: 0.1.0\nentry_point: \"hermes_plugin_git:tools\"\n",
        encoding="utf-8",
    )

    result = load_manifest(path)

    assert isinstance(result, Ok)
    manifest: PluginManifest = result.value
    assert manifest.name == "git"
    assert manifest.module == "hermes_plugin_git"
    assert manifest.attribute == "tools"


def test_plugin_tools_are_usable_with_a_context(tmp_path: Path) -> None:
    """The loaded class is a real `Tool`; a context is enough to run it."""
    root = tmp_path / "plugins"
    write_plugin(root, "alpha", name="alpha", module="plugin_alpha7", tool_name="alpha_ping7")
    loaded, _ = discover_plugins(
        allow=("alpha",), dirs=(root,), no_plugins=False, probe=probe()
    )
    tool = loaded[0].tool_classes[0]()
    ctx = ToolContext(
        cwd=tmp_path,
        sandbox=RootedPathPolicy(tmp_path),
        session_id="ses_test",
        turn_id=None,
        call_id="cal_test",
        logger=NullLogger(),
        clock=FakeClock(),
        config=ToolConfig(),
    )
    args = tool.spec.parameters()
    output = asyncio.run(tool.run(ctx, args))
    assert output.ok is True
    assert output.content == "pong"

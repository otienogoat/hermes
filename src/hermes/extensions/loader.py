"""Plugin discovery and loading (Q2, PLAN.md §7.5, M6 decision 9).

The allowlist is a trust boundary, not a convenience: only names in `plugins.allow` are ever
imported, matching is exact, and `--no-plugins` short-circuits before any directory is read. A
plugin is untrusted in-process code, so every failure mode — unreadable manifest, bad entry point,
import-time exception, a tool that forgets `plugin = True` — is reported as catalog data. Nothing
here raises into startup.
"""

from __future__ import annotations

import hashlib
import importlib
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from hermes.core.result import Err, Ok, Result
from hermes.extensions.manifest import MANIFEST_NAME, ManifestError, PluginManifest, load_manifest
from hermes.tools.base import Tool


class PluginProbe(Protocol):
    """The slice of `PrerequisiteProbe` a manifest's `requires` block is checked against."""

    def has_binary(self, name: str) -> bool: ...

    def env(self, name: str) -> str | None: ...

    def platform(self) -> str: ...


@dataclass(frozen=True, slots=True)
class LoadedPlugin:
    manifest: PluginManifest
    manifest_path: Path
    fingerprint: str
    tool_classes: tuple[type[Tool], ...]


@dataclass(frozen=True, slots=True)
class PluginProblem:
    code: str
    message: str
    plugin: str | None = None


def discover_plugins(
    *,
    allow: Sequence[str],
    dirs: Sequence[Path],
    no_plugins: bool,
    probe: PluginProbe,
) -> tuple[tuple[LoadedPlugin, ...], tuple[PluginProblem, ...]]:
    """Resolve the allowlist against local manifests. Never imports a plugin that is not allowed."""
    if no_plugins or not allow:
        return (), ()

    problems: list[PluginProblem] = []
    by_name: dict[str, list[Path]] = {}
    for directory in dirs:
        for manifest_path in _manifest_files(Path(directory).expanduser(), problems):
            parsed = load_manifest(manifest_path)
            if isinstance(parsed, Err):
                problems.append(
                    PluginProblem(
                        code=parsed.error.code,
                        message=f"{manifest_path}: {parsed.error.message}",
                    )
                )
                continue
            by_name.setdefault(parsed.value.name, []).append(manifest_path)

    loaded: list[LoadedPlugin] = []
    for name in allow:
        paths = by_name.get(name)
        if not paths:
            known = ", ".join(sorted(by_name)) or "none"
            problems.append(
                PluginProblem(
                    code="plugin_unknown",
                    message=f"no manifest named {name!r} (found: {known})",
                    plugin=name,
                )
            )
            continue
        if len(paths) > 1:
            problems.append(
                PluginProblem(
                    code="plugin_duplicate",
                    message=f"{name!r} is defined by {len(paths)} manifests",
                    plugin=name,
                )
            )
            continue
        loaded_plugin = _load_one(name, paths[0], probe)
        if isinstance(loaded_plugin, Err):
            problems.append(loaded_plugin.error)
            continue
        loaded.append(loaded_plugin.value)
    return tuple(loaded), tuple(problems)


def _manifest_files(directory: Path, problems: list[PluginProblem]) -> list[Path]:
    found: list[Path] = []
    try:
        if not directory.is_dir():
            return found
        direct = directory / MANIFEST_NAME
        if direct.is_file():
            found.append(direct)
        for child in sorted(directory.iterdir()):
            candidate = child / MANIFEST_NAME
            if child.is_dir() and candidate.is_file():
                found.append(candidate)
    except OSError as exc:
        problems.append(
            PluginProblem(code="plugin_dir_unreadable", message=f"{directory}: {exc}")
        )
    return found


def _load_one(
    name: str, manifest_path: Path, probe: PluginProbe
) -> Result[LoadedPlugin, PluginProblem]:
    parsed = load_manifest(manifest_path)
    if isinstance(parsed, Err):
        return Err(PluginProblem(parsed.error.code, parsed.error.message, name))
    manifest = parsed.value

    missing = _missing_requirements(manifest, probe)
    if missing is not None:
        return Err(PluginProblem("plugin_unavailable", missing, name))

    imported = _import_tools(manifest, manifest_path.parent)
    if isinstance(imported, Err):
        return Err(PluginProblem(imported.error.code, imported.error.message, name))
    if not imported.value:
        return Err(PluginProblem("plugin_no_tools", "entry_point produced no tools", name))

    return Ok(
        LoadedPlugin(
            manifest=manifest,
            manifest_path=manifest_path,
            fingerprint=_fingerprint(manifest_path),
            tool_classes=imported.value,
        )
    )


def _missing_requirements(manifest: PluginManifest, probe: PluginProbe) -> str | None:
    if manifest.requires.platforms and probe.platform() not in manifest.requires.platforms:
        return f"unsupported platform {probe.platform()}"
    missing_binaries = [
        binary for binary in manifest.requires.binaries if not probe.has_binary(binary)
    ]
    missing_env = [name for name in manifest.requires.env if probe.env(name) is None]
    parts: list[str] = []
    if missing_binaries:
        parts.append(f"missing binaries: {', '.join(missing_binaries)}")
    if missing_env:
        parts.append(f"missing environment: {', '.join(missing_env)}")
    return "; ".join(parts) or None


def _import_tools(
    manifest: PluginManifest, directory: Path
) -> Result[tuple[type[Tool], ...], ManifestError]:
    # A plugin's own directory is its import root, so `entry_point: "plugin:TOOLS"` needs no
    # installation step. No network and no package resolution happens here (Q2).
    root = str(directory)
    if root not in sys.path:
        sys.path.insert(0, root)
    try:
        module = importlib.import_module(manifest.module)
    except Exception as exc:
        # Untrusted plugin code: any import-time exception is converted to a catalog problem so a
        # broken plugin cannot take down `hermes chat` (M6 decision 9).
        return Err(ManifestError("plugin_import_failed", f"{manifest.module}: {exc}"))
    attribute = getattr(module, manifest.attribute, None)
    if attribute is None:
        return Err(
            ManifestError(
                "plugin_entry_missing",
                f"{manifest.entry_point} is not exported by {manifest.module}",
            )
        )
    if not isinstance(attribute, (list, tuple)):
        return Err(
            ManifestError(
                "plugin_entry_not_list",
                f"{manifest.entry_point} must be a list of Tool classes",
            )
        )
    classes: list[type[Tool]] = []
    for item in attribute:
        if not (isinstance(item, type) and issubclass(item, Tool)):
            return Err(
                ManifestError("plugin_entry_not_tool", f"{item!r} is not a Tool subclass")
            )
        if not item.plugin:
            return Err(
                ManifestError(
                    "plugin_tool_not_flagged",
                    f"{item.__name__} must declare plugin = True",
                )
            )
        classes.append(item)
    return Ok(tuple(classes))


def _fingerprint(path: Path) -> str:
    try:
        data = path.read_bytes()
    except OSError:
        return ""
    return hashlib.sha256(data).hexdigest()[:16]

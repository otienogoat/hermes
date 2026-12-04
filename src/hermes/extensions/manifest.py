"""Plugin manifest: the frozen `plugin.yaml` schema (PLAN.md §7.5).

A manifest is data, so it is a Pydantic model like every other durable record (AGENTS.md Rule 5).
Loading it reads one local file and never touches the network (Q2). The schema is versioned now so
adding a field later does not churn every manifest in the wild.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from hermes.core.result import Err, Ok, Result

MANIFEST_NAME = "plugin.yaml"
SUPPORTED_MANIFEST_VERSIONS = frozenset({1})
NAME_PATTERN = r"^[a-z][a-z0-9_]{1,40}$"
PLATFORMS = frozenset({"windows", "linux", "darwin"})


class ManifestError(ValueError):
    """A manifest that cannot be trusted. A normal, expected failure, not a crash."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class PluginRequires(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    binaries: tuple[str, ...] = ()
    env: tuple[str, ...] = ()
    platforms: tuple[str, ...] = ()

    @field_validator("platforms")
    @classmethod
    def _known_platforms(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        unknown = sorted(set(value) - PLATFORMS)
        if unknown:
            raise ValueError(f"unknown platforms: {', '.join(unknown)}")
        return value


class PluginManifest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    spec_version: int = Field(ge=1)
    name: str = Field(pattern=NAME_PATTERN)
    version: str = Field(min_length=1, max_length=40)
    entry_point: str = Field(min_length=3, max_length=200)
    requires: PluginRequires = Field(default_factory=PluginRequires)
    description: str = Field(default="", max_length=400)

    @field_validator("spec_version")
    @classmethod
    def _supported_version(cls, value: int) -> int:
        if value not in SUPPORTED_MANIFEST_VERSIONS:
            raise ValueError(f"unsupported spec_version {value}")
        return value

    @field_validator("entry_point")
    @classmethod
    def _entry_point_shape(cls, value: str) -> str:
        module, _, attribute = value.partition(":")
        if not module or not attribute:
            raise ValueError("entry_point must be 'module:attribute'")
        return value

    @property
    def module(self) -> str:
        return self.entry_point.partition(":")[0]

    @property
    def attribute(self) -> str:
        return self.entry_point.partition(":")[2]


def load_manifest(path: Path) -> Result[PluginManifest, ManifestError]:
    """Read and validate one `plugin.yaml`. `path` is the manifest file, not its directory."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        return Err(ManifestError("manifest_unreadable", f"{path}: {exc}"))
    try:
        raw: object = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        return Err(ManifestError("manifest_invalid_yaml", str(exc)))
    if not isinstance(raw, dict):
        return Err(ManifestError("manifest_not_mapping", f"{path} is not a YAML mapping"))
    try:
        return Ok(PluginManifest.model_validate(raw))
    except ValidationError as exc:
        first = exc.errors()[0]
        field = ".".join(str(part) for part in first.get("loc", ())) or "manifest"
        return Err(ManifestError("manifest_invalid", f"{field}: {first.get('msg', 'invalid')}"))

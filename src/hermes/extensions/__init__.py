"""Extensions: allowlisted, manifest-driven plugins (M6)."""

from hermes.extensions.loader import (
    LoadedPlugin,
    PluginProblem,
    discover_plugins,
)
from hermes.extensions.manifest import (
    MANIFEST_NAME,
    ManifestError,
    PluginManifest,
    PluginRequires,
    load_manifest,
)

__all__ = [
    "MANIFEST_NAME",
    "LoadedPlugin",
    "ManifestError",
    "PluginManifest",
    "PluginProblem",
    "PluginRequires",
    "discover_plugins",
    "load_manifest",
]

"""Synchronous self-registration for builtin tools.

Mistake 3 in AGENTS.md: the reference project calls an async registration function without
`await`, so nothing registers and nothing fails. A decorator writing a module-level dict has no
await to forget. Duplicate names raise at import, which is the earliest possible failure.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import TYPE_CHECKING

from hermes.core.errors import DuplicateToolError

if TYPE_CHECKING:
    from collections.abc import Mapping

    from hermes.tools.base import Tool

_REGISTRY: dict[str, type[Tool]] = {}


def register(cls: type[Tool]) -> type[Tool]:
    name = cls.spec.name
    existing = _REGISTRY.get(name)
    if existing is not None and existing is not cls:
        raise DuplicateToolError(f"duplicate tool name {name!r}: {existing} vs {cls}")
    _REGISTRY[name] = cls
    return cls


def registered() -> Mapping[str, type[Tool]]:
    return MappingProxyType(_REGISTRY)

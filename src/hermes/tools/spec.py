"""ToolSpec, ToolOutput, ToolFailure.

One frozen spec describes a tool to three consumers: the model (JSON Schema), the runtime
(validation, budget, timeouts), and the operator (`hermes tools`). There is no second declaration.

`ToolOutput` is the value `Tool.run` returns. It is not the `TOOL_RESULT` event payload
(`core/events.py::ToolResult`) and not the `role=tool` message block
(`core/messages.py::ToolResultBlock`) — three names, three layers (PLAN.md §7.8).

`ToolOutput.failure` is the one field added beyond PLAN.md §7.8: it lets `Tool.run` report an
expected failure as a value, so the loop's single exit point can emit `TOOL_FAILED` without
exceptions crossing the tool boundary.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel

NAME_RE = re.compile(r"^[a-z][a-z0-9_]{2,40}$")
SUMMARY_LIMIT = 80
DESCRIPTION_LIMIT = 600
SUPPORTED_SPEC_VERSIONS = frozenset({1})

class ApprovalKind(StrEnum):
    NEVER = "never"
    ALWAYS = "always"
    DESTRUCTIVE = "destructive"
    NETWORK = "network"


SchemaDetail = Literal["summary", "full"]


class ToolErrorCode(StrEnum):
    INVALID_ARGUMENTS = "invalid_arguments"
    UNKNOWN_TOOL = "unknown_tool"
    UNAVAILABLE = "unavailable"
    DENIED = "denied"
    TIMEOUT = "timeout"
    PATH_DENIED = "path_denied"
    PATH_TOO_LONG = "path_too_long"
    NOT_FOUND = "not_found"
    TOOL_CRASHED = "tool_crashed"
    OUTPUT_TOO_LARGE = "output_too_large"
    NOT_INTERACTIVE = "not_interactive"
    INCOMPLETE = "incomplete"


@dataclass(frozen=True, slots=True)
class ToolRequires:
    binaries: tuple[str, ...] = ()
    env: tuple[str, ...] = ()
    platforms: tuple[Literal["windows", "linux", "darwin"], ...] = ()
    hint: str | None = None


@dataclass(frozen=True, slots=True)
class ToolFailure:
    code: ToolErrorCode
    message: str
    retryable: bool = False
    hint: str | None = None

    def render(self) -> str:
        hint = f" ({self.hint})" if self.hint else ""
        return f"{self.code.value}: {self.message}{hint}"


@dataclass(frozen=True, slots=True)
class ToolOutput:
    ok: bool
    content: str
    truncated: bool = False
    artifacts: tuple[str, ...] = ()
    metadata: Mapping[str, str] = field(default_factory=dict)
    failure: ToolFailure | None = None

    @classmethod
    def success(
        cls,
        content: str,
        *,
        truncated: bool = False,
        artifacts: tuple[str, ...] = (),
        metadata: Mapping[str, str] | None = None,
    ) -> ToolOutput:
        return cls(
            ok=True,
            content=content,
            truncated=truncated,
            artifacts=artifacts,
            metadata=metadata or {},
        )

    @classmethod
    def failed(cls, failure: ToolFailure) -> ToolOutput:
        return cls(ok=False, content=failure.render(), failure=failure)


@dataclass(frozen=True, slots=True)
class Availability:
    ok: bool
    reason: str | None = None
    hint: str | None = None


@dataclass(frozen=True, slots=True)
class ToolSpec:
    name: str
    summary: str
    description: str
    parameters: type[BaseModel]
    spec_version: int = 1
    requires: ToolRequires = ToolRequires()
    approval: ApprovalKind = ApprovalKind.NEVER
    timeout_s: float = 30.0
    max_output_bytes: int = 64 * 1024
    concurrency_safe: bool = False
    idempotent: bool = False
    tags: frozenset[str] = frozenset()
    subject: str | None = None

    def __post_init__(self) -> None:
        if not NAME_RE.match(self.name):
            raise ValueError(f"invalid tool name {self.name!r}")
        if len(self.summary) > SUMMARY_LIMIT:
            raise ValueError(f"{self.name}: summary exceeds {SUMMARY_LIMIT} chars")
        if len(self.description) > DESCRIPTION_LIMIT:
            raise ValueError(f"{self.name}: description exceeds {DESCRIPTION_LIMIT} chars")
        if not 0 < self.timeout_s <= 3600:
            raise ValueError(f"{self.name}: timeout_s must be in (0, 3600]")
        if not 1024 <= self.max_output_bytes <= 4 * 1024 * 1024:
            raise ValueError(f"{self.name}: max_output_bytes must be in [1024, 4 MiB]")
        if self.spec_version not in SUPPORTED_SPEC_VERSIONS:
            raise ValueError(f"{self.name}: unsupported spec_version {self.spec_version}")

    def json_schema(self, *, detail: SchemaDetail = "full") -> dict[str, object]:
        from hermes.tools.schema import to_json_schema

        return to_json_schema(self.parameters, detail=detail)

    def fingerprint(self) -> str:
        canonical = json.dumps(
            {
                "name": self.name,
                "version": self.spec_version,
                "schema": self.json_schema(detail="full"),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

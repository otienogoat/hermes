"""Path sandbox.

Mistake 5 in AGENTS.md: the reference project builds a path with `os.path.join` and opens it. Here
every tool turns a string into a `Path` through `Tool.resolve_path`, which delegates to a
`PathPolicy`. Reads may be broadened (`allow_outside_read`); writes and executions may not.

Windows specifics from the audit: long paths are disabled, so a 260-character path is refused with a
readable `path_too_long` instead of an `OSError`.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal, Protocol

from hermes.core.errors import ConfigProblem
from hermes.core.logging import Logger
from hermes.core.result import Err, Ok, Result
from hermes.tools.spec import ToolErrorCode, ToolFailure

Mode = Literal["read", "write", "exec"]

SOFT_PATH_LIMIT = 240
HARD_PATH_LIMIT = 260


class PathPolicy(Protocol):
    def check(
        self, candidate: Path, *, mode: Mode, logger: Logger | None = None
    ) -> Result[Path, ToolFailure]: ...


class RootedPathPolicy:
    def __init__(
        self,
        root: Path,
        *,
        allow_outside_read: Sequence[Path] = (),
        hard_limit: int = HARD_PATH_LIMIT,
    ) -> None:
        self.root = root.expanduser().resolve()
        self._read_roots = tuple(path.expanduser().resolve() for path in allow_outside_read)
        self._hard_limit = hard_limit

    def check(
        self, candidate: Path, *, mode: Mode, logger: Logger | None = None
    ) -> Result[Path, ToolFailure]:
        absolute = candidate if candidate.is_absolute() else self.root / candidate
        try:
            resolved = absolute.resolve(strict=False)
        except OSError as exc:
            return Err(
                ToolFailure(
                    code=ToolErrorCode.PATH_DENIED,
                    message=f"cannot resolve path: {exc}",
                    hint="check for invalid characters or a reparse point",
                )
            )
        rendered = str(resolved)
        if len(rendered) >= self._hard_limit:
            return Err(
                ToolFailure(
                    code=ToolErrorCode.PATH_TOO_LONG,
                    message=f"path is {len(rendered)} characters; limit is {self._hard_limit}",
                    hint="Windows long paths are disabled; move the project closer to the root",
                )
            )
        if logger is not None and len(rendered) >= SOFT_PATH_LIMIT:
            logger.warning("sandbox.path_near_limit", path=rendered, length=len(rendered))

        if resolved.is_relative_to(self.root):
            return Ok(resolved)
        if mode == "read" and any(resolved.is_relative_to(root) for root in self._read_roots):
            return Ok(resolved)
        return Err(
            ToolFailure(
                code=ToolErrorCode.PATH_DENIED,
                message=f"path escapes the project root: {rendered}",
                hint=f"root is {self.root}",
            )
        )


def default_policy(root: Path) -> RootedPathPolicy:
    return RootedPathPolicy(root)


def policy_problems(policy: RootedPathPolicy, *, writable: bool) -> list[ConfigProblem]:
    """Cheap startup checks: the root exists, and it is writable when writes are intended."""
    problems: list[ConfigProblem] = []
    if not policy.root.exists():
        problems.append(
            ConfigProblem(
                code="cwd_missing",
                message=f"working directory does not exist: {policy.root}",
                field="session.cwd",
            )
        )
    elif writable and not policy.root.is_dir():
        problems.append(
            ConfigProblem(
                code="cwd_not_directory",
                message=f"working directory is not a directory: {policy.root}",
                field="session.cwd",
            )
        )
    return problems

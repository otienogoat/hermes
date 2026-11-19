"""Exception taxonomy.

Hermes distinguishes two failure kinds:

* **Expected failures** are values (``hermes.core.result.Err``): a missing file, an unavailable
  tool, a bad config field. They are rendered to the user and never escape as tracebacks.
* **Programmer errors** are exceptions and subclass ``HermesError``: an illegal state transition, a
  duplicate tool name, an unwrap on an ``Err``. They indicate a bug and are allowed to crash tests.
"""

from __future__ import annotations

from dataclasses import dataclass


class HermesError(Exception):
    """Base class for all programmer-error exceptions raised by this package."""


class UnwrapError(HermesError):
    """Raised when a `Result` is unwrapped on the wrong variant."""


class IllegalTransition(HermesError):
    """Raised when the agent loop attempts a transition its state machine forbids."""


class DuplicateToolError(HermesError):
    """Raised when two tools register the same name."""


class PromptTooLargeError(HermesError):
    """Raised when a profile cannot fit its own baseline tools; always a config bug."""


@dataclass(frozen=True, slots=True)
class ConfigProblem:
    """A machine-readable config or environment problem, rendered by the CLI and `doctor`."""

    code: str
    message: str
    field: str | None = None
    hint: str | None = None

    def render(self) -> str:
        location = f" [{self.field}]" if self.field else ""
        hint = f"\n  hint: {self.hint}" if self.hint else ""
        return f"{self.code}: {self.message}{location}{hint}"


@dataclass(frozen=True, slots=True)
class BuildProblem:
    """A failure while wiring the composition root."""

    code: str
    message: str
    hint: str | None = None

    def render(self) -> str:
        hint = f"\n  hint: {self.hint}" if self.hint else ""
        return f"{self.code}: {self.message}{hint}"

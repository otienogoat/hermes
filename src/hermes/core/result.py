"""Result type: expected failure as a value, programmer error as an exception.

Rule 6 of AGENTS.md. `Err` carries a value, never an exception instance, so a failure can be
serialized, compared, and rendered without a traceback.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Generic, TypeVar

from hermes.core.errors import UnwrapError

T = TypeVar("T")
E = TypeVar("E")
U = TypeVar("U")
F = TypeVar("F")


@dataclass(frozen=True, slots=True)
class Ok(Generic[T]):
    value: T

    @property
    def is_ok(self) -> bool:
        return True

    @property
    def is_err(self) -> bool:
        return False


@dataclass(frozen=True, slots=True)
class Err(Generic[E]):
    error: E

    @property
    def is_ok(self) -> bool:
        return False

    @property
    def is_err(self) -> bool:
        return True


Result = Ok[T] | Err[E]


def ok(value: T) -> Result[T, E]:
    return Ok(value)


def err(error: E) -> Result[T, E]:
    return Err(error)


def unwrap(result: Result[T, E]) -> T:
    """Return the value or raise. Only for callers that have already handled `Err`."""
    if isinstance(result, Ok):
        return result.value
    raise UnwrapError(f"called unwrap on Err: {result.error!r}")


def unwrap_err(result: Result[T, E]) -> E:
    if isinstance(result, Err):
        return result.error
    raise UnwrapError("called unwrap_err on Ok")


def map_ok(result: Result[T, E], fn: Callable[[T], U]) -> Result[U, E]:
    if isinstance(result, Ok):
        return Ok(fn(result.value))
    return Err(result.error)


def map_err(result: Result[T, E], fn: Callable[[E], F]) -> Result[T, F]:
    if isinstance(result, Err):
        return Err(fn(result.error))
    return Ok(result.value)

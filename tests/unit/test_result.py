"""Result: expected failure as a value."""

from __future__ import annotations

import pytest

from hermes.core.errors import UnwrapError
from hermes.core.result import Err, Ok, err, map_err, map_ok, ok, unwrap, unwrap_err


def test_ok_reports_success() -> None:
    value = Ok(3)
    assert value.is_ok
    assert not value.is_err
    assert value.value == 3


def test_err_reports_failure() -> None:
    value: Err[str] = Err("boom")
    assert value.is_err
    assert not value.is_ok
    assert value.error == "boom"


def test_ok_and_err_are_equal_by_value() -> None:
    assert Ok(1) == Ok(1)
    assert Err("a") == Err("a")
    assert Ok(1) != Err("a")


def test_ok_is_frozen() -> None:
    value = Ok(1)
    with pytest.raises(AttributeError):
        value.value = 2  # type: ignore[misc]


def test_helpers_construct_both_variants() -> None:
    assert ok(2) == Ok(2)
    assert err("no") == Err("no")


def test_unwrap_returns_value_or_raises() -> None:
    assert unwrap(Ok(5)) == 5
    with pytest.raises(UnwrapError):
        unwrap(Err("bad"))


def test_unwrap_err_returns_error_or_raises() -> None:
    assert unwrap_err(Err("bad")) == "bad"
    with pytest.raises(UnwrapError):
        unwrap_err(Ok(1))


def test_map_ok_only_touches_ok() -> None:
    assert map_ok(Ok(2), lambda value: value * 10) == Ok(20)
    assert map_ok(Err("bad"), lambda value: value * 10) == Err("bad")


def test_map_err_only_touches_err() -> None:
    assert map_err(Err("bad"), str.upper) == Err("BAD")
    assert map_err(Ok(1), str.upper) == Ok(1)

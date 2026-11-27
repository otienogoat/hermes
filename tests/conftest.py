"""Shared pytest fixtures and options."""

from __future__ import annotations

import pytest

from hermes.config.defaults import default_config
from hermes.config.models import Config


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--snapshot-update",
        action="store_true",
        default=False,
        help="Rewrite tests/snapshots/* instead of comparing; review the diff before committing.",
    )


@pytest.fixture
def config() -> Config:
    return default_config()

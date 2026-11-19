"""Shared pytest fixtures."""

from __future__ import annotations

import pytest

from hermes.config.defaults import default_config
from hermes.config.models import Config


@pytest.fixture
def config() -> Config:
    return default_config()

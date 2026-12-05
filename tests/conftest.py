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


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter) -> None:
    """Emit GitHub annotations for failures after capture is released.

    Actions logs need authentication, which this project's tooling does not have; annotations are
    visible on the public check-run page. Without this a red CI run on one platform is opaque.
    """
    for report in terminalreporter.stats.get("failed", []):
        lines = (report.longreprtext or "").strip().splitlines()
        diagnostic = next(
            (line.strip()[2:].strip() for line in lines if line.lstrip().startswith("E ")),
            None,
        )
        first = diagnostic or (lines[-1].strip() if lines else "test failed")
        first = first.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
        terminalreporter.write_line(f"::error title=pytest::{report.nodeid}: {first}")

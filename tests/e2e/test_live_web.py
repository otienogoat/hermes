"""One real HTTP GET, for `pytest -m live` only (PLAN.md §11: no network in unit tests)."""

from __future__ import annotations

from pathlib import Path

import pytest

from hermes.tools.builtin.web_fetch import WebFetch, WebFetchArgs
from tests.helpers import tool_context

pytestmark = [pytest.mark.live, pytest.mark.timeout(60)]


async def test_fetch_example_com(tmp_path: Path) -> None:
    output = await WebFetch().run(
        tool_context(tmp_path), WebFetchArgs(url="https://example.com/")
    )

    assert output.ok
    assert "status: 200" in output.content
    assert "Example Domain" in output.content

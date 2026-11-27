"""Minimal snapshot support.

A snapshot is a reviewed file in `tests/snapshots/`. `pytest --snapshot-update` rewrites it; a
normal run compares byte-for-byte. This is deliberately not a plugin: the update policy in PLAN.md
§11.4 is "the diff must be reviewed in the PR", and a 30-line helper keeps that visible.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

SNAPSHOT_ROOT = Path(__file__).parent / "snapshots"


def update_requested(request: pytest.FixtureRequest) -> bool:
    return bool(request.config.getoption("--snapshot-update"))


def assert_text(request: pytest.FixtureRequest, relative: str, actual: str) -> None:
    path = SNAPSHOT_ROOT / relative
    if update_requested(request):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(actual, encoding="utf-8", newline="\n")
        return
    assert path.exists(), f"missing snapshot {relative}; run pytest --snapshot-update"
    expected = path.read_text(encoding="utf-8")
    assert actual == expected, (
        f"snapshot drift in {relative}: review the diff, then run pytest --snapshot-update"
    )


def assert_json(request: pytest.FixtureRequest, relative: str, value: object) -> None:
    rendered = json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    assert_text(request, relative, rendered)

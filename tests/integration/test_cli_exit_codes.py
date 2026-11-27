"""Exit codes are part of the contract (PLAN.md §5.7).

A script wrapping `hermes` must be able to tell "you configured this wrong" (1) from "you called it
wrong" (2) from "a human interrupted" (130). These tests pin that mapping, and each one also asserts
the failure is one readable line rather than a traceback.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from click.testing import CliRunner

import hermes.main as main_module
from hermes.main import main
from tests.helpers import config_yaml


def write_config(tmp_path: Path) -> Path:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(config_yaml(tmp_path), encoding="utf-8")
    return config_path


def test_missing_api_key_is_exit_1_and_names_the_variable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    result = CliRunner().invoke(
        main,
        [
            "chat",
            "--config",
            str(write_config(tmp_path)),
            "--cwd",
            str(tmp_path),
            "-m",
            "hello",
        ],
    )

    assert result.exit_code == 1, result.output
    assert "OPENROUTER_API_KEY" in result.output
    assert "Traceback" not in result.output


def test_unreadable_config_is_exit_1_and_not_a_traceback(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        main,
        [
            "chat",
            "--config",
            str(tmp_path / "absent.yaml"),
            "--cwd",
            str(tmp_path),
            "-m",
            "hello",
        ],
    )

    assert result.exit_code == 1, result.output
    assert "config_not_found" in result.output
    assert "Traceback" not in result.output


def test_usage_error_stays_exit_2(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        main,
        ["chat", "--config", str(write_config(tmp_path)), "--json", "--cwd", str(tmp_path)],
    )

    assert result.exit_code == 2, result.output


def test_ctrl_c_at_the_asyncio_boundary_is_exit_130(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def interrupted(**_: object) -> int:
        raise KeyboardInterrupt

    monkeypatch.setattr(main_module, "_chat", interrupted)
    result = CliRunner().invoke(main, ["chat", "--cwd", str(tmp_path), "-m", "hello"])

    assert result.exit_code == 130, result.output
    assert "Traceback" not in result.output

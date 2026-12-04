"""`hermes doctor`: the manual counterpart of the terminal acceptance suite (PLAN.md §11.5).

Doctor must be honest, offline, and non-fatal about optional capabilities. The rows asserted here
are the ones PLAN.md promises: shell path + version, code page, long-path setting, `rg`, docker/ssh
presence, DB writability, tokenizer, preset, plugin paths.
"""

from __future__ import annotations

import io
import os
import shutil
from pathlib import Path

import pytest
from click.testing import CliRunner
from rich.console import Console

from hermes.config.defaults import DEFAULT_CONFIG_YAML
from hermes.main import _database_status, _doctor, main


def write_config(tmp_path: Path) -> Path:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(DEFAULT_CONFIG_YAML, encoding="utf-8")
    return config_path


def doctor(tmp_path: Path, *extra: str) -> object:
    return CliRunner().invoke(
        main,
        ["doctor", "--config", str(write_config(tmp_path)), "--cwd", str(tmp_path), *extra],
    )


def test_doctor_reports_the_windows_block(tmp_path: Path) -> None:
    result = doctor(tmp_path, "--profile", "fake")

    assert result.exit_code == 0, result.output
    for row in ("shell", "code page", "long paths", "ripgrep", "database", "tokenizer"):
        assert row in result.output, row
    assert "preset" in result.output
    assert "plugins" in result.output


@pytest.mark.windows
@pytest.mark.skipif(os.name != "nt", reason="PowerShell 5.1 is the Windows baseline")
def test_doctor_asks_the_shell_for_its_version(tmp_path: Path) -> None:
    result = doctor(tmp_path, "--profile", "fake")

    assert result.exit_code == 0, result.output
    assert shutil.which("powershell") is not None
    assert "5.1" in result.output, "PowerShell 5.1 is the audited baseline"


def test_doctor_names_the_missing_variable_without_failing(tmp_path: Path) -> None:
    """A missing key is amber, not red: doctor is how you find out what to fix."""
    with pytest.MonkeyPatch.context() as patcher:
        patcher.delenv("OPENROUTER_API_KEY", raising=False)
        result = doctor(tmp_path)

    assert result.exit_code == 0, result.output
    assert "OPENROUTER_API_KEY" in result.output
    assert ".env" in result.output


def test_doctor_fails_on_an_unreadable_config(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        main, ["doctor", "--config", str(tmp_path / "absent.yaml"), "--cwd", str(tmp_path)]
    )

    assert result.exit_code == 1
    assert "config_not_found" in result.output


def test_doctor_runs_offline_with_the_fake_profile(tmp_path: Path) -> None:
    """Doctor must work with no network and no key; the fake profile is the offline proof."""
    result = doctor(tmp_path, "--profile", "fake")

    assert result.exit_code == 0, result.output
    assert "fake" in result.output


def test_doctor_renders_on_a_legacy_code_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A redirected console is cp1252, not UTF-8; one arrow in a cell must not become a crash.

    This reproduces the real Windows failure mode: rich's legacy renderer writes the table to the
    process stream, and an unencodable character escapes as `UnicodeEncodeError` after the checks
    have already succeeded. Doctor text is ASCII for exactly this reason (AGENTS.md §3).
    """
    stream = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="strict")
    monkeypatch.setattr(
        "hermes.main.make_console",
        lambda: Console(file=stream, legacy_windows=True, color_system=None),
    )

    code = _doctor(write_config(tmp_path), "fake", tmp_path)
    stream.flush()

    assert code == 0
    assert "hermes doctor" in stream.buffer.getvalue().decode("cp1252")


def test_doctor_reports_a_missing_configured_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`tools.terminal` is what doctor checks, not the shell the default backend would use."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        DEFAULT_CONFIG_YAML
        + "\ntools:\n  terminal:\n    backend: docker\n    docker_image: alpine:3\n",
        encoding="utf-8",
    )
    real_which = shutil.which
    monkeypatch.setattr(
        "hermes.main.shutil.which", lambda name: None if name == "docker" else real_which(name)
    )

    result = CliRunner().invoke(
        main,
        ["doctor", "--config", str(config_path), "--cwd", str(tmp_path), "--profile", "fake"],
    )

    assert result.exit_code == 1, result.output
    assert "terminal" in result.output
    assert "docker:alpine:3" in result.output
    assert "not found" in result.output


def test_database_status_never_creates_the_file(tmp_path: Path) -> None:
    target = tmp_path / "state" / "hermes.db"
    text, status = _database_status(target)

    assert status == "warn"
    assert "will be created" in text
    assert not target.exists()
    assert not target.parent.exists()

    target.parent.mkdir()
    text, status = _database_status(target)
    assert status == "ok"
    assert str(target) in text


@pytest.mark.skipif(os.name != "nt", reason="Windows long paths are a registry setting")
def test_long_paths_setting_is_reported_as_a_bool_or_unknown(tmp_path: Path) -> None:
    from hermes.main import _long_paths_enabled

    value = _long_paths_enabled()
    assert value is None or isinstance(value, bool)

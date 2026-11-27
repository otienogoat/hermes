"""`--json`: one event per line on stdout and nothing else (PLAN.md §9.4).

The CLI is a surface, so this is the only place the JSONL contract can be observed end to end: a
fake profile keeps the test offline, and every line must parse as an `AgentEvent`.
"""

from __future__ import annotations

import json
from pathlib import Path

from click.testing import CliRunner

from hermes.main import main
from tests.helpers import config_yaml


def write_config(tmp_path: Path) -> Path:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(config_yaml(tmp_path), encoding="utf-8")
    return config_path


def test_chat_json_emits_only_jsonl(tmp_path: Path) -> None:
    runner = CliRunner()
    result = runner.invoke(
        main,
        [
            "chat",
            "--config",
            str(write_config(tmp_path)),
            "--profile",
            "fake",
            "--json",
            "-m",
            "hello",
            "--cwd",
            str(tmp_path),
        ],
    )

    assert result.exit_code == 0, result.stderr
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    assert lines, "the JSON surface emitted nothing"
    decoded = [json.loads(line) for line in lines]
    assert decoded[0]["type"] == "session.started"
    assert decoded[-1]["type"] == "session.ended"
    assert all({"seq", "type", "payload"} <= set(item) for item in decoded)
    assert result.stderr == ""


def test_json_requires_a_message(tmp_path: Path) -> None:
    runner = CliRunner()
    result = runner.invoke(
        main,
        [
            "chat",
            "--config",
            str(write_config(tmp_path)),
            "--profile",
            "fake",
            "--json",
            "--cwd",
            str(tmp_path),
        ],
    )

    assert result.exit_code == 2
    assert "--json requires --message" in result.stderr


def test_config_json_output_is_honoured_without_the_flag(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        config_yaml(tmp_path).replace("json_output: false", "json_output: true"),
        encoding="utf-8",
    )
    runner = CliRunner()
    result = runner.invoke(
        main,
        [
            "chat",
            "--config",
            str(config_path),
            "--profile",
            "fake",
            "-m",
            "hello",
            "--cwd",
            str(tmp_path),
        ],
    )

    assert result.exit_code == 0, result.stderr
    decoded = [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
    assert decoded[0]["type"] == "session.started"
    assert decoded[-1]["type"] == "session.ended"

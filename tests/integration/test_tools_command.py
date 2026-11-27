"""`hermes tools`: the operator's view of the catalogue (PLAN.md §7.8).

The command is the manual counterpart of `tests/snapshots/tools/*.json`: the snapshot catches drift
in CI, this command answers "what will the model actually see on *this* machine" without a model
call.
"""

from __future__ import annotations

import json
from pathlib import Path

from click.testing import CliRunner

from hermes.config.defaults import DEFAULT_CONFIG_YAML
from hermes.main import main


def run(tmp_path: Path, *args: str) -> object:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(DEFAULT_CONFIG_YAML, encoding="utf-8")
    return CliRunner().invoke(main, ["tools", "--config", str(config_path), *args])


def test_tools_lists_the_catalogue_with_approval_kinds(tmp_path: Path) -> None:
    result = run(tmp_path)

    assert result.exit_code == 0, result.output
    for name in ("clarify", "read_file", "todo_list"):
        assert name in result.output
    assert "approval" in result.output
    assert "never" in result.output


def test_tools_schema_is_the_schema_the_model_sees(tmp_path: Path) -> None:
    result = run(tmp_path, "--schema", "read_file")

    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["type"] == "function"
    assert payload["function"]["name"] == "read_file"
    parameters = payload["function"]["parameters"]
    assert parameters["type"] == "object"
    assert parameters["additionalProperties"] is False


def test_tools_schema_for_an_unknown_name_is_exit_1(tmp_path: Path) -> None:
    result = run(tmp_path, "--schema", "nope")

    assert result.exit_code == 1
    assert "unknown tool" in result.output
    assert "read_file" in result.output  # the fix line lists what does exist


def test_tools_json_is_machine_readable(tmp_path: Path) -> None:
    result = run(tmp_path, "--json")

    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert isinstance(payload, list)
    names = {item["name"] for item in payload}
    assert {"clarify", "read_file", "todo_list"} <= names
    assert all(
        {"name", "approval", "available", "tags", "spec_version", "summary"} <= set(item)
        for item in payload
    )

"""Composition root: build failures are values, and `hermes init` never clobbers a file."""

from __future__ import annotations

from pathlib import Path

from click.testing import CliRunner, Result

from hermes.config.defaults import DEFAULT_CONFIG_YAML, default_config
from hermes.config.models import SessionConfig
from hermes.core.result import Err, Ok
from hermes.main import build, main, make_transport
from tests.helpers import config_for, config_yaml


def fake_profile() -> object:
    return default_config().profile("fake")


def test_fake_transport_builds() -> None:
    result = make_transport(default_config().profile("fake"))  # type: ignore[arg-type]
    assert isinstance(result, Ok)
    assert result.value.name == "fake"


def test_unbuilt_transport_is_an_explicit_error() -> None:
    profile = default_config().profile("main").model_copy(update={"transport": "local"})
    result = make_transport(profile)
    assert isinstance(result, Err)
    assert result.error.code == "transport_not_implemented"
    assert "local" in result.error.message


def test_openrouter_transport_builds_without_touching_the_network() -> None:
    result = make_transport(default_config().profile("main"), api_key="test")
    assert isinstance(result, Ok)
    assert result.value.name == "openrouter"


async def test_unknown_profile_is_reported_with_the_available_names(tmp_path: Path) -> None:
    result = await build(
        config_for(tmp_path), cwd=tmp_path, profile_name="nope", interactive=False
    )
    assert isinstance(result, Err)
    assert result.error.code == "unknown_profile"
    assert "fake" in (result.error.hint or "")


async def test_missing_project_root_is_reported(tmp_path: Path) -> None:
    result = await build(
        config_for(tmp_path),
        cwd=tmp_path / "absent",
        profile_name="fake",
        interactive=False,
    )
    assert isinstance(result, Err)
    assert result.error.code == "invalid_project_root"


async def test_fake_profile_builds_a_runtime(tmp_path: Path) -> None:
    result = await build(
        config_for(tmp_path), cwd=tmp_path, profile_name="fake", interactive=False
    )
    assert isinstance(result, Ok)
    runtime = result.value
    assert runtime.profile.transport == "fake"
    assert runtime.session_id.startswith("ses_")
    assert runtime.surface.interactive is False
    await runtime.close()


async def test_build_honours_an_explicit_session_id(tmp_path: Path) -> None:
    result = await build(
        config_for(tmp_path),
        cwd=tmp_path,
        profile_name="fake",
        interactive=False,
        session_id="ses_fixed",
    )
    assert isinstance(result, Ok)
    assert result.value.session_id == "ses_fixed"
    await result.value.close()


async def test_unopenable_session_database_is_reported(tmp_path: Path) -> None:
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("x", encoding="utf-8")
    config = config_for(tmp_path).model_copy(
        update={"session": SessionConfig(db_path=blocker / "hermes.db")}
    )

    result = await build(config, cwd=tmp_path, profile_name="fake", interactive=False)

    assert isinstance(result, Err)
    assert result.error.code == "session_store_unavailable"


def test_init_writes_the_shipped_config(tmp_path: Path) -> None:
    target = tmp_path / "config.yaml"
    result: Result = CliRunner().invoke(main, ["init", "--path", str(target)])
    assert result.exit_code == 0
    assert target.read_text(encoding="utf-8") == DEFAULT_CONFIG_YAML


def test_init_refuses_to_overwrite_without_force(tmp_path: Path) -> None:
    target = tmp_path / "config.yaml"
    target.write_text("keep me", encoding="utf-8")
    result: Result = CliRunner().invoke(main, ["init", "--path", str(target)])
    assert result.exit_code == 1
    assert target.read_text(encoding="utf-8") == "keep me"


def test_init_overwrites_with_force(tmp_path: Path) -> None:
    target = tmp_path / "config.yaml"
    target.write_text("old", encoding="utf-8")
    result: Result = CliRunner().invoke(main, ["init", "--path", str(target), "--force"])
    assert result.exit_code == 0
    assert target.read_text(encoding="utf-8") == DEFAULT_CONFIG_YAML


def test_chat_with_the_fake_profile_runs_offline(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(config_yaml(tmp_path), encoding="utf-8")
    result: Result = CliRunner().invoke(
        main,
        [
            "chat",
            "--config",
            str(config_path),
            "--cwd",
            str(tmp_path),
            "--profile",
            "fake",
            "-m",
            "hello",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "fake transport" in result.output


def test_chat_reports_an_unknown_profile(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(config_yaml(tmp_path), encoding="utf-8")
    result: Result = CliRunner().invoke(
        main,
        [
            "chat",
            "--config",
            str(config_path),
            "--cwd",
            str(tmp_path),
            "--profile",
            "nope",
            "-m",
            "hello",
        ],
    )
    assert result.exit_code == 1
    assert "unknown_profile" in result.output

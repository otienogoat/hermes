"""Config: defaults, strict models, path resolution, and capability validation."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from hermes.config.defaults import DEFAULT_CONFIG_YAML, default_config
from hermes.config.loader import api_key_for, load_config, resolve_config_path
from hermes.config.models import AgentConfig, Config, LLMProfile, RetryConfig
from hermes.core.result import Err, Ok
from hermes.llm.limits import (
    effective_context,
    effective_max_output,
    validate_profile,
)
from hermes.llm.transport import TransportCapabilities


def test_shipped_yaml_parses_into_the_same_config_as_defaults() -> None:
    from yaml import safe_load

    parsed = Config.model_validate(safe_load(DEFAULT_CONFIG_YAML))
    assert parsed == default_config()


def test_default_config_has_both_profiles() -> None:
    config = default_config()
    assert set(config.llm.profiles) == {"main", "fake"}
    assert config.profile().transport == "openrouter"
    assert config.profile("fake").transport == "fake"


def test_config_hash_is_stable_and_model_sensitive() -> None:
    base = default_config()
    assert base.config_hash() == default_config().config_hash()
    other = base.profile().model_copy(update={"model": "elsewhere/model"})
    profiles = {**base.llm.profiles, "main": other}
    changed = base.model_copy(update={"llm": base.llm.model_copy(update={"profiles": profiles})})
    assert changed.config_hash() != base.config_hash()


def test_unknown_field_is_rejected_with_its_name() -> None:
    raw = {
        "llm": {
            "default_profile": "main",
            "profiles": {
                "main": {"transport": "fake", "model": "fake/echo", "context_window": 4096}
            },
        },
        "typo_field": True,
    }
    with pytest.raises(ValidationError) as excinfo:
        Config.model_validate(raw)
    assert "typo_field" in str(excinfo.value)


def test_default_profile_must_exist() -> None:
    raw = {
        "llm": {
            "default_profile": "missing",
            "profiles": {
                "main": {"transport": "fake", "model": "fake/echo", "context_window": 4096}
            },
        }
    }
    with pytest.raises(ValidationError, match="default_profile"):
        Config.model_validate(raw)


def test_compact_threshold_must_be_below_refuse_threshold() -> None:
    with pytest.raises(ValidationError, match="compact_at"):
        AgentConfig(compact_at=0.96, refuse_at=0.95)


def test_retry_base_delay_must_not_exceed_max_delay() -> None:
    with pytest.raises(ValidationError, match="base_delay_s"):
        RetryConfig(base_delay_s=30.0, max_delay_s=20.0)


def test_resolve_config_path_prefers_explicit_then_env(tmp_path: Path) -> None:
    explicit = tmp_path / "explicit.yaml"
    assert resolve_config_path(explicit, env={}) == explicit
    from_env = resolve_config_path(None, env={"HERMES_CONFIG": str(tmp_path / "env.yaml")})
    assert from_env == tmp_path / "env.yaml"


def test_load_missing_explicit_file_is_a_result_error(tmp_path: Path) -> None:
    result = load_config(tmp_path / "absent.yaml", env={})
    assert isinstance(result, Err)
    assert result.error.code == "config_not_found"


def test_load_invalid_yaml_is_a_result_error(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("llm: [unclosed", encoding="utf-8")
    result = load_config(path, env={})
    assert isinstance(result, Err)
    assert result.error.code == "config_unreadable"


def test_load_validation_error_reports_the_field(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        "llm:\n  default_profile: main\n  profiles:\n    main:\n      transport: fake\n",
        encoding="utf-8",
    )
    result = load_config(path, env={})
    assert isinstance(result, Err)
    assert result.error.code == "config_invalid"
    assert result.error.field is not None


def test_load_empty_file_falls_back_to_defaults(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("", encoding="utf-8")
    result = load_config(path, env={})
    assert isinstance(result, Ok)
    assert result.value == default_config()


def test_api_key_for_profile_without_env_name_returns_empty() -> None:
    profile = default_config().profile("fake")
    assert api_key_for(profile) == Ok("")


def test_api_key_for_missing_variable_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HERMES_TEST_MISSING_KEY", raising=False)
    profile = LLMProfile(
        transport="openrouter", model="x/y", api_key_env="HERMES_TEST_MISSING_KEY",
        context_window=4096,
    )
    result = api_key_for(profile)
    assert isinstance(result, Err)
    assert result.error.code == "missing_api_key"


def test_effective_context_is_clamped_by_transport() -> None:
    caps = TransportCapabilities(max_context=10_000)
    profile = LLMProfile(transport="fake", model="m", context_window=50_000)
    assert effective_context(profile, caps) == 10_000


def test_effective_max_output_never_exceeds_a_quarter_of_context() -> None:
    caps = TransportCapabilities(max_context=10_000, max_output=9_000)
    profile = LLMProfile(
        transport="fake", model="m", context_window=10_000, max_output_tokens=8_000
    )
    assert effective_max_output(profile, caps) == 2_500


def test_profile_declaring_native_tools_against_text_only_transport() -> None:
    caps = TransportCapabilities(native_tools=False)
    profile = LLMProfile(
        transport="fake", model="m", context_window=4096, native_tool_calls=True
    )
    problems = validate_profile(profile, caps)
    assert any(problem.code == "native_tools_unsupported" for problem in problems)


def test_valid_profile_reports_nothing() -> None:
    caps = TransportCapabilities(max_context=128_000, max_output=8_192)
    profile = LLMProfile(
        transport="fake", model="m", context_window=16_384, max_output_tokens=4_096,
        native_tool_calls=True,
    )
    assert validate_profile(profile, caps) == []


def test_hf_tokenizer_requires_a_model() -> None:
    with pytest.raises(ValidationError) as excinfo:
        LLMProfile(
            transport="local", model="m", context_window=4096, tokenizer="hf"
        )
    assert "hf_model" in str(excinfo.value)


def test_web_defaults_are_on_but_configurable_off() -> None:
    assert default_config().tools.web.search_provider == "duckduckgo"
    assert default_config().tools.web.fetch_timeout_s > 0

"""Config loading.

Resolution order: explicit path → ``$HERMES_CONFIG`` → ``./config.yaml`` → ``~/.hermes/config.yaml``
→ built-in defaults. `.env` is read here and nowhere else (Rule 8).
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import ValidationError

from hermes.config.defaults import DEFAULT_CONFIG_PATH, default_config
from hermes.config.models import Config, LLMProfile
from hermes.core.errors import ConfigProblem
from hermes.core.result import Err, Ok, Result

ENV_CONFIG = "HERMES_CONFIG"
ENV_FILE = ".env"


def environment() -> dict[str, str]:
    """The process environment, as a plain mapping.

    The only place the process environment is read; everything above `config/` receives it as an
    argument (AGENTS.md Rule 8).
    """
    return dict(os.environ)


def resolve_config_path(
    explicit: Path | None = None, *, env: Mapping[str, str] | None = None
) -> Path | None:
    values = os.environ if env is None else env
    if explicit is not None:
        return Path(explicit).expanduser()
    from_env = values.get(ENV_CONFIG)
    if from_env:
        return Path(from_env).expanduser()
    for candidate in (Path.cwd() / "config.yaml", DEFAULT_CONFIG_PATH):
        if candidate.exists():
            return candidate.expanduser()
    return None


def load_config(
    path: Path | None = None, *, env: Mapping[str, str] | None = None
) -> Result[Config, ConfigProblem]:
    load_dotenv(dotenv_path=Path.cwd() / ENV_FILE, override=False)
    resolved = resolve_config_path(path, env=env)
    if resolved is None:
        return Ok(default_config())
    if not resolved.exists():
        return Err(
            ConfigProblem(
                code="config_not_found",
                message=f"config file not found: {resolved}",
                hint="run `hermes init` to write a starter config.yaml",
            )
        )
    try:
        raw: Any = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        return Err(ConfigProblem(code="config_unreadable", message=str(exc), field=str(resolved)))
    if raw is None:
        return Ok(default_config())
    if not isinstance(raw, dict):
        return Err(
            ConfigProblem(
                code="config_invalid_root",
                message="config root must be a mapping",
                field=str(resolved),
            )
        )
    try:
        return Ok(Config.model_validate(raw))
    except ValidationError as exc:
        first = exc.errors()[0]
        field = ".".join(str(part) for part in first.get("loc", ())) or None
        return Err(
            ConfigProblem(
                code="config_invalid",
                message=str(first.get("msg", "invalid config")),
                field=field,
                hint=f"in {resolved}",
            )
        )


def api_key_for(profile: LLMProfile) -> Result[str, ConfigProblem]:
    if profile.api_key_env is None:
        return Ok("")
    value = os.environ.get(profile.api_key_env)
    if not value:
        return Err(
            ConfigProblem(
                code="missing_api_key",
                message=f"environment variable {profile.api_key_env} is not set",
                field=profile.api_key_env,
                hint=f"add {profile.api_key_env}=... to .env",
            )
        )
    return Ok(value)

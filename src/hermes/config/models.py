"""Configuration models. The only place environment facts (models, paths, shells) are declared.

Every model forbids extra fields: a typo in `config.yaml` must fail at load with the field name,
not be silently ignored. Every model is frozen: nothing in the runtime can mutate the model after
startup (Mistake 4 in AGENTS.md).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

TransportName = Literal["openrouter", "openai", "local", "fake"]
TokenizerName = Literal["heuristic", "cl100k_base", "o200k_base", "cohere"]
PresetName = Literal["minimal", "minimal_plus", "coding", "coding_plus", "full"]


class Pricing(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    input_per_m: float = Field(default=0.0, ge=0.0)
    output_per_m: float = Field(default=0.0, ge=0.0)


class LLMProfile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    transport: TransportName
    model: str = Field(min_length=1)
    api_key_env: str | None = None
    base_url: str | None = None
    context_window: int = Field(ge=1024)
    max_output_tokens: int = Field(default=4096, ge=1)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    seed: int | None = None
    native_tool_calls: bool = True
    parallel_tool_calls: bool = False
    prompt_cache: Literal["none", "prefix", "auto"] = "none"
    json_mode: Literal["none", "object"] = "none"
    tokenizer: TokenizerName = "heuristic"
    tier: Literal["hosted", "local"] = "hosted"
    pricing: Pricing | None = None


class RetryConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    max_attempts: int = Field(default=4, ge=1, le=10)
    base_delay_s: float = Field(default=1.0, ge=0.0)
    max_delay_s: float = Field(default=20.0, gt=0.0)
    jitter: float = Field(default=0.2, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _delays_ordered(self) -> RetryConfig:
        if self.base_delay_s > self.max_delay_s:
            raise ValueError("base_delay_s must not exceed max_delay_s")
        return self


class LLMConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    default_profile: str = "main"
    profiles: dict[str, LLMProfile]
    retry: RetryConfig = Field(default_factory=RetryConfig)

    @model_validator(mode="after")
    def _default_exists(self) -> LLMConfig:
        if self.default_profile not in self.profiles:
            raise ValueError(
                f"default_profile {self.default_profile!r} is not in profiles "
                f"{sorted(self.profiles)}"
            )
        return self


class AgentConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    max_iterations: int = Field(default=90, ge=1, le=1000)
    max_total_tokens: int = Field(default=2_000_000, ge=1)
    max_wall_clock_s: float = Field(default=3600.0, gt=0.0)
    max_output_bytes: int = Field(default=4 * 1024 * 1024, ge=1024)
    request_timeout_s: float = Field(default=120.0, gt=0.0)
    compact_at: float = Field(default=0.85, gt=0.5, lt=1.0)
    refuse_at: float = Field(default=0.95, gt=0.5, le=1.0)
    preset: PresetName = "coding"

    @model_validator(mode="after")
    def _thresholds_ordered(self) -> AgentConfig:
        if self.compact_at >= self.refuse_at:
            raise ValueError("compact_at must be below refuse_at")
        return self


class ToolConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    max_output_bytes: int = Field(default=64 * 1024, ge=256)
    search_backend: Literal["auto", "rg", "python"] = "auto"
    shell: Literal["auto", "powershell", "pwsh", "bash"] = "auto"


class PluginPolicy(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    allow: tuple[str, ...] = ()
    dirs: tuple[Path, ...] = (Path("~/.hermes/plugins"),)
    no_plugins: bool = False
    allow_entry_points: bool = False


class SurfaceConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["cli"] = "cli"
    show_reasoning: bool = False
    json_output: bool = False


class SessionConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    db_path: Path = Path("~/.hermes/hermes.db")
    cwd: Path = Path(".")


class MemoryConfig(BaseModel):
    """Where the markdown projections of durable memory are written (PLAN.md §0.5).

    `project=False` keeps the database as the only artifact: the `memory` tool still reads and
    writes, but nothing is rendered to disk. Useful when a project wants memory without files
    appearing in a watched directory.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    dir: Path = Path("~/.hermes/memory")
    project: bool = True


class Config(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    llm: LLMConfig
    agent: AgentConfig = Field(default_factory=AgentConfig)
    tools: ToolConfig = Field(default_factory=ToolConfig)
    plugins: PluginPolicy = Field(default_factory=PluginPolicy)
    surface: SurfaceConfig = Field(default_factory=SurfaceConfig)
    session: SessionConfig = Field(default_factory=SessionConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)

    def profile(self, name: str | None = None) -> LLMProfile:
        key = name or self.llm.default_profile
        return self.llm.profiles[key]

    def config_hash(self) -> str:
        payload = self.model_dump_json(exclude_none=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

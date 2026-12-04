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
TokenizerName = Literal["heuristic", "cl100k_base", "o200k_base", "cohere", "hf"]
PresetName = Literal[
    "readonly", "minimal", "minimal_plus", "coding", "coding_plus", "full"
]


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
    hf_model: str | None = None
    tier: Literal["hosted", "local"] = "hosted"
    pricing: Pricing | None = None

    @model_validator(mode="after")
    def _hf_model_required(self) -> LLMProfile:
        if self.tokenizer == "hf" and not self.hf_model:
            raise ValueError("tokenizer 'hf' requires hf_model (a local tokenizer id)")
        return self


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


class WebConfig(BaseModel):
    """Network tools: one timeout, one byte cap, one search provider (PLAN.md §6.1 rows 12-13).

    `search_provider: none` is a real choice, not a placeholder: an air-gapped or offline install
    turns the tool off at the config layer and `hermes tools` reports why it is unavailable.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    fetch_timeout_s: float = Field(default=20.0, gt=0.0, le=120.0)
    max_fetch_bytes: int = Field(default=2 * 1024 * 1024, ge=1024, le=16 * 1024 * 1024)
    user_agent: str = Field(default="hermes/0.1", min_length=1, max_length=200)
    search_provider: Literal["none", "duckduckgo"] = "duckduckgo"
    search_endpoint: str = Field(
        default="https://html.duckduckgo.com/html/", min_length=8, max_length=500
    )


class SkillConfig(BaseModel):
    """Where markdown skills live, and the per-load cap (PLAN.md §6.1 row 15).

    `dir` is relative to the project root so a repository can carry its own skills; the sandbox
    checks every read, so pointing it outside the root is refused rather than silently widened.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    dir: Path = Path("skills")
    max_skill_bytes: int = Field(default=64 * 1024, ge=1024, le=1024 * 1024)


class TerminalConfig(BaseModel):
    """Which host a command runs on (PLAN.md §6.1 rows 6-7, M5).

    A backend is selected, never inferred: `ssh` without a target and `docker` without an image are
    configuration errors at load time, not a runtime surprise halfway through a session.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    backend: Literal["local", "ssh", "docker"] = "local"
    ssh_target: str | None = Field(default=None, min_length=1, max_length=300)
    ssh_port: int = Field(default=22, ge=1, le=65535)
    ssh_options: tuple[str, ...] = ()
    docker_image: str | None = Field(default=None, min_length=1, max_length=300)

    @model_validator(mode="after")
    def _backend_complete(self) -> TerminalConfig:
        if self.backend == "ssh" and self.ssh_target is None:
            raise ValueError("terminal.backend 'ssh' requires ssh_target (user@host)")
        if self.backend == "docker" and self.docker_image is None:
            raise ValueError("terminal.backend 'docker' requires docker_image")
        for field_name in ("ssh_target", "docker_image"):
            value = getattr(self, field_name)
            if value is not None and value.startswith("-"):
                # Both values become argv entries right before the remote command; a leading dash
                # would be parsed as an option by ssh/docker instead of as a host or image.
                raise ValueError(f"terminal.{field_name} must not start with '-'")
        return self


class CodeConfig(BaseModel):
    """How `execute_code` runs model-authored programs (PLAN.md §6.3 row 18, Q6).

    `docker` is the default because it is the only shipped policy that is a real boundary.
    `subprocess` is an explicit opt-in: an audit hook blocks paths, sockets, and process spawns, but
    native code can bypass it. The image is a tag, never an arbitrary argv flag.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    backend: Literal["docker", "subprocess"] = "docker"
    docker_image: str = Field(default="python:3.12-slim", min_length=1, max_length=300)
    tmp_size_mb: int = Field(default=64, ge=1, le=1024)

    @model_validator(mode="after")
    def _image_is_not_an_option(self) -> CodeConfig:
        if self.docker_image.startswith("-"):
            raise ValueError("tools.code.docker_image must not start with '-'")
        return self


class ToolConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    max_output_bytes: int = Field(default=64 * 1024, ge=256)
    search_backend: Literal["auto", "rg", "python"] = "auto"
    shell: Literal["auto", "powershell", "pwsh", "bash"] = "auto"
    web: WebConfig = Field(default_factory=WebConfig)
    skills: SkillConfig = Field(default_factory=SkillConfig)
    terminal: TerminalConfig = Field(default_factory=TerminalConfig)
    code: CodeConfig = Field(default_factory=CodeConfig)


class PluginPolicy(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    allow: tuple[str, ...] = ()
    dirs: tuple[Path, ...] = (Path("~/.hermes/plugins"),)
    no_plugins: bool = False
    allow_entry_points: bool = False


class McpServerConfig(BaseModel):
    """One stdio JSON-RPC server. An MCP server is untrusted code (M6 decision 11)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(pattern=r"^[a-z][a-z0-9_]{1,40}$")
    command: str = Field(min_length=1, max_length=300)
    args: tuple[str, ...] = ()
    timeout_s: float = Field(default=30.0, gt=0, le=600)


class McpConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    servers: tuple[McpServerConfig, ...] = ()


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
    mcp: McpConfig = Field(default_factory=McpConfig)
    surface: SurfaceConfig = Field(default_factory=SurfaceConfig)
    session: SessionConfig = Field(default_factory=SessionConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)

    def profile(self, name: str | None = None) -> LLMProfile:
        key = name or self.llm.default_profile
        return self.llm.profiles[key]

    def config_hash(self) -> str:
        payload = self.model_dump_json(exclude_none=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

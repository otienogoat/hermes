"""Shipped defaults.

`hermes init` writes `DEFAULT_CONFIG_YAML` verbatim, so the documented config, the default config,
and the file a user gets are the same artefact. Tests assert the YAML parses into `Config` with no
field drift.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from hermes.config.models import Config

DEFAULT_CONFIG_PATH = Path("~/.hermes/config.yaml")

DEFAULT_CONFIG_YAML = """\
# Hermes configuration. This is the only place a model name, path, or shell appears.
llm:
  default_profile: main
  profiles:
    main:
      transport: openrouter
      model: cohere/north-mini-code:free
      api_key_env: OPENROUTER_API_KEY
      context_window: 256000
      max_output_tokens: 4096
      temperature: 0.2
      seed: 7
      native_tool_calls: true
      parallel_tool_calls: false
      prompt_cache: prefix
      json_mode: none
      tokenizer: cohere
      tier: hosted
    fake:
      # Offline profile: no network, scripted replies. Used by tests and `--profile fake`.
      transport: fake
      model: fake/echo
      context_window: 8192
      max_output_tokens: 1024
      temperature: 0.0
      native_tool_calls: false
      tokenizer: heuristic
      tier: local
  retry:
    max_attempts: 4
    base_delay_s: 1.0
    max_delay_s: 20.0
    jitter: 0.2

agent:
  max_iterations: 30              # M1 default profile is a free tier: 429s are expected (§A0.9)
  max_total_tokens: 2000000
  max_wall_clock_s: 3600
  max_output_bytes: 4194304
  request_timeout_s: 120
  compact_at: 0.85
  refuse_at: 0.95
  preset: coding

tools:
  max_output_bytes: 65536
  search_backend: auto
  shell: auto
  web:
    fetch_timeout_s: 20
    max_fetch_bytes: 2097152
    user_agent: hermes/0.1
    search_provider: duckduckgo      # none disables web_search without touching presets
    search_endpoint: https://html.duckduckgo.com/html/
  terminal:
    backend: local                   # local | ssh | docker
    ssh_port: 22
    ssh_options: []
    # ssh_target: user@host          # required when backend: ssh
    # docker_image: alpine:3         # required when backend: docker
  code:
    backend: docker                  # docker | subprocess (subprocess is not a sandbox)
    docker_image: python:3.12-slim
    tmp_size_mb: 64
  skills:
    dir: skills                      # relative to the project root; sandbox-checked
    max_skill_bytes: 65536

plugins:
  allow: []
  dirs: ["~/.hermes/plugins"]
  no_plugins: false
  allow_entry_points: false

mcp:
  # A server is only started when its name is also in plugins.allow; --no-plugins disables both.
  servers: []

surface:
  kind: cli
  show_reasoning: false
  json_output: false

session:
  db_path: "~/.hermes/hermes.db"
  cwd: "."

memory:
  dir: "~/.hermes/memory"          # MEMORY.md / USER.md / SOUL.md are rendered here
  project: true
"""


def default_config() -> Config:
    raw = yaml.safe_load(DEFAULT_CONFIG_YAML)
    return Config.model_validate(raw)

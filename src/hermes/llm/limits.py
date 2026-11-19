"""Budget arithmetic and capability validation (PLAN.md §4.7)."""

from __future__ import annotations

from hermes.config.models import LLMProfile
from hermes.core.errors import ConfigProblem
from hermes.llm.transport import TransportCapabilities

SCHEMA_SHARE = 0.20
"""Tool schemas may consume at most this fraction of the effective context (§A0.2)."""


def effective_context(profile: LLMProfile, caps: TransportCapabilities) -> int:
    return min(profile.context_window, caps.max_context)


def effective_max_output(profile: LLMProfile, caps: TransportCapabilities) -> int:
    context = effective_context(profile, caps)
    return max(1, min(profile.max_output_tokens, caps.max_output, context // 4))


def validate_profile(profile: LLMProfile, caps: TransportCapabilities) -> list[ConfigProblem]:
    """Return problems, never raise. `hermes doctor` prints these; startup refuses on any."""
    problems: list[ConfigProblem] = []
    field = f"llm.profiles.{profile.model}"

    if profile.native_tool_calls and not caps.native_tools:
        problems.append(
            ConfigProblem(
                code="native_tools_unsupported",
                message=(
                    f"profile declares native_tool_calls but transport {profile.transport!r} "
                    "has none"
                ),
                field=field,
                hint="set native_tool_calls: false to use the text tool protocol",
            )
        )
    if profile.parallel_tool_calls and not caps.parallel_tool_calls:
        problems.append(
            ConfigProblem(
                code="parallel_tools_unsupported",
                message=(
                    "profile enables parallel_tool_calls but the transport does not support them"
                ),
                field=field,
                hint="set parallel_tool_calls: false",
            )
        )
    if profile.context_window > caps.max_context:
        problems.append(
            ConfigProblem(
                code="context_clamped",
                message=(
                    f"declared context_window {profile.context_window} exceeds transport maximum "
                    f"{caps.max_context}; effective context is clamped"
                ),
                field=field,
            )
        )
    if profile.json_mode != "none" and not caps.json_mode:
        problems.append(
            ConfigProblem(
                code="json_mode_unsupported",
                message="profile requests json_mode but the transport does not support it",
                field=field,
                hint="set json_mode: none",
            )
        )
    if profile.prompt_cache != "none" and caps.prompt_cache == "none":
        problems.append(
            ConfigProblem(
                code="prompt_cache_unsupported",
                message="profile requests prompt caching but the transport has none",
                field=field,
                hint="set prompt_cache: none (local models reuse the KV cache instead)",
            )
        )
    if profile.max_output_tokens > effective_max_output(profile, caps):
        problems.append(
            ConfigProblem(
                code="output_clamped",
                message=(
                    f"max_output_tokens {profile.max_output_tokens} exceeds the usable maximum "
                    f"{effective_max_output(profile, caps)}"
                ),
                field=field,
            )
        )
    return problems

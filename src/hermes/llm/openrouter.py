"""OpenRouter transport: the OpenAI-compatible transport plus three declared differences.

A subclass, not a flag, because each difference is a provider fact rather than a runtime choice
(PLAN.md §4.4):

* reasoning deltas arrive on `delta.reasoning` (the base class already reads both spellings);
* usage is opt-in through `stream_options.include_usage` — always on here, because budget
  accounting has no fallback once a stream has started;
* the base URL and the attribution headers are fixed.

Capability *claims* still come from the profile; `histogram.validate_profile()` refuses a profile
that requests more than these capabilities offer.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import ClassVar

from hermes.llm.openai_chat import OpenAIChatTransport


class OpenRouterTransport(OpenAIChatTransport):
    name: ClassVar[str] = "openrouter"
    BASE_URL: ClassVar[str] = "https://openrouter.ai/api/v1"
    HEADERS: ClassVar[Mapping[str, str]] = MappingProxyType(
        {
            "HTTP-Referer": "https://github.com/local/hermes",
            "X-Title": "hermes",
        }
    )
    DEFAULT_BASE_URL: ClassVar[str | None] = BASE_URL
    DEFAULT_HEADERS: ClassVar[Mapping[str, str]] = HEADERS
    INCLUDE_USAGE: ClassVar[bool] = True

"""Token counting with a mandatory LRU cache.

Mistake 7 in AGENTS.md: the reference project re-encodes the entire prompt every turn. The cache
lives in the base class so every counter inherits it, and budget decisions use *fractions* of the
window with a safety margin, so a 15% estimate error cannot cause a hard overflow (§A0.7).
"""

from __future__ import annotations

import json
import math
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Sequence
from typing import ClassVar

from hermes.llm.types import Message, TextBlock, ToolCallBlock, ToolResultBlock, ToolSchema

DEFAULT_MAX_ENTRIES = 4096


class TokenCounter(ABC):
    name: ClassVar[str]

    def __init__(self, *, max_entries: int = DEFAULT_MAX_ENTRIES) -> None:
        self._cache: OrderedDict[str, int] = OrderedDict()
        self._max_entries = max_entries
        self._hits = 0
        self._misses = 0

    @abstractmethod
    def _count(self, text: str) -> int: ...

    def count(self, text: str) -> int:
        cached = self._cache.get(text)
        if cached is not None:
            self._hits += 1
            self._cache.move_to_end(text)
            return cached
        self._misses += 1
        value = self._count(text)
        self._cache[text] = value
        if len(self._cache) > self._max_entries:
            self._cache.popitem(last=False)
        return value

    def count_messages(self, messages: Sequence[Message]) -> int:
        total = 0
        for message in messages:
            total += 4
            for block in message.blocks:
                match block:
                    case TextBlock():
                        total += self.count(block.text) + 2
                    case ToolCallBlock():
                        total += self.count(block.name) + 4
                        total += self.count(_canonical(block.arguments))
                    case ToolResultBlock():
                        total += self.count(block.content) + 6
        return total

    def count_tools(self, tools: Sequence[ToolSchema]) -> int:
        total = 0
        for tool in tools:
            total += self.count(_canonical(tool.parameters)) + self.count(tool.name) + 12
        return total

    def cache_stats(self) -> tuple[int, int]:
        return self._hits, self._misses


class HeuristicCounter(TokenCounter):
    """``ceil(len / chars_per_token)``. Calibrated per tokenizer family, never exact."""

    name = "heuristic"

    def __init__(
        self, *, chars_per_token: float = 3.6, max_entries: int = DEFAULT_MAX_ENTRIES
    ) -> None:
        super().__init__(max_entries=max_entries)
        if chars_per_token <= 0:
            raise ValueError("chars_per_token must be positive")
        self._ratio = chars_per_token

    def _count(self, text: str) -> int:
        if not text:
            return 0
        return max(1, math.ceil(len(text) / self._ratio))


class TiktokenCounter(TokenCounter):
    """Exact for OpenAI tokenizers. Requires the optional ``tokens`` extra."""

    name = "tiktoken"

    def __init__(
        self, encoding: str = "o200k_base", *, max_entries: int = DEFAULT_MAX_ENTRIES
    ) -> None:
        super().__init__(max_entries=max_entries)
        try:
            import tiktoken
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise RuntimeError(
                "TiktokenCounter requires the 'tokens' extra: pip install 'hermes[tokens]'"
            ) from exc
        self._encoding = tiktoken.get_encoding(encoding)

    def _count(self, text: str) -> int:
        if not text:
            return 0
        return len(self._encoding.encode(text, disallowed_special=()))


def build_counter(tokenizer: str) -> TokenCounter:
    """Selection is driven by the profile's declared tokenizer, never by guesswork (§A0.7)."""
    match tokenizer:
        case "heuristic" | "cohere":
            return HeuristicCounter()
        case "cl100k_base" | "o200k_base":
            return TiktokenCounter(tokenizer)
        case _:
            return HeuristicCounter()


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)

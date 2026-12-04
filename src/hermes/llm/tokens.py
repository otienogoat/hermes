"""Concrete token counters.

The `TokenCounter` ABC and its LRU cache live in `core/tokens.py` so `context/` never imports
`llm/` (PLAN.md §1.1, §4.8). These implementations know about tokenizer families, and
`TiktokenCounter` owns the optional `tiktoken` dependency; `main.py` builds one and injects it.
"""

from __future__ import annotations

import math

from hermes.core.tokens import DEFAULT_MAX_ENTRIES, TokenCounter

__all__ = ["HFTokenizerCounter", "HeuristicCounter", "TiktokenCounter", "build_counter"]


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


class HFTokenizerCounter(TokenCounter):
    """Exact for a local Hugging Face tokenizer. Requires the optional ``hf`` extra.

    `local_files_only=True` is deliberate: counting tokens happens on every turn, and a counter
    that downloads a tokenizer mid-session would turn a context check into a network call.
    """

    name = "hf"

    def __init__(
        self,
        model_id: str,
        *,
        max_entries: int = DEFAULT_MAX_ENTRIES,
        local_files_only: bool = True,
    ) -> None:
        super().__init__(max_entries=max_entries)
        try:
            from transformers import AutoTokenizer
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise RuntimeError(
                "HFTokenizerCounter requires the 'hf' extra: pip install 'hermes[hf]'"
            ) from exc
        self._tokenizer = AutoTokenizer.from_pretrained(
            model_id, local_files_only=local_files_only
        )

    def _count(self, text: str) -> int:
        if not text:
            return 0
        return len(self._tokenizer.encode(text, add_special_tokens=False))


def build_counter(tokenizer: str, *, hf_model: str | None = None) -> TokenCounter:
    """Selection is driven by the profile's declared tokenizer, never by guesswork (§A0.7)."""
    match tokenizer:
        case "heuristic" | "cohere":
            return HeuristicCounter()
        case "cl100k_base" | "o200k_base":
            return TiktokenCounter(tokenizer)
        case "hf":
            if hf_model is None:
                raise RuntimeError("tokenizer 'hf' requires hf_model")
            return HFTokenizerCounter(hf_model)
        case _:
            return HeuristicCounter()

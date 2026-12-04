"""Network helpers behind `web_fetch` and `web_search`.

They live under `tools/` because a network call is a tool side effect, not a general service: the
same layer rules apply, and the transport has no business knowing about HTTP.
"""

from __future__ import annotations

__all__: list[str] = []

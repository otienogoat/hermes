"""Wrapper-script cleanup: a transient Windows lock must not leak the temp file.

`test_16` in `test_windows_terminal.py` asserts the invariant after 100 runs. CI runs Defender,
which can hold a just-closed `.ps1` for a moment; a single `unlink` then fails and the file leaks.
These unit tests pin the retry so the acceptance test does not have to rely on runner timing.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from hermes.tools.terminal.local import UNLINK_ATTEMPTS, _unlink_when_free


async def test_a_transient_lock_is_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "hermes-wrapper.ps1"
    target.write_text("exit 0\n", encoding="utf-8")
    real_unlink = Path.unlink
    calls = 0

    def flaky(self: Path, *, missing_ok: bool = False) -> None:
        nonlocal calls
        calls += 1
        if calls < 3:
            raise PermissionError(13, "held by another process")
        real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", flaky)

    await _unlink_when_free(target)

    assert calls == 3
    assert not target.exists()


async def test_persistent_lock_gives_up_without_raising(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "hermes-wrapper.ps1"
    target.write_text("exit 0\n", encoding="utf-8")
    calls = 0

    def locked(self: Path, *, missing_ok: bool = False) -> None:
        nonlocal calls
        del self, missing_ok
        calls += 1
        raise PermissionError(13, "still held")

    monkeypatch.setattr(Path, "unlink", locked)

    await _unlink_when_free(target)

    assert calls == UNLINK_ATTEMPTS
    # The file really is still there; the helper must not crash the command that produced it.
    assert target.exists()

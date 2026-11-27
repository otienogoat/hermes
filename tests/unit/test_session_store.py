"""Session storage: each session owns its message list (Mistake 2, proved in M1).

`session/sqlite.py` arrives in M3 with a real `SessionState`, but the leak the reference project
had — a class-level `_messages: list = []` shared by every instance — is preventable now. These
tests make the in-memory store prove the invariant first, so the SQLite implementation has a
contract to satisfy.
"""

from __future__ import annotations

from hermes.core.clock import FakeClock
from hermes.core.messages import Message
from hermes.session.store import InMemorySessionStore, SessionMeta


def meta(session_id: str) -> SessionMeta:
    return SessionMeta(
        session_id=session_id,
        model="fake/echo",
        cwd="C:/project",
        created_at=FakeClock().now(),
    )


async def test_state_does_not_share_messages() -> None:
    store = InMemorySessionStore()
    await store.create(meta("ses_a"))
    await store.create(meta("ses_b"))

    await store.append_message("ses_a", Message.user("only in a"))

    assert len(await store.messages("ses_a")) == 1
    assert await store.messages("ses_b") == ()


async def test_two_stores_do_not_share_state() -> None:
    first = InMemorySessionStore()
    second = InMemorySessionStore()
    await first.create(meta("ses_a"))
    await first.append_message("ses_a", Message.user("hello"))

    assert await second.messages("ses_a") == ()
    assert second.all() == {}


async def test_created_at_is_copied_per_session() -> None:
    store = InMemorySessionStore()
    await store.create(meta("ses_a"))
    await store.create(meta("ses_b"))

    a = await store.get("ses_a")
    b = await store.get("ses_b")
    assert a is not None and b is not None
    assert a is not b
    assert a.session_id != b.session_id

"""HTTP and WebSocket protocol against the real loop, fake transport, real SQLite.

The app is created over `SessionHub`, but the hub is built lazily inside Starlette's lifespan so
every SQLite connection and `asyncio.Lock` belongs to the portal's event loop. Nothing here binds a
port: `TestClient` drives the ASGI app directly.
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from pathlib import Path

from starlette.testclient import TestClient

from hermes.config.models import Config
from hermes.core.events import AgentEvent
from hermes.core.result import Ok
from hermes.llm.fake import FakeTransport, ScriptedCall, TurnScript
from hermes.llm.transport import Transport
from hermes.main import Harness, SessionHub, build_harness
from hermes.surfaces.http.server import ServiceSession, create_app
from tests.helpers import config_for


class LazyHub:
    """`SessionService` that builds the harness on first use, inside the server's event loop."""

    def __init__(self, config: Config, cwd: Path, transport: Transport) -> None:
        self.config = config
        self.cwd = cwd
        self.transport = transport
        self.hub: SessionHub | None = None

    async def _ensure(self) -> SessionHub:
        if self.hub is None:
            built = await build_harness(
                self.config,
                cwd=self.cwd,
                profile_name="fake",
                transport=self.transport,
            )
            assert isinstance(built, Ok), built
            harness = built.value
            assert isinstance(harness, Harness)
            self.hub = SessionHub(harness)
        return self.hub

    async def create(
        self, *, session_id: str | None = None, message: str | None = None
    ) -> ServiceSession:
        return await (await self._ensure()).create(session_id=session_id, message=message)

    def get(self, session_id: str) -> ServiceSession | None:
        return None if self.hub is None else self.hub.get(session_id)

    async def send(self, handle: ServiceSession, text: str) -> bool:
        return await (await self._ensure()).send(handle, text)

    def interrupt(self, handle: ServiceSession) -> None:
        if self.hub is not None:
            self.hub.interrupt(handle)

    async def last_seq(self, session_id: str) -> int:
        return await (await self._ensure()).last_seq(session_id)

    def read_events(
        self, session_id: str, *, after_seq: int = 0
    ) -> AsyncIterator[AgentEvent]:
        async def _read() -> AsyncIterator[AgentEvent]:
            hub = await self._ensure()
            async for event in hub.read_events(session_id, after_seq=after_seq):
                yield event

        return _read()

    async def close(self) -> None:
        if self.hub is not None:
            await self.hub.close()


def frames_until(
    ws: object, *, event_type: str | None = None, frame_type: str | None = None
) -> list[dict[str, object]]:
    frames: list[dict[str, object]] = []
    for _ in range(400):
        frame = ws.receive_json()  # type: ignore[attr-defined]
        assert isinstance(frame, dict)
        frames.append(frame)
        if event_type is not None and frame.get("type") == event_type:
            return frames
        if frame_type is not None and frame.get("frame") == frame_type:
            return frames
    raise AssertionError(f"no {event_type or frame_type} frame in {frames[-5:]}")


def event_types(frames: list[dict[str, object]]) -> list[str]:
    return [
        str(frame["type"])
        for frame in frames
        if frame.get("frame") == "event" and "type" in frame
    ]


def test_session_runs_over_rest_and_ws(tmp_path: Path) -> None:
    transport = FakeTransport([TurnScript(text="first answer")], default_text="second answer")
    hub = LazyHub(config_for(tmp_path), tmp_path, transport)
    app = create_app(hub)

    with TestClient(app) as client:
        created = client.post("/sessions", json={"message": "hello"})
        assert created.status_code == 201
        session_id = created.json()["session_id"]

        with client.websocket_connect(f"/sessions/{session_id}/events") as ws:
            hello = ws.receive_json()
            assert hello["frame"] == "hello"
            frames = frames_until(ws, event_type="session.ended")

        types = event_types(frames)
        assert types[0] == "session.started"
        assert "model.text_delta" in types
        assert types[-1] == "session.ended"

        before = client.get(f"/sessions/{session_id}/events").json()["events"]
        accepted = client.post(
            f"/sessions/{session_id}/messages", json={"text": "again"}
        )
        assert accepted.status_code == 202
        with client.websocket_connect(
            f"/sessions/{session_id}/events?after_seq={len(before)}"
        ) as ws:
            ws.receive_json()
            frames = frames_until(ws, event_type="session.ended")
        assert "session.resumed" in event_types(frames)

        replay = client.get(f"/sessions/{session_id}/events").json()["events"]
        assert replay[-1]["type"] == "session.ended"
        assert client.get("/healthz").json() == {"ok": True}


def test_clarify_round_trip_reaches_the_model(tmp_path: Path) -> None:
    transport = FakeTransport(
        [
            TurnScript(
                tool_calls=(
                    ScriptedCall(
                        name="clarify",
                        arguments={"question": "Which colour?", "options": ["red", "blue"]},
                    ),
                )
            ),
            TurnScript(text="blue it is"),
        ]
    )
    hub = LazyHub(config_for(tmp_path), tmp_path, transport)
    app = create_app(hub)

    with TestClient(app) as client:
        created = client.post("/sessions", json={"message": "pick a colour"})
        session_id = created.json()["session_id"]
        with client.websocket_connect(f"/sessions/{session_id}/events") as ws:
            ws.receive_json()
            frames = frames_until(ws, frame_type="clarify")
            question = frames[-1]
            assert question["question"] == "Which colour?"
            answered = client.post(
                f"/sessions/{session_id}/answers",
                json={"answer": "blue", "question_id": question["id"]},
            )
            assert answered.status_code == 200
            frames_until(ws, event_type="session.ended")

    last_request = transport.requests()[-1]
    assert "USER_ANSWER: blue" in last_request.messages[-1].text()


def test_closing_the_socket_denies_a_pending_approval(tmp_path: Path) -> None:
    transport = FakeTransport(
        [
            TurnScript(
                tool_calls=(
                    ScriptedCall(name="terminal", arguments={"command": "echo hi"}),
                )
            ),
            TurnScript(text="done"),
        ]
    )
    hub = LazyHub(config_for(tmp_path), tmp_path, transport)
    app = create_app(hub)

    with TestClient(app) as client:
        created = client.post("/sessions", json={})
        session_id = created.json()["session_id"]
        with client.websocket_connect(f"/sessions/{session_id}/events") as ws:
            ws.receive_json()
            client.post(f"/sessions/{session_id}/messages", json={"text": "run it"})
            frames_until(ws, event_type="control.approval_requested")
        # Leaving the `with` disconnects. The surface either denies the pending future or, when the
        # disconnect raced ahead of registration, refuses the request outright; the loop then emits
        # `tool.denied`. Poll with a sleep so the loop task can run between reads.
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            events = client.get(f"/sessions/{session_id}/events").json()["events"]
            if any(item["type"] == "tool.denied" for item in events):
                break
            time.sleep(0.02)
        else:
            handle = None if hub.hub is None else hub.hub.get(session_id)
            state = {
                "events": [item["type"] for item in events],
                "pending": None if handle is None else handle.surface.pending_approvals(),
                "subscribers": None if handle is None else handle.surface.has_subscribers(),
                "pump_done": None if handle is None or handle.task is None else handle.task.done(),
            }
            raise AssertionError(f"disconnect did not deny the approval: {state}")


def test_bad_bodies_and_unknown_sessions_are_typed_errors(tmp_path: Path) -> None:
    hub = LazyHub(config_for(tmp_path), tmp_path, FakeTransport([]))
    app = create_app(hub)

    with TestClient(app) as client:
        assert client.post("/sessions", json={"nope": 1}).status_code == 400
        assert client.get("/sessions/ses_missing").status_code == 404
        assert (
            client.post("/sessions/ses_missing/messages", json={"text": "hi"}).status_code
            == 404
        )


def test_session_ids_can_be_chosen(tmp_path: Path) -> None:
    hub = LazyHub(config_for(tmp_path), tmp_path, FakeTransport([]))
    app = create_app(hub)

    with TestClient(app) as client:
        created = client.post("/sessions", json={"session_id": "ses_known"})
        assert created.status_code == 201
        assert created.json()["session_id"] == "ses_known"
        assert client.get("/sessions/ses_known").status_code == 200
        assert client.get("/sessions/ses_known/events").json()["events"] == []

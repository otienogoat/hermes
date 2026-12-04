"""Starlette app for the HTTP/WS surface.

The app is routes plus typed bodies; it owns no policy and no session lifecycle. A `SessionService`
supplies the sessions, which keeps this module inside the surface layer (it imports `core` and
`surfaces`, never `agent`, `tools`, `session`, or `main`). The composition root implements the
protocol.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Literal, Protocol, TypeVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route, WebSocketRoute
from starlette.websockets import WebSocket

from hermes.agent.approval import ApprovalOutcome
from hermes.core.events import AgentEvent
from hermes.surfaces.http.surface import ApiServerSurface, frame_event

MAX_TEXT_CHARS = 100_000
MAX_ANSWER_CHARS = 16_384
WS_OVERFLOW_CLOSE = 1013
WS_UNKNOWN_SESSION = 4404

ModelT = TypeVar("ModelT", bound=BaseModel)


class ServiceSession(Protocol):
    @property
    def session_id(self) -> str: ...

    @property
    def surface(self) -> ApiServerSurface: ...


class SessionService(Protocol):
    """What the app needs from the composition root. Structural, so tests can stub it."""

    async def create(
        self, *, session_id: str | None = None, message: str | None = None
    ) -> ServiceSession: ...

    def get(self, session_id: str) -> ServiceSession | None: ...

    async def send(self, handle: ServiceSession, text: str) -> bool: ...

    def interrupt(self, handle: ServiceSession) -> None: ...

    async def last_seq(self, session_id: str) -> int: ...

    def read_events(
        self, session_id: str, *, after_seq: int = 0
    ) -> AsyncIterator[AgentEvent]: ...

    async def close(self) -> None: ...


class NewSessionBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str | None = Field(default=None, min_length=3, max_length=80)
    message: str | None = Field(default=None, min_length=1, max_length=MAX_TEXT_CHARS)


class MessageBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)


class AnswerBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str = Field(max_length=MAX_ANSWER_CHARS)
    question_id: str | None = Field(default=None, min_length=3, max_length=80)


class ApprovalBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    outcome: Literal["approved", "approved_always", "denied"]


class BodyError(ValueError):
    """A request body that failed validation. The route turns it into a 400."""


async def _body(request: Request, model: type[ModelT]) -> ModelT:
    payload = await request.json()
    if not isinstance(payload, dict):
        raise BodyError("body must be a JSON object")
    try:
        return model.model_validate(payload)
    except ValidationError as exc:
        raise BodyError(exc.errors()[0].get("msg", "invalid body")) from exc


def _bad_request(exc: ValueError) -> JSONResponse:
    return JSONResponse({"error": "invalid_request", "detail": str(exc)}, status_code=400)


async def _watch_disconnect(websocket: WebSocket) -> None:
    """Wake the sender when the client goes away; inbound commands arrive over REST instead."""
    while True:
        message = await websocket.receive()
        if message.get("type") == "websocket.disconnect":
            return


def _missing(session_id: str) -> JSONResponse:
    return JSONResponse(
        {"error": "unknown_session", "session_id": session_id}, status_code=404
    )


def create_app(service: SessionService) -> Starlette:
    """Build the app. Called once by the composition root and by tests."""

    async def healthz(request: Request) -> Response:
        del request
        return JSONResponse({"ok": True})

    async def create_session(request: Request) -> Response:
        try:
            body = await _body(request, NewSessionBody)
        except ValueError as exc:
            return _bad_request(exc)
        try:
            handle = await service.create(session_id=body.session_id, message=body.message)
        except ValueError as exc:
            return JSONResponse(
                {"error": "session_active", "detail": str(exc)}, status_code=409
            )
        return JSONResponse(
            {
                "session_id": handle.session_id,
                "events": f"/sessions/{handle.session_id}/events",
            },
            status_code=201,
        )

    async def session_info(request: Request) -> Response:
        session_id = request.path_params["session_id"]
        handle = service.get(session_id)
        if handle is None:
            return _missing(session_id)
        return JSONResponse(
            {
                "session_id": session_id,
                "pending_approvals": list(handle.surface.pending_approvals()),
            }
        )

    async def send_message(request: Request) -> Response:
        session_id = request.path_params["session_id"]
        handle = service.get(session_id)
        if handle is None:
            return _missing(session_id)
        try:
            body = await _body(request, MessageBody)
        except ValueError as exc:
            return _bad_request(exc)
        started = await service.send(handle, body.text)
        if not started:
            return JSONResponse({"error": "turn_running"}, status_code=409)
        handle.surface.accept_message(body.text)
        return JSONResponse({"accepted": True}, status_code=202)

    async def interrupt(request: Request) -> Response:
        session_id = request.path_params["session_id"]
        handle = service.get(session_id)
        if handle is None:
            return _missing(session_id)
        service.interrupt(handle)
        return JSONResponse({"interrupted": True}, status_code=202)

    async def answer(request: Request) -> Response:
        session_id = request.path_params["session_id"]
        handle = service.get(session_id)
        if handle is None:
            return _missing(session_id)
        try:
            body = await _body(request, AnswerBody)
        except ValueError as exc:
            return _bad_request(exc)
        resolved = handle.surface.answer_clarify(
            body.answer, question_id=body.question_id
        )
        if not resolved:
            return JSONResponse({"error": "no_pending_question"}, status_code=404)
        return JSONResponse({"resolved": True})

    async def approve(request: Request) -> Response:
        session_id = request.path_params["session_id"]
        call_id = request.path_params["call_id"]
        handle = service.get(session_id)
        if handle is None:
            return _missing(session_id)
        try:
            body = await _body(request, ApprovalBody)
        except ValueError as exc:
            return _bad_request(exc)
        resolved = handle.surface.resolve_approval(
            call_id, ApprovalOutcome(body.outcome)
        )
        if not resolved:
            return JSONResponse({"error": "no_pending_approval"}, status_code=404)
        return JSONResponse({"resolved": True})

    async def replay_events(request: Request) -> Response:
        session_id = request.path_params["session_id"]
        if service.get(session_id) is None:
            return _missing(session_id)
        try:
            after = int(request.query_params.get("after_seq", "0"))
        except ValueError:
            return JSONResponse({"error": "invalid_after_seq"}, status_code=400)
        events: list[dict[str, object]] = []
        async for event in service.read_events(session_id, after_seq=after):
            events.append(event.to_dict())
        return JSONResponse({"session_id": session_id, "events": events})

    async def events_ws(websocket: WebSocket) -> None:
        session_id = websocket.path_params["session_id"]
        handle = service.get(session_id)
        if handle is None:
            await websocket.close(code=WS_UNKNOWN_SESSION)
            return
        await websocket.accept()
        subscriber = handle.surface.subscribe()
        watcher = asyncio.create_task(_watch_disconnect(websocket))
        try:
            try:
                after = int(websocket.query_params.get("after_seq", "0"))
            except ValueError:
                after = 0
            snapshot = await service.last_seq(session_id)
            await websocket.send_json(
                {"frame": "hello", "session_id": session_id, "last_seq": snapshot}
            )
            async for past in service.read_events(session_id, after_seq=after):
                if past.seq > snapshot:
                    break
                await websocket.send_json(frame_event(past))
            while True:
                getter = asyncio.create_task(subscriber.queue.get())
                done, _ = await asyncio.wait(
                    {getter, watcher}, return_when=asyncio.FIRST_COMPLETED
                )
                if watcher in done:
                    getter.cancel()
                    await asyncio.gather(getter, return_exceptions=True)
                    return
                frame = getter.result()
                if subscriber.overflowed:
                    await websocket.close(code=WS_OVERFLOW_CLOSE)
                    return
                event = frame.get("event")
                if isinstance(event, dict):
                    seq = event.get("seq")
                    if isinstance(seq, int) and seq <= snapshot:
                        # The replay above already carried these; they raced with subscribe.
                        continue
                await websocket.send_json(frame)
                if frame.get("frame") == "closed":
                    return
        finally:
            # TestClient closes a websocket by cancelling the app task, so cleanup must not depend
            # on an await completing: unsubscribe and deny first, then reap the watcher.
            watcher.cancel()
            handle.surface.unsubscribe(subscriber)
            if not handle.surface.has_subscribers():
                handle.surface.abandon_questions()
            await asyncio.gather(watcher, return_exceptions=True)

    @asynccontextmanager
    async def lifespan(_app: Starlette) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await service.close()

    routes: list[Route | WebSocketRoute] = [
        Route("/healthz", healthz),
        Route("/sessions", create_session, methods=["POST"]),
        Route("/sessions/{session_id}", session_info),
        Route("/sessions/{session_id}/messages", send_message, methods=["POST"]),
        Route("/sessions/{session_id}/interrupt", interrupt, methods=["POST"]),
        Route("/sessions/{session_id}/answers", answer, methods=["POST"]),
        Route(
            "/sessions/{session_id}/approvals/{call_id}", approve, methods=["POST"]
        ),
        Route("/sessions/{session_id}/events", replay_events),
        WebSocketRoute("/sessions/{session_id}/events", events_ws),
    ]
    return Starlette(routes=routes, lifespan=lifespan)

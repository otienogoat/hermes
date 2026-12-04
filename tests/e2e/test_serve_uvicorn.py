"""`hermes serve` over real uvicorn, not TestClient.

`TestClient` drives the ASGI app directly; it never exercises uvicorn's lifespan, socket binding,
or WebSocket transport. This test starts the CLI as a child process on a free loopback port and
drives it with stdlib HTTP and a real WebSocket client. It is marked `slow` because it binds a
port and starts a process.
"""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest
from websockets.sync.client import connect

from hermes.config.defaults import DEFAULT_CONFIG_YAML

pytestmark = [pytest.mark.slow, pytest.mark.timeout(120)]


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def request(port: int, method: str, path: str, body: dict[str, object] | None = None) -> object:
    data = None if body is None else json.dumps(body).encode("utf-8")
    headers = {"content-type": "application/json"} if data is not None else {}
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}", data=data, method=method, headers=headers
    )
    with urllib.request.urlopen(req, timeout=5) as response:
        return json.loads(response.read())


def wait_until_ready(port: int, process: subprocess.Popen[bytes], deadline: float) -> None:
    while time.monotonic() < deadline:
        if process.poll() is not None:
            stdout, stderr = process.communicate(timeout=5)
            raise AssertionError(
                f"server exited early: {stdout.decode(errors='replace')} "
                f"{stderr.decode(errors='replace')}"
            )
        try:
            health = request(port, "GET", "/healthz")
        except OSError:
            time.sleep(0.05)
            continue
        if isinstance(health, dict) and health.get("ok"):
            return
    raise AssertionError("server did not become ready")


def stop(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is None:
        process.terminate()
    try:
        process.communicate(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.communicate(timeout=5)


def test_serve_binds_a_real_port_and_streams_over_websocket(tmp_path: Path) -> None:
    config = tmp_path / "config.yaml"
    db_path = (tmp_path / "hermes.db").as_posix()
    config.write_text(
        DEFAULT_CONFIG_YAML.replace(
            'db_path: "~/.hermes/hermes.db"', f'db_path: "{db_path}"'
        ),
        encoding="utf-8",
    )
    port = free_port()
    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "from hermes.main import main; main()",
            "serve",
            "--config",
            str(config),
            "--profile",
            "fake",
            "--port",
            str(port),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        wait_until_ready(port, process, time.monotonic() + 30.0)
        created = request(port, "POST", "/sessions", {})
        assert isinstance(created, dict)
        session_id = str(created["session_id"])

        with connect(f"ws://127.0.0.1:{port}/sessions/{session_id}/events") as websocket:
            hello = json.loads(websocket.recv(timeout=5))
            assert hello["frame"] == "hello"
            request(port, "POST", f"/sessions/{session_id}/messages", {"text": "hello"})
            seen: list[str] = []
            for _ in range(100):
                frame = json.loads(websocket.recv(timeout=10))
                event_type = frame.get("type")
                if isinstance(event_type, str):
                    seen.append(event_type)
                if event_type == "session.ended":
                    break
            else:
                raise AssertionError(f"no session.ended; saw {seen}")

        assert "model.text_delta" in seen
        assert "session.ended" in seen
        events = request(port, "GET", f"/sessions/{session_id}/events")
        assert isinstance(events, dict)
        recorded = [item["type"] for item in events["events"]]
        assert recorded[-1] == "session.ended"
    finally:
        stop(process)

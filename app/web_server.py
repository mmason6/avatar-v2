"""
HTTP server (background thread) for static UI + JSON API + last TTS WAV + SSE.

When main.py runs with the web UI enabled, Piper writes LAST_TTS_WAV_PATH; the
browser may play it for TTS + lip-sync (see AVATAR_AUDIO_SINK in main).

GET /api/events — text/event-stream; emits JSON when a turn is finalized (low latency).
"""

from __future__ import annotations

import json
import mimetypes
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import constants as C
from app.session_state import SessionState
from perception.camera_capture import get_latest_preview_jpeg

ROOT = Path(__file__).resolve().parent.parent
STATIC = (ROOT / "static").resolve()

_turn_notifier = threading.Condition()


def finalize_turn_for_ui(
    state: SessionState,
    *,
    transcript: str,
    interpreter: str,
    perception: str,
    focus: str,
    memory_update: str,
    response: str,
    has_audio: bool,
) -> None:
    """Publish one immutable snapshot for GET /api/state (thread-safe)."""
    with state.ui_lock:
        state.turn_seq += 1
        t = state.turn_seq
        state.last_ui = {
            "turn": t,
            "transcript": transcript or "",
            "perception": perception or "",
            "interpreter": interpreter or "",
            "focus": focus or "",
            "memory_update": memory_update or "",
            "response": response or "",
            "has_audio": bool(has_audio),
            "audio_url": "/api/audio/last.wav" if has_audio else "",
        }

    with _turn_notifier:
        _turn_notifier.notify_all()


def _json_state(state: SessionState) -> bytes:
    defaults = {
        "turn": 0,
        "transcript": "",
        "perception": "",
        "interpreter": "",
        "focus": "",
        "memory_update": "",
        "response": "",
        "has_audio": False,
        "audio_url": "",
    }
    with state.ui_lock:
        out = {**defaults, **state.last_ui}
        out["turn"] = state.turn_seq
    return json.dumps(out, ensure_ascii=False).encode("utf-8")


def make_handler(state: SessionState):
    last_wav = Path(C.LAST_TTS_WAV_PATH)

    class Handler(BaseHTTPRequestHandler):
        server_version = "AvatarV2UI/1.0"

        def log_message(self, fmt: str, *args) -> None:
            line = fmt % args if args else fmt
            # Keep terminal readable: hot paths (UI assets, polling, TTS fetch, SSE) are silent.
            # Match path with or without ?query (e.g. /api/preview/camera.jpg?t=...).
            if (
                "GET /static/" in line
                or "GET /api/state" in line
                or "GET /api/audio" in line
                or "GET /api/events" in line
                or "GET /api/preview/camera.jpg" in line
                or 'GET / HTTP/1.1"' in line
            ):
                return
            print(f"[web] {self.address_string()} {line}")

        def do_GET(self) -> None:
            from urllib.parse import unquote

            raw = unquote(self.path.split("?", 1)[0])

            if raw in ("/", ""):
                self._send_file(STATIC / "index.html", "text/html; charset=utf-8")
                return

            if raw == "/api/state":
                body = _json_state(state)
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return

            if raw == "/api/events":
                self._sse_turn_stream(state)
                return

            if raw == "/api/preview/camera.jpg":
                body = get_latest_preview_jpeg()
                if not body:
                    self.send_error(HTTPStatus.SERVICE_UNAVAILABLE)
                    return
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return

            if raw.startswith("/api/audio/last.wav"):
                if not last_wav.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                body = last_wav.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return

            if not raw.startswith("/static/"):
                self.send_error(HTTPStatus.NOT_FOUND)
                return

            rel = raw[len("/static/") :].lstrip("/")
            if not rel or ".." in rel.split("/"):
                self.send_error(HTTPStatus.NOT_FOUND)
                return

            candidate = (STATIC / rel).resolve()
            try:
                candidate.relative_to(STATIC)
            except ValueError:
                self.send_error(HTTPStatus.FORBIDDEN)
                return

            if not candidate.is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return

            ctype, _ = mimetypes.guess_type(str(candidate))
            if ctype is None:
                ctype = "application/octet-stream"
            self._send_file(candidate, ctype)

        def _send_file(self, path: Path, ctype: str) -> None:
            body = path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _sse_turn_stream(self, state: SessionState) -> None:
            """Notify clients when finalize_turn_for_ui runs (after TTS + state snapshot)."""
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()

            last_sent = 0
            try:
                with state.ui_lock:
                    t0 = state.turn_seq
                    snap = dict(state.last_ui) if state.last_ui else {}
                if t0 > 0:
                    payload = {
                        "turn": t0,
                        "has_audio": bool(snap.get("has_audio")),
                        "audio_url": snap.get("audio_url") or "",
                    }
                    self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    last_sent = t0

                while True:
                    with _turn_notifier:
                        _turn_notifier.wait(timeout=20.0)
                    with state.ui_lock:
                        t = state.turn_seq
                        snap = dict(state.last_ui) if state.last_ui else {}
                    if t > last_sent:
                        payload = {
                            "turn": t,
                            "has_audio": bool(snap.get("has_audio")),
                            "audio_url": snap.get("audio_url") or "",
                        }
                        self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                        last_sent = t
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

    return Handler


def start_web_server_thread(state: SessionState, host: str = "127.0.0.1", port: int = 8080) -> bool:
    """
    Start daemon thread. Returns True if the socket bound; False if port busy.
    """
    C.RUNTIME_DIR.mkdir(parents=True, exist_ok=True)

    handler_cls = make_handler(state)

    try:
        httpd = ThreadingHTTPServer((host, port), handler_cls)
    except OSError as e:
        print(f"[web] Could not bind {host}:{port} — {e} (continuing without web UI)")
        return False

    def run() -> None:
        httpd.serve_forever()

    t = threading.Thread(target=run, name="avatar-web", daemon=True)
    t.start()
    print(f"[web] UI at http://{host}:{port}/  (API /api/state, /api/events, audio /api/audio/last.wav)")
    return True

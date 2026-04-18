#!/usr/bin/env python3
"""
Minimal static server for the AI Avatar V2 web UI (stdlib only).

- GET /              → static/index.html
- GET /static/...    → files under static/

Run from anywhere: python scripts/serve_static.py

For full integration (interpreter API + Piper lip-sync audio), run `python main.py`
instead — it embeds the same static files plus /api/state and /api/audio/last.wav.
"""

from __future__ import annotations

import argparse
import mimetypes
from http import HTTPStatus
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parent.parent
STATIC = (ROOT / "static").resolve()


class StaticHandler(BaseHTTPRequestHandler):
    server_version = "AvatarV2Static/1.0"

    def log_message(self, fmt: str, *args) -> None:
        print(f"[{self.address_string()}] {fmt % args}")

    def do_GET(self) -> None:
        raw = unquote(self.path.split("?", 1)[0])

        if raw in ("/", ""):
            self._send_path(STATIC / "index.html")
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

        self._send_path(candidate)

    def _send_path(self, path: Path) -> None:
        ctype, _ = mimetypes.guess_type(str(path))
        if ctype is None:
            ctype = "application/octet-stream"

        body = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve static/ for AI Avatar V2 UI")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address")
    parser.add_argument("--port", type=int, default=8080, help="Port")
    args = parser.parse_args()

    if not STATIC.is_dir():
        raise SystemExit(f"Missing static directory: {STATIC}")

    httpd = ThreadingHTTPServer((args.host, args.port), StaticHandler)
    print(f"Serving AI Avatar V2 UI at http://{args.host}:{args.port}/")
    print("  / → static/index.html, /static/* → static/*")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()

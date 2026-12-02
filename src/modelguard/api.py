"""Local development HTTP server. Not authenticated and NOT for public deployment."""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .contracts import InputError, SkillInput, inspect, plan

MAX_REQUEST_BYTES = 200_000
WEB_ROOT = Path(__file__).resolve().parents[2] / "apps" / "web"


class Handler(BaseHTTPRequestHandler):
    def _reply(self, status: int, payload: dict):
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            self._reply(200, {"status": "ok", "mode": "local_preview"})
        elif self.path == "/":
            document = (WEB_ROOT / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(document)))
            self.end_headers()
            self.wfile.write(document)
        else:
            self._reply(404, {"error": "unknown_route"})

    def do_POST(self):
        if self.path not in ("/v1/skills/inspect", "/v1/compilations/plan"):
            self._reply(404, {"error": "unknown_route"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._reply(400, {"error": "invalid_content_length"})
            return
        if not 0 < length <= MAX_REQUEST_BYTES:
            self._reply(413, {"error": "invalid_payload_size"})
            return
        try:
            body = json.loads(self.rfile.read(length))
            if not isinstance(body, dict):
                raise InputError("Body must be a JSON object")
            request = SkillInput(text=body.get("text", ""),
                                 kind=body.get("kind", "skill"),
                                 method=body.get("method", "auto"))
            result = inspect(request) if self.path.endswith("/inspect") else plan(request)
        except (ValueError, TypeError) as exc:
            self._reply(400, {"error": "invalid_request", "details": str(exc)})
            return
        self._reply(200, result)


def serve(host="127.0.0.1", port=8000):
    if host not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("This unauthenticated preview is localhost-only")
    with ThreadingHTTPServer((host, port), Handler) as httpd:
        print(f"ModelGuard local preview at http://{host}:{port}", flush=True)
        httpd.serve_forever()


if __name__ == "__main__":
    serve()

"""Lightweight HTTP and SSE server for the Next Lab web demo."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from demo.service import DemoService

WEB_DIR = Path(__file__).resolve().parent / "web"

STATIC_ASSETS: dict[str, tuple[str, str]] = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/assets/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/assets/app.js": ("app.js", "application/javascript; charset=utf-8"),
}

MAX_BODY_BYTES = 64 * 1024


class DemoHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_class: type[BaseHTTPRequestHandler],
        *,
        service: DemoService,
        web_dir: Path = WEB_DIR,
    ) -> None:
        self.service = service
        self.web_dir = web_dir
        super().__init__(server_address, handler_class)


class DemoRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: DemoHTTPServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_bytes(
        self,
        status: int,
        body: bytes,
        *,
        content_type: str,
        cache_control: str = "no-store",
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache_control)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self._send_bytes(status, body, content_type="application/json; charset=utf-8")

    def _read_json_body(self) -> dict[str, Any]:
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            return {}
        try:
            length = int(raw_length)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header.") from exc
        if length < 0:
            raise ValueError("Invalid Content-Length header.")
        if length > MAX_BODY_BYTES:
            raise OverflowError("Request body is too large.")
        if length == 0:
            return {}
        raw = self.rfile.read(length)
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("Request body must be valid JSON.") from exc
        if not isinstance(parsed, dict):
            raise ValueError("Request body must be a JSON object.")
        return parsed

    def _write_sse(self, event: str, payload: dict[str, Any]) -> None:
        data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        frame = f"event: {event}\ndata: {data}\n\n".encode("utf-8")
        self.wfile.write(frame)
        self.wfile.flush()

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlsplit(self.path)
        path = parsed.path

        if path in STATIC_ASSETS:
            filename, content_type = STATIC_ASSETS[path]
            asset_path = self.server.web_dir / filename
            try:
                body = asset_path.read_bytes()
            except OSError:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Asset not found."})
                return
            self._send_bytes(
                HTTPStatus.OK,
                body,
                content_type=content_type,
                cache_control="no-cache",
            )
            return

        if path == "/api/health":
            self._send_json(HTTPStatus.OK, {"ok": True})
            return

        if path == "/api/config":
            self._send_json(HTTPStatus.OK, self.server.service.public_config())
            return

        if path == "/api/suggestions":
            query = parse_qs(parsed.query)
            kind = (query.get("kind") or ["eval"])[0]
            raw_count = (query.get("count") or ["4"])[0]
            try:
                count = int(raw_count)
                items = self.server.service.get_suggestions(kind=kind, count=count)
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            self._send_json(HTTPStatus.OK, {"items": items})
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found."})

    def do_POST(self) -> None:  # noqa: N802
        path = urlsplit(self.path).path

        if path == "/api/sessions/reset":
            try:
                payload = self._read_json_body()
            except OverflowError as exc:
                self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": str(exc)})
                return
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            session_id = payload.get("session_id")
            if session_id is not None and not isinstance(session_id, str):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "session_id must be a string."})
                return
            self._send_json(HTTPStatus.OK, self.server.service.reset_session(session_id))
            return

        if path == "/api/chat/stream":
            try:
                payload = self._read_json_body()
            except OverflowError as exc:
                self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": str(exc)})
                return
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            message = payload.get("message")
            session_id = payload.get("session_id")
            mode = payload.get("mode", "auto")
            rag_style = payload.get("rag_style", "natural")
            retrieval_mode = payload.get("retrieval_mode")
            rerank = payload.get("rerank")

            if not isinstance(message, str) or not message.strip():
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Message must not be empty."})
                return
            if session_id is not None and not isinstance(session_id, str):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "session_id must be a string."})
                return
            if not isinstance(mode, str) or not isinstance(rag_style, str):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid chat options."})
                return
            if retrieval_mode is not None and not isinstance(retrieval_mode, str):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid retrieval mode."})
                return
            if rerank is not None and not isinstance(rerank, bool):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "rerank must be a boolean."})
                return

            try:
                stream = self.server.service.stream_turn(
                    session_id,
                    message,
                    mode=mode,
                    rag_style=rag_style,
                    retrieval_mode=retrieval_mode,
                    rerank=rerank,
                )
                first_event, first_data = next(stream)
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            self.close_connection = True
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache, no-store")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Connection", "close")
            self.end_headers()

            try:
                self._write_sse(first_event, first_data)
                for event_name, event_data in stream:
                    self._write_sse(event_name, event_data)
            except (BrokenPipeError, ConnectionResetError, OSError):
                stream.close()
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found."})


def create_server(
    service: DemoService,
    *,
    host: str = "127.0.0.1",
    port: int = 7860,
    web_dir: Path = WEB_DIR,
) -> DemoHTTPServer:
    return DemoHTTPServer((host, port), DemoRequestHandler, service=service, web_dir=web_dir)

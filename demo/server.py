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
REQUEST_TIMEOUT_SECONDS = 15.0
STREAM_WRITE_TIMEOUT_SECONDS = 10.0
_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
_WILDCARD_HOSTS = {"0.0.0.0", "::", ""}


def _parse_host_header(raw_host: str | None) -> tuple[str, int | None] | None:
    if not raw_host:
        return None
    candidate = raw_host.strip()
    if not candidate or any(ch in candidate for ch in ("/", "\\", "@", " ", "\t", "\r", "\n")):
        return None
    try:
        parsed = urlsplit(f"http://{candidate}")
    except ValueError:
        return None
    if parsed.path or parsed.query or parsed.fragment or parsed.username or parsed.password:
        return None
    if not parsed.hostname:
        return None
    try:
        port = parsed.port
    except ValueError:
        return None
    return parsed.hostname.casefold(), port


def _format_authority(hostname: str, port: int | None) -> str:
    host_part = f"[{hostname}]" if ":" in hostname else hostname
    return f"{host_part}:{port}" if port is not None else host_part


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
        self.bound_host = server_address[0].strip().casefold()
        super().__init__(server_address, handler_class)

    @property
    def allowed_hosts(self) -> set[str] | None:
        if self.bound_host in _WILDCARD_HOSTS:
            return None
        if self.bound_host in _LOOPBACK_HOSTS:
            return set(_LOOPBACK_HOSTS)
        return {self.bound_host, *_LOOPBACK_HOSTS}


class DemoRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = REQUEST_TIMEOUT_SECONDS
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
        close_connection: bool = False,
    ) -> None:
        if close_connection:
            self.close_connection = True
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache_control)
        self.send_header("X-Content-Type-Options", "nosniff")
        if close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(
        self,
        status: int,
        payload: Any,
        *,
        close_connection: bool = False,
    ) -> None:
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self._send_bytes(
            status,
            body,
            content_type="application/json; charset=utf-8",
            close_connection=close_connection,
        )

    def _validate_request_origin(self) -> bool:
        host_info = _parse_host_header(self.headers.get("Host"))
        if host_info is None:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "Invalid Host header."},
                close_connection=True,
            )
            return False

        hostname, host_port = host_info
        allowed = self.server.allowed_hosts
        if allowed is not None:
            if hostname not in allowed:
                self._send_json(
                    HTTPStatus.FORBIDDEN,
                    {"error": "Host not allowed."},
                    close_connection=True,
                )
                return False
            actual_port = self.server.server_address[1]
            if host_port is not None and host_port != actual_port:
                self._send_json(
                    HTTPStatus.FORBIDDEN,
                    {"error": "Host port not allowed."},
                    close_connection=True,
                )
                return False

        origin = self.headers.get("Origin")
        if origin is not None:
            try:
                parsed_origin = urlsplit(origin.strip())
                origin_port = parsed_origin.port
            except ValueError:
                parsed_origin = None
                origin_port = None
            if (
                parsed_origin is None
                or parsed_origin.scheme not in {"http", "https"}
                or not parsed_origin.hostname
                or parsed_origin.path
                or parsed_origin.query
                or parsed_origin.fragment
            ):
                self._send_json(
                    HTTPStatus.FORBIDDEN,
                    {"error": "Cross-origin requests are not allowed."},
                    close_connection=True,
                )
                return False

            expected_port = host_port if host_port is not None else 80
            actual_origin_port = origin_port if origin_port is not None else (
                443 if parsed_origin.scheme == "https" else 80
            )
            origin_authority = _format_authority(parsed_origin.hostname.casefold(), actual_origin_port)
            host_authority = _format_authority(hostname, expected_port)
            if origin_authority != host_authority:
                self._send_json(
                    HTTPStatus.FORBIDDEN,
                    {"error": "Cross-origin requests are not allowed."},
                    close_connection=True,
                )
                return False

        return True

    def _validate_json_content_type(self) -> bool:
        raw_ct = self.headers.get("Content-Type") or ""
        media_type = raw_ct.split(";", 1)[0].strip().casefold()
        if media_type != "application/json":
            self._send_json(
                HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                {"error": "Content-Type must be application/json."},
                close_connection=True,
            )
            return False
        return True

    def _read_json_body(self) -> dict[str, Any]:
        if self.headers.get("Transfer-Encoding") is not None:
            raise NotImplementedError("Transfer-Encoding is not supported.")

        length_headers = self.headers.get_all("Content-Length") or []
        if len(length_headers) > 1:
            raise ValueError("Duplicate Content-Length headers are not allowed.")
        if not length_headers:
            return {}
        try:
            length = int(length_headers[0].strip())
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header.") from exc
        if length < 0:
            raise ValueError("Invalid Content-Length header.")
        if length > MAX_BODY_BYTES:
            raise OverflowError("Request body is too large.")
        if length == 0:
            return {}
        raw = self.rfile.read(length)
        if len(raw) != length:
            raise ValueError("Incomplete request body.")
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
        if not self._validate_request_origin():
            return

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
        if not self._validate_request_origin():
            return

        path = urlsplit(self.path).path
        if path not in {"/api/sessions/reset", "/api/chat/stream"}:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found."}, close_connection=True)
            return

        if not self._validate_json_content_type():
            return

        try:
            payload = self._read_json_body()
        except NotImplementedError as exc:
            self._send_json(HTTPStatus.NOT_IMPLEMENTED, {"error": str(exc)}, close_connection=True)
            return
        except OverflowError as exc:
            self._send_json(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                {"error": str(exc)},
                close_connection=True,
            )
            return
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)}, close_connection=True)
            return

        if path == "/api/sessions/reset":
            session_id = payload.get("session_id")
            if session_id is not None and not isinstance(session_id, str):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "session_id must be a string."})
                return
            self._send_json(HTTPStatus.OK, self.server.service.reset_session(session_id))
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
        self.connection.settimeout(STREAM_WRITE_TIMEOUT_SECONDS)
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
        except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
            pass
        finally:
            stream.close()


def create_server(
    service: DemoService,
    *,
    host: str = "127.0.0.1",
    port: int = 7860,
    web_dir: Path = WEB_DIR,
) -> DemoHTTPServer:
    return DemoHTTPServer((host, port), DemoRequestHandler, service=service, web_dir=web_dir)

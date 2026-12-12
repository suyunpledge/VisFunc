"""Newline-delimited stdio and loopback Streamable HTTP transports for screen MCP."""

from __future__ import annotations

import json
import sys
import time
from contextlib import redirect_stdout

from .action_receipts import ActionReceipts, receipt_path
from .mcp_server import McpServer, rpc_error
from .mcp_tools import PROTOCOL_VERSIONS


def json_log(path: str | None, *, max_bytes: int = 5_000_000, backups: int = 5):
    """A rotating JSON-lines writer for tool calls, or None when no path is given.

    Each line holds time, tool, window title, duration and outcome. Arguments such as typed
    text or search queries are never written.
    """
    if not path:
        return None
    import logging
    from logging.handlers import RotatingFileHandler
    from pathlib import Path

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"motionspec.agent.{path}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        handler = RotatingFileHandler(
            path, maxBytes=max_bytes, backupCount=backups, encoding="utf-8"
        )
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)

    def write(event: dict) -> None:
        stamp = time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime())
        logger.info(json.dumps({"time": stamp, **event}, ensure_ascii=False))

    return write


def run_stdio(agent, stdin=None, stdout=None, *, log_file: str | None = None) -> None:
    """Serve MCP over newline-delimited JSON-RPC on stdin/stdout until stdin closes."""
    stdin = stdin or sys.stdin.buffer
    stdout = stdout or sys.stdout.buffer
    # Third-party libraries may write diagnostics to stdout. Restore the embedding
    # application's stream on EOF, on parse errors, and on failed startup.
    with redirect_stdout(sys.stderr):
        server = McpServer(agent, receipts=ActionReceipts(receipt_path()), log=json_log(log_file))
        try:
            _serve_lines(server, stdin, stdout)
        finally:
            server.close()


def _reject_nonfinite(value):
    raise ValueError("non-finite number in JSON")


def _decode(raw):
    try:
        return json.loads(raw, parse_constant=_reject_nonfinite), None
    except (ValueError, RecursionError):
        return None, rpc_error(None, -32700, "parse error")


def _encode(message):
    # Keep ordinary UTF-8 legible, escaping any isolated UTF-16 surrogates on the wire.
    return json.dumps(message, ensure_ascii=False).encode("utf-8", "backslashreplace")


def _serve_lines(server, stdin, stdout):
    for raw in stdin:
        raw = raw.strip()
        if not raw:
            continue
        message, error = _decode(raw)
        reply = error if error else server.handle(message)
        if reply is not None:
            stdout.write(_encode(reply) + b"\n")
            stdout.flush()


MAX_REQUEST_BYTES = 1024 * 1024


def run_http(
    agent,
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    token: str = "",
    ready=None,
    workers: int = 4,
    log_file: str | None = None,
) -> None:
    """Serve MCP over Streamable HTTP (JSON responses, no server-sent events) at /mcp.

    A small pool of worker threads serves requests. Calls on the same window run one at a
    time, so they never race over its frames or watcher; calls on different windows proceed
    side by side. Only loopback browsers may call it (Origin check), and a bearer token can be
    required.
    """
    import hmac
    import threading
    import uuid
    from concurrent.futures import ThreadPoolExecutor
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from urllib.parse import urlsplit

    log = json_log(log_file)
    server_logic = McpServer(agent, receipts=ActionReceipts(receipt_path()), log=log)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def handle_one_request(self):
            # On Windows shutdown(SHUT_RD) does not unblock a pending recv. Bound
            # idle keep-alive reads rather than interrupting actions during teardown.
            if self.server.stopping.is_set():
                self.close_connection = True
                return
            self.connection.settimeout(1.5)
            super().handle_one_request()

        def parse_request(self):
            self.connection.settimeout(15)
            return super().parse_request()

        def log_message(self, fmt, *args):  # keep stdout clean; one line per request on stderr
            if sys.stderr is not None:
                sys.stderr.write("agent-mcp " + fmt % args + "\n")

        def _reply(self, status: int, body: dict | None = None, headers: dict | None = None):
            data = b"" if body is None else _encode(body)
            self.send_response(status)
            if body is not None:
                self.send_header("Content-Type", "application/json")
            for key, value in (headers or {}).items():
                self.send_header(key, value)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _refuse(self, status: int, error: str) -> bool:
            """Read the unread request body, then answer and close.

            Closing a socket with unread input makes Windows send a reset, so the client would
            see a dropped connection instead of the status code.
            """
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = 0
            if 0 < length <= MAX_REQUEST_BYTES:
                self.rfile.read(length)
            self.close_connection = True
            self._reply(status, {"error": error}, {"Connection": "close"})
            return False

        def _allowed(self) -> bool:
            origin = self.headers.get("Origin")
            try:
                path = urlsplit(self.path).path
                origin_host = urlsplit(origin).hostname if origin else None
            except ValueError:
                return self._refuse(400, "invalid path or origin")
            if origin and origin_host not in {"localhost", "127.0.0.1", "::1"}:
                return self._refuse(403, "origin not allowed")
            if token:
                given = self.headers.get("Authorization", "")
                if not hmac.compare_digest(given.encode(), f"Bearer {token}".encode()):
                    if log is not None:
                        log({"event": "unauthorized", "client": self.client_address[0]})
                    return self._refuse(401, "unauthorized")
            if path not in ("/mcp", "/mcp/"):
                return self._refuse(404, "use /mcp")
            return True

        def do_GET(self):
            if self._allowed():
                self._reply(
                    405,
                    {"error": "this server does not open event streams"},
                    {"Allow": "POST, DELETE"},
                )

        def do_DELETE(self):
            if self._allowed():
                self._reply(200)

        def do_POST(self):
            if not self._allowed():
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                return self._refuse(400, "bad length")
            if length <= 0 or length > MAX_REQUEST_BYTES:
                return self._refuse(413 if length > MAX_REQUEST_BYTES else 400, "bad length")
            message, error = _decode(self.rfile.read(length))
            if error or not isinstance(message, dict):
                self._reply(400, error or rpc_error(None, -32600, "invalid request"))
                return
            session = self.headers.get("Mcp-Session-Id")
            if session:
                try:
                    session = uuid.UUID(session).hex
                except ValueError:
                    self._reply(400, {"error": "invalid MCP session ID"})
                    return
            if (
                message.get("method") == "tools/list"
                and not session
                and server_logic.agent.allowed_windows
                and self.headers.get("MCP-Protocol-Version") not in (*PROTOCOL_VERSIONS, None)
            ):
                self._reply(400, {"error": "initialize to negotiate a supported MCP version"})
                return
            if self.server.stopping.is_set():
                self._reply(503, {"error": "server stopping"})
                return
            reply = server_logic.handle(
                message, session=session, operation_id=self.headers.get("Idempotency-Key")
            )
            if reply is None:
                self._reply(202)
                return
            headers = {}
            if message.get("method") == "initialize" and "result" in reply:
                headers["Mcp-Session-Id"] = uuid.uuid4().hex
            self._reply(200, reply, headers)

    class PoolServer(HTTPServer):
        def __init__(self, address, handler):
            super().__init__(address, handler)
            self.pool = ThreadPoolExecutor(max(1, workers), thread_name_prefix="agent-mcp")
            self.stopping = threading.Event()

        def process_request(self, request, client_address):
            self.pool.submit(self._work, request, client_address)

        def _work(self, request, client_address):
            try:
                self.finish_request(request, client_address)
            except Exception:  # noqa: BLE001 - report like the base server, keep serving
                self.handle_error(request, client_address)
            finally:
                self.shutdown_request(request)

        def server_close(self):
            self.stopping.set()
            super().server_close()
            # Queued sockets also pass through shutdown_request without dispatch.
            self.pool.shutdown(wait=True)

    httpd = None
    try:
        httpd = PoolServer((host, port), Handler)
        if ready is not None:
            ready(httpd)
        if sys.stderr is not None:
            sys.stderr.write(f"agent-mcp listening on http://{host}:{httpd.server_port}/mcp\n")
        if log is not None:
            log(
                {
                    "event": "start",
                    "port": httpd.server_port,
                    "workers": workers,
                    "actions": bool(server_logic.agent.allowed_windows),
                    "token": bool(token),
                }
            )
        httpd.serve_forever()
    finally:
        try:
            if httpd is not None:
                httpd.server_close()
        finally:
            server_logic.close()
        if log is not None:
            log({"event": "stop"})

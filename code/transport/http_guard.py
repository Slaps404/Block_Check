"""Shared request checks for the receiver, the kiosk and the light service.

All three listen on loopback only; other devices reach them through SSH. That
leaves two ways in: a web page open in a browser on the same machine, and a
malformed or oversized request. This module refuses both before a route runs.
"""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import re

MAX_IMAGE_BYTES = 128 * 1024 * 1024
MAX_DATA_BYTES = 4 * 1024 * 1024
MAX_COMMAND_BYTES = 64 * 1024

BIND_HOSTS = frozenset({"127.0.0.1", "localhost"})
_SERVED_NAMES = BIND_HOSTS | {"[::1]"}
_HOST = re.compile(r"(\[[0-9A-Fa-f:.]+\]|[A-Za-z0-9.-]+)(?::[0-9]{1,5})?")
_DEFAULT_POLICY = "default-src 'none'; frame-ancestors 'none'"


def is_loopback(host: str) -> bool:
    return host in BIND_HOSTS


class RequestRefused(Exception):
    """Ends a request with `status`.

    Not a ValueError or OSError, so a route's own error mapping cannot turn a
    retryable refusal into a permanent 400.
    """

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class GuardedServer(ThreadingHTTPServer):
    # Windows address reuse would let a second process share a live port.
    allow_reuse_address = os.name != "nt"
    allow_reuse_port = False

    def __init__(self, address, handler):
        if not is_loopback(address[0]):
            raise ValueError(f"refusing to listen on {address[0]!r}: loopback only")
        super().__init__(address, handler)


class GuardedHandler(BaseHTTPRequestHandler):
    """Machine-to-machine by default. The kiosk sets `serves_browser`."""

    timeout = 30  # seconds one read or write may stall
    serves_browser = False
    page_paths: tuple[str, ...] = ()  # other sites may link to these, nothing else
    content_policy = _DEFAULT_POLICY

    def version_string(self) -> str:
        return "LJI"

    def handle_one_request(self) -> None:
        try:
            super().handle_one_request()
        except RequestRefused as exc:
            self._refuse(exc)

    def parse_request(self) -> bool:
        if not super().parse_request():
            return False
        try:
            self._check_framing()
            self._check_browser()
        except RequestRefused as exc:
            self._refuse(exc)
            return False
        return True

    def _refuse(self, exc: RequestRefused) -> None:
        self.close_connection = True
        body = json.dumps({"error": str(exc)}).encode("utf-8")
        self.send_response(exc.status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _check_framing(self) -> None:
        hosts = self.headers.get_all("Host", [])
        match = _HOST.fullmatch(hosts[0].strip()) if len(hosts) == 1 else None
        # Checking the name stops DNS rebinding, where a website points its own
        # domain at 127.0.0.1 to look like the same origin.
        if match is None or match[1].lower() not in _SERVED_NAMES:
            raise RequestRefused(400, "unexpected Host header")
        if "Transfer-Encoding" in self.headers:
            raise RequestRefused(400, "Transfer-Encoding is not supported")
        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) > 1 or not all(re.fullmatch(r"[0-9]{1,18}", n) for n in lengths):
            raise RequestRefused(400, "invalid Content-Length")

    def _check_browser(self) -> None:
        origin = self.headers.get("Origin")
        site = self.headers.get("Sec-Fetch-Site")
        if not self.serves_browser:
            if origin is not None or site is not None:
                raise RequestRefused(403, "browser requests are not accepted")
            return
        page_load = (
            self.command == "GET"
            and self.path in self.page_paths
            and self.headers.get("Sec-Fetch-Mode") == "navigate"
            and self.headers.get("Sec-Fetch-Dest") == "document"
        )
        if origin is not None and origin != f"http://{self.headers['Host'].strip()}":
            raise RequestRefused(403, "request came from another site")
        if site not in (None, "same-origin", "none") and not page_load:
            raise RequestRefused(403, "request came from another site")

    def read_body(self, limit: int) -> bytes:
        """The whole declared body, or a refusal. Never a partial body."""
        size = int(self.headers.get("Content-Length", "0"))
        if size > limit:
            raise RequestRefused(413, f"body is larger than {limit} bytes")
        try:
            body = self.rfile.read(size)
        except OSError:
            body = b""
        if len(body) != size:
            raise RequestRefused(408, "body ended early")
        return body

    def end_headers(self) -> None:
        for name, value in (
            ("X-Content-Type-Options", "nosniff"),
            ("X-Frame-Options", "DENY"),
            ("Referrer-Policy", "no-referrer"),
            ("Cross-Origin-Resource-Policy", "same-origin"),
            ("Cache-Control", "no-store"),
            ("Content-Security-Policy", self.content_policy),
        ):
            self.send_header(name, value)
        super().end_headers()

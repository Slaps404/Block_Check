"""Pi client for session commands, snapshots and binary transfers."""
from __future__ import annotations

import json
import hashlib
import uuid
from datetime import datetime
from pathlib import Path
from time import sleep
from typing import Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import transport.wire as store_wire
from transport.rpc_table import PROXY_OPS, RPC_TABLE_BY_NAME, invoke_proxy
from slide.qr import SlideQRResult
from session.workflow_types import (
    RecaptureOutcome,
    SessionIdentity,
    SessionSummary,
    WorkflowSnapshot,
)


class StoreError(ValueError):
    """The server rejected the request itself (HTTP 400). Do not retry."""


class TransportError(RuntimeError):
    """The request did not get a clean answer (connection failure or HTTP 500).

    Safe -- and expected -- to retry with the SAME request_id.
    """


def _error_message(body: bytes) -> str:
    try:
        payload = json.loads(body.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return body.decode("utf-8", errors="replace")
    if isinstance(payload, dict) and "error" in payload:
        return str(payload["error"])
    return body.decode("utf-8", errors="replace")


class UrlTransport:
    """Default transport: real HTTP via ``urllib``.

    Kept as a small, replaceable seam (like ``HttpCaptureClient`` already is)
    so tests can wrap or fake it -- e.g. to drop a response after the real
    server has already durably applied the mutation, or to count/deny calls.
    """

    def __init__(self, timeout: float = 10):
        self.timeout = timeout

    def post(self, url: str, payload: bytes) -> bytes:
        request = Request(
            url, data=payload, method="POST",
            headers={"Content-Type": "application/json"},
        )
        return self._send(request)

    def post_binary(self, url: str, payload: bytes) -> bytes:
        request = Request(
            url, data=payload, method="POST",
            headers={"Content-Type": "application/octet-stream"},
        )
        return self._send(request)

    def get(self, url: str) -> bytes:
        return self._send(Request(url))

    def _send(self, request: Request) -> bytes:
        try:
            with urlopen(request, timeout=self.timeout) as response:
                return response.read()
        except HTTPError as exc:
            message = _error_message(exc.read())
            if exc.code == 400:
                raise StoreError(message) from exc
            raise TransportError(f"HTTP {exc.code}: {message}") from exc
        except (URLError, OSError, TimeoutError) as exc:
            raise TransportError(str(exc)) from exc


class RemoteProcessingStore:
    """Retry transport failures with the same request ID for ledger replay."""

    # start_session and wait_for_jobs ignore the session number in the URL.
    _PLACEHOLDER_SESSION = 0

    def __init__(
        self,
        base_url: str,
        *,
        timeout: float = 10,
        max_attempts: int = 3,
        backoff: float = 0.05,
        transport: "UrlTransport | object | None" = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_attempts = max_attempts
        self.backoff = backoff
        self._transport = transport if transport is not None else UrlTransport(timeout)

    def _request(self, send, decode, invalid_message="HTTP 200 response was not valid UTF-8 JSON",
                 *, optional=False):
        """Decode inside the retry loop. A truncated success body is retryable."""
        attempt = 0
        while True:
            attempt += 1
            try:
                body = send()
                try:
                    return decode(body)
                except (ValueError, TypeError, KeyError) as exc:
                    raise TransportError(invalid_message) from exc
            except TransportError as exc:
                if optional and str(exc).startswith("HTTP 404:"):
                    return None
                if attempt >= self.max_attempts:
                    raise
                if self.backoff:
                    sleep(self.backoff)

    def _rpc(
        self,
        session_number: int,
        method: str,
        args: Sequence[object],
        *,
        request_id: str | None = None,
    ):
        stable_request_id = request_id if request_id is not None else uuid.uuid4().hex
        payload = json.dumps({
            "method": method,
            "args": list(args),
            "request_id": stable_request_id,
        }).encode("utf-8")
        url = f"{self.base_url}/sessions/{session_number}/rpc"
        decode = RPC_TABLE_BY_NAME[method].decode_result
        return self._request(
            lambda: self._transport.post(url, payload),
            lambda body: decode(body.decode("utf-8")),
        )

    def resume_session(self, session_number: int | None = None) -> SessionIdentity:
        if session_number is None:
            raise ValueError(
                "RemoteProcessingStore.resume_session requires an explicit "
                "session_number: the /rpc route binds the session from the "
                "URL path, so there is no way to ask the server to resume "
                "'whatever the latest session is' over the wire."
            )
        return self._rpc(session_number, "resume_session", [])

    # ------------------------------------------------------------------
    # slides / claims
    # ------------------------------------------------------------------

    def _post_framed_upload(self, url, metadata, image, decode, invalid_message):
        payload = json.dumps(metadata).encode("utf-8")
        framed = len(payload).to_bytes(8, "big") + payload + image
        post = getattr(self._transport, "post_binary", None)
        if post is None:
            raise TransportError("transport does not support binary slide upload")
        return self._request(lambda: post(url, framed), decode, invalid_message)

    def record_slide_capture(
        self,
        session_number: int,
        source: str | Path,
        *,
        captured_at: datetime,
        result: SlideQRResult,
        duration_ms: float,
        request_id: str | None = None,
        priority: int | None = None,
        profile: bool = False,
    ) -> str:
        stable_request_id = request_id if request_id is not None else uuid.uuid4().hex
        image = Path(source).read_bytes()
        metadata = {
            "captured_at": store_wire.encode(captured_at),
            "result": store_wire.encode(result),
            "duration_ms": duration_ms,
            "request_id": stable_request_id,
            # #256: thread the durable Hybrid scheduling-order key (#255)
            # across the wire. `None` (every ordinary caller today) is
            # dropped by `_dispatch_slide_upload`'s `metadata.get("priority")`
            # read, preserving today's ordinary-FIFO behavior unchanged.
            "priority": priority,
            # #258: thread the `--profile` gate across the wire, mirroring
            # `priority` immediately above. `False` (the default, every
            # pre-#258 caller) preserves today's unprofiled behavior
            # unchanged.
            "profile": profile,
            "source_token": hashlib.sha256(image).hexdigest(),
        }
        return self._post_framed_upload(
            f"{self.base_url}/sessions/{session_number}/slides",
            metadata,
            image,
            lambda body: json.loads(body.decode("utf-8")),
            "HTTP 200 response was not valid UTF-8 JSON",
        )

    def recapture_hybrid_slide(
        self,
        session_number: int,
        superseded_capture_id: str,
        source: str | Path,
        *,
        captured_at: datetime,
        result: SlideQRResult,
        duration_ms: float,
        request_id: str | None = None,
        source_token: str | None = None,
    ) -> RecaptureOutcome:
        """#256: binary-upload counterpart of `record_slide_capture` for an
        accepted recapture -- same framed-metadata-plus-PNG-bytes shape, but
        posted to the dedicated `/recapture-slide` route (never `/slides`,
        so the two response shapes -- a bare capture-id string here vs. a
        `RecaptureOutcome` envelope -- can never be confused) and decoded as
        a `RecaptureOutcome` instead of a bare capture id.
        """
        stable_request_id = request_id if request_id is not None else uuid.uuid4().hex
        image = Path(source).read_bytes()
        metadata = {
            "superseded_capture_id": superseded_capture_id,
            "captured_at": store_wire.encode(captured_at),
            "result": store_wire.encode(result),
            "duration_ms": duration_ms,
            "request_id": stable_request_id,
            "source_token": source_token or hashlib.sha256(image).hexdigest(),
        }
        return self._post_framed_upload(
            f"{self.base_url}/sessions/{session_number}/recapture-slide",
            metadata,
            image,
            lambda body: store_wire.loads_as(RecaptureOutcome, body.decode("utf-8")),
            "HTTP 200 response was not a valid RecaptureOutcome",
        )

    # ------------------------------------------------------------------
    # summary / snapshot
    # ------------------------------------------------------------------

    def summarize(self, session: SessionIdentity) -> SessionSummary:
        return self._rpc(session.number, "summarize", [])

    def snapshot(self, session: SessionIdentity) -> WorkflowSnapshot:
        return self._request(
            lambda: self._transport.get(f"{self.base_url}/sessions/{session.number}/status"),
            lambda body: store_wire.loads_as(WorkflowSnapshot, body.decode("utf-8")),
        )

    def results_evidence_bytes(
        self, session_number: int, artifact_path: str | Path
    ) -> bytes | None:
        """Fetch a session-scoped evidence JPEG from the processing computer.

        Hand-written: this speaks the dedicated binary `/evidence` route, not
        the plain-JSON `/rpc` envelope the table synthesizes.
        """
        from urllib.parse import urlencode

        query = urlencode({"path": str(artifact_path)})
        url = f"{self.base_url}/sessions/{session_number}/evidence?{query}"
        return self._request(lambda: self._transport.get(url), bytes, optional=True)

    def __getattr__(self, name: str):
        op = PROXY_OPS.get(name)
        if op is None:
            raise AttributeError(
                f"{type(self).__name__!r} object has no attribute {name!r}"
            )

        def _call(*args: object, request_id: str | None = None, **kwargs: object):
            return invoke_proxy(self, op, args, kwargs, request_id)

        _call.__name__ = name
        _call.__qualname__ = f"{type(self).__name__}.{name}"
        return _call

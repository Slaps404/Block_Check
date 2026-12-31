"""Tiny HTTP light switch for the slide Pi when the PC captures slides."""
from __future__ import annotations

import json
import threading
import time

from transport.http_guard import MAX_COMMAND_BYTES, GuardedHandler, GuardedServer

LIGHT_SERVICE_PORT = 8090
LIGHT_SAFETY_TIMEOUT_S = 30.0


class LightService:
    """Light on/off with an auto-off deadline that each /on refreshes."""

    def __init__(self, light, *, safety_timeout_s=LIGHT_SAFETY_TIMEOUT_S, clock=time.monotonic):
        self._light = light
        self._timeout = safety_timeout_s
        self._clock = clock
        self._lock = threading.Lock()
        self._brightness = 0.0
        self._deadline: float | None = None

    def state(self) -> dict:
        return {"on": self._brightness > 0.0, "brightness": self._brightness,
                "timeout_s": self._timeout}

    def on(self, brightness: float = 1.0) -> dict:
        if not 0.0 < brightness <= 1.0:
            raise ValueError("brightness must be within (0, 1]")
        with self._lock:
            # Rewriting the PWM restarts it, which can blink the light on every refresh.
            if brightness != self._brightness:
                self._light.set_brightness(brightness)
                self._brightness = brightness
            self._deadline = self._clock() + self._timeout
            return self.state()

    def _off_locked(self) -> None:
        self._light.off()
        self._brightness, self._deadline = 0.0, None

    def off(self) -> dict:
        with self._lock:
            self._off_locked()
            return self.state()

    def expire(self) -> bool:
        """Turn the light off if no client refreshed it in time."""
        with self._lock:
            due = self._deadline is not None and self._clock() >= self._deadline
            if due:  # still locked, so a refresh cannot land in between
                self._off_locked()
        return due

    def close(self) -> None:
        try:
            self.off()
        finally:
            self._light.close()


def _handler(service: LightService):
    class Handler(GuardedHandler):
        def _reply(self, code: int, body: dict) -> None:
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/state":
                self._reply(200, service.state())
            else:
                self._reply(404, {"error": f"unknown path {self.path}"})

        def do_POST(self):
            raw = self.read_body(MAX_COMMAND_BYTES)
            try:
                body = json.loads(raw) if raw else {}
                if self.path == "/on":
                    self._reply(200, service.on(float(body.get("brightness", 1.0))))
                elif self.path == "/off":
                    self._reply(200, service.off())
                else:
                    self._reply(404, {"error": f"unknown path {self.path}"})
            except (ValueError, TypeError, AttributeError) as exc:
                self._reply(400, {"error": str(exc)})

        def log_message(self, *_args):
            pass  # one line per capture would flood the console

    return Handler


def serve_light(service: LightService, host: str, port: int = LIGHT_SERVICE_PORT,
                *, expiry_interval_s: float = 0.5) -> GuardedServer:
    """Start the HTTP server and the auto-off watcher on daemon threads."""
    httpd = GuardedServer((host, port), _handler(service))
    threading.Thread(target=httpd.serve_forever, name="light-service", daemon=True).start()
    stop = threading.Event()

    def watch():
        while not stop.wait(expiry_interval_s):
            service.expire()

    threading.Thread(target=watch, name="light-expiry", daemon=True).start()
    original_shutdown = httpd.shutdown

    def shutdown():
        stop.set()
        original_shutdown()

    httpd.shutdown = shutdown
    return httpd

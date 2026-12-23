"""Backlight-shaped adapter that switches the slide Pi's light over HTTP."""
from __future__ import annotations

import json
import sys
import threading
import urllib.error
import urllib.request

LIGHT_HEARTBEAT_S = 5.0
LIGHT_REQUEST_TIMEOUT_S = 2.0


class RemoteLight:
    """Same surface as GpiozeroPwmOutput; a heartbeat refreshes the service's auto-off."""

    description = "remote slide light"
    pin = None

    def __init__(self, url: str, *, heartbeat_s: float = LIGHT_HEARTBEAT_S,
                 timeout_s: float = LIGHT_REQUEST_TIMEOUT_S):
        self.url = url.rstrip("/")
        self._timeout = timeout_s
        self._lock = threading.Lock()
        self._brightness = 0.0
        state = self._request("GET", "/state")  # fail fast if the Pi is unreachable
        self._brightness = float(state["brightness"]) if state.get("on") else 0.0
        self._stop = threading.Event()
        self._heartbeat_s = heartbeat_s
        self._thread = threading.Thread(target=self._beat, name="remote-light", daemon=True)
        self._thread.start()

    def _request(self, method: str, path: str, body: dict | None = None) -> dict:
        data = None if body is None else json.dumps(body).encode()
        if method == "POST" and data is None:
            data = b""
        request = urllib.request.Request(
            f"{self.url}{path}", data=data, method=method,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as response:
                return json.loads(response.read())
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise OSError(f"light service at {self.url} failed: {exc}") from exc

    @property
    def brightness(self) -> float:
        return self._brightness

    @property
    def is_on(self) -> bool:
        return self._brightness > 0.0

    def set_brightness(self, value: float) -> None:
        if not 0.0 <= value <= 1.0:
            raise ValueError("PWM brightness must be within 0..1")
        if value == 0.0:
            self.off()
            return
        with self._lock:
            self._request("POST", "/on", {"brightness": value})
            self._brightness = value

    def on(self) -> None:
        self.set_brightness(self._brightness if self._brightness > 0.0 else 1.0)

    def off(self) -> None:
        with self._lock:
            self._request("POST", "/off")
            self._brightness = 0.0

    def heartbeat(self) -> None:
        """Re-send /on while lit so the Pi's safety timeout never fires mid-session."""
        with self._lock:
            if self._brightness > 0.0:
                self._request("POST", "/on", {"brightness": self._brightness})

    def _beat(self) -> None:
        while not self._stop.wait(self._heartbeat_s):
            try:
                self.heartbeat()
            except OSError as exc:
                print(f"Remote light heartbeat failed: {exc}", file=sys.stderr)

    def close(self) -> None:
        self._stop.set()
        self.off()

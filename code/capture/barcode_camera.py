"""Block barcode camera: read the block's Data Matrix and feed the scan seam."""
from __future__ import annotations

import functools
import re
import sys
import threading
from typing import Callable

import cv2
import numpy as np

BLOCK_ID_RE = re.compile(r"^\d{8}$")
BARCODE_FRAME_SIZE = (2028, 1520)
BARCODE_USB_SIZE = (1920, 1080)
BARCODE_POLL_INTERVAL_S = 0.25
BARCODE_ERROR_PAUSE_S = 1.0


def parse_barcode_camera(spec: str) -> tuple[str, int | None]:
    """'none' | 'pi:N' | 'usb' | 'usb:N' -> (kind, index)."""
    kind, _, index = spec.partition(":")
    if kind == "none" and not index:
        return "none", None
    if kind == "usb" and not index:
        return "usb", None
    if kind in ("pi", "usb") and index.isdigit():
        return kind, int(index)
    raise ValueError(f"--barcode-camera must be none, pi:N, usb or usb:N (got {spec!r})")


@functools.lru_cache(maxsize=1)
def _decoder():
    from slide.qr import ZxingSlideCodeDecoder

    return ZxingSlideCodeDecoder(try_rotate=True, try_downscale=True, try_invert=True)


def decode_block_id(image: np.ndarray) -> str | None:
    """Bare 8-digit block id from a Data Matrix/QR in the frame, else None."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    for candidate in _decoder().decode(np.ascontiguousarray(gray), "barcode_camera"):
        payload = candidate.payload.strip()
        if BLOCK_ID_RE.match(payload):
            return payload
    return None


class BarcodeDebouncer:
    """Fire an id after 2 matching reads in a row; once per id until it changes or rearms."""

    def __init__(self, required: int = 2):
        self._required = required
        self._last: str | None = None
        self._streak = 0
        self._fired: str | None = None

    def observe(self, block_id: str | None) -> str | None:
        if block_id != self._last:
            self._last, self._streak = block_id, 0
            if block_id != self._fired:
                self._fired = None
        if block_id is None:
            return None
        self._streak += 1
        if self._streak >= self._required and block_id != self._fired:
            self._fired = block_id
            return block_id
        return None

    def rearm(self) -> None:
        self._last, self._streak, self._fired = None, 0, None


class BarcodeWatcher:
    """Poll the barcode camera while the runtime waits for a scan."""

    def __init__(
        self,
        *,
        camera,
        ready: Callable[[], bool],
        submit: Callable[[str], object],
        decode: Callable[[np.ndarray], str | None] = decode_block_id,
        interval_s: float = BARCODE_POLL_INTERVAL_S,
        error_pause_s: float = BARCODE_ERROR_PAUSE_S,
    ):
        self._camera = camera
        self._ready = ready
        self._submit = submit
        self._decode = decode
        self._interval = interval_s
        self._error_pause = error_pause_s
        self._debouncer = BarcodeDebouncer()
        self._was_ready = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def step(self) -> None:
        if not self._ready():
            self._was_ready = False
            return
        if not self._was_ready:
            self._debouncer.rearm()  # a capture finished since the last scan
            self._was_ready = True
        try:
            block_id = self._decode(self._camera.frame())
        except Exception as exc:
            print(f"Barcode camera error: {exc}", file=sys.stderr)
            self._stop.wait(self._error_pause)
            return
        fired = self._debouncer.observe(block_id)
        if fired is None:
            return
        try:
            self._submit(fired)
            print(f"Barcode camera scanned block {fired}")
        except Exception as exc:
            print(f"Barcode camera scan of {fired} rejected: {exc}", file=sys.stderr)

    def _run(self) -> None:
        while not self._stop.is_set():
            self.step()
            self._stop.wait(self._interval)

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="barcode-camera", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)


class PiBarcodeCamera:
    """Auto-exposure Picamera2 stream for the barcode camera; runs in its own worker."""

    def __init__(self, camera_num: int):
        from picamera2 import Picamera2  # Pi-only dependency
        from picamera2_adapter import resolve_pi_camera_num

        index = resolve_pi_camera_num(camera_num, Picamera2.global_camera_info())
        self._camera = Picamera2(index)
        self._started = False
        self.block_presence_noise_floor = 8.0

    def start_preview(self, *, settings=None, size=BARCODE_FRAME_SIZE, fps=10.0):
        if self._started:
            self._camera.stop()
        config = self._camera.create_preview_configuration(
            main={"size": tuple(size), "format": "RGB888"},
            controls={"FrameRate": fps, "AeEnable": True},
            buffer_count=2,
        )
        self._camera.configure(config)
        self._camera.start()
        self._started = True

    def preview_frame(self):
        return self._camera.capture_array("main")

    def recovery_state(self):
        return None

    def restore_recovery_state(self, _state):
        pass

    def close(self):
        if self._started:
            self._camera.stop()
        self._camera.close()


def _open_pi_barcode_camera(camera_num: int) -> PiBarcodeCamera:
    return PiBarcodeCamera(camera_num)


class _FrameCamera:
    """Adapter exposing frame() over any start_preview/preview_frame camera."""

    def __init__(self, camera, size):
        self._camera = camera
        self._camera.start_preview(settings=None, size=size, fps=10.0)

    def frame(self) -> np.ndarray:
        return self._camera.preview_frame()

    def close(self) -> None:
        self._camera.close()


def open_barcode_camera(spec: str):
    """Open the barcode camera named by --barcode-camera, or None for 'none'."""
    kind, index = parse_barcode_camera(spec)
    if kind == "none":
        return None
    if kind == "pi":
        from camera_process import ProcessCameraAdapter

        # Own worker process so it never shares libcamera state with the block camera.
        camera = ProcessCameraAdapter(
            camera_factory=functools.partial(_open_pi_barcode_camera, index)
        )
        return _FrameCamera(camera, BARCODE_FRAME_SIZE)
    from usb_camera import UsbSlideCamera

    camera = UsbSlideCamera(index, size=BARCODE_USB_SIZE)
    return _FrameCamera(camera, BARCODE_USB_SIZE)

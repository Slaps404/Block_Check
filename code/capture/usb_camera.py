"""USB webcam (e.g. Logitech C920) for slides, Pi camera for blocks."""
from __future__ import annotations

import functools
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

import constants
from camera_calibration import (
    ActivatedCameraMode,
    CalibrationQuality,
    CameraCalibrationError,
    LockedCameraControls,
    PhaseCameraCalibration,
)
from capture_runtime import PREVIEW_SIZE, CameraSettings, camera_settings_for
from constants import CALIBRATION_MIN_BACKGROUND_LUMA
from webcam_lock import apply_lock, correct_color, load_lock, set_auto_exposure

DEFAULT_USB_SLIDE_SIZE = (1920, 1080)
STILL_FLUSH_FRAMES = 4  # drop frames buffered before the backlight settled
BASELINE_FRAMES = 10
BLACK_FRAME_RETRIES = 3  # the C920 sometimes sends a black frame mid-stream


def apply_usb_slide_size(size: tuple[int, int], *, blocks: bool = False) -> None:
    """Make still validation expect the webcam's native size."""
    constants.CAPTURE_DIMENSIONS["slide"] = tuple(size)
    if blocks:
        constants.CAPTURE_DIMENSIONS["block"] = tuple(size)


V4L2_SYSFS = Path("/sys/class/video4linux")


def _is_webcam_capture_node(node: Path) -> bool:
    try:
        uevent = (node / "device" / "uevent").read_text()
        index = int((node / "index").read_text().strip())
    except (OSError, ValueError):
        return False
    return "DRIVER=uvcvideo" in uevent.splitlines() and index == 0


def find_usb_camera(sysfs_root: Path = V4L2_SYSFS) -> int:
    """Lowest /dev/videoN that is a USB webcam's image node."""
    found = sorted(
        int(node.name[len("video"):])
        for node in sysfs_root.glob("video*")
        if node.name[len("video"):].isdigit() and _is_webcam_capture_node(node)
    )
    if not found:
        raise OSError("no USB webcam found (no uvcvideo capture node)")
    return found[0]


PI_CAMERA_DRIVERS = ("unicam", "rp1-cfe")


def pi_camera_present(sysfs_root: Path = V4L2_SYSFS) -> bool:
    for node in sysfs_root.glob("video*"):
        try:
            uevent = (node / "device" / "uevent").read_text().splitlines()
        except OSError:
            continue
        if any(f"DRIVER={driver}" in uevent for driver in PI_CAMERA_DRIVERS):
            return True
    return False


def usb_camera_present(sysfs_root: Path = V4L2_SYSFS) -> bool:
    try:
        find_usb_camera(sysfs_root)
    except OSError:
        return False
    return True


def choose_cameras(slide: str, block: str, sysfs_root: Path = V4L2_SYSFS) -> tuple[str, str]:
    """Resolve "auto" to whatever is plugged in: (slide, block)."""
    pi, usb = pi_camera_present(sysfs_root), usb_camera_present(sysfs_root)
    if block == "auto":
        block = "usb" if usb and not pi else "pi"
    if slide == "auto":
        slide = "usb" if usb else "pi"
    if block == "usb":
        slide = "usb"  # one webcam serves both roles
    return slide, block


def resolve_usb_index(index: int | None, sysfs_root: Path = V4L2_SYSFS) -> int:
    """Auto-detect, or refuse a non-webcam node: opening the Pi camera's
    unicam node as a webcam breaks the Pi camera stream."""
    if index is None:
        return find_usb_camera(sysfs_root)
    if not _is_webcam_capture_node(sysfs_root / f"video{index}"):
        raise OSError(f"/dev/video{index} is not a USB webcam capture node")
    return index


WINDOWS_RESET_TASK = "LJI Reset Webcam"  # from tools\install_webcam_reset.ps1
RESET_WAIT_S = 6.0


def reset_webcam() -> bool:
    """Restart a frozen webcam like a replug (Windows, if the reset task is installed)."""
    if sys.platform != "win32":
        return False
    result = subprocess.run(["schtasks", "/run", "/tn", WINDOWS_RESET_TASK],
                            capture_output=True, text=True)
    if result.returncode != 0:
        return False
    time.sleep(RESET_WAIT_S)
    return True


HEALTH_WAIT_S = 2.5  # the C920 can send black frames for a while after opening
REOPEN_WAIT_S = 1.5


def _healthy(capture, wait_s: float | None = None) -> bool:
    """True once a real (non-black) frame arrives in time."""
    deadline = time.monotonic() + (HEALTH_WAIT_S if wait_s is None else wait_s)
    while True:
        ok, frame = capture.read()
        if ok and frame is not None and frame.mean() > 1.0:
            return True
        if time.monotonic() >= deadline:
            return False
        if not ok:
            time.sleep(0.05)


def _only_dark(capture) -> bool:
    """True when a black view is just the saved short exposure with the light off."""
    lock = load_lock()
    if lock is None:
        return False
    set_auto_exposure(capture)
    alive = _healthy(capture)
    apply_lock(capture, lock)
    return alive


def _open_cv2(index: int | None, size: tuple[int, int]):
    """Open the webcam; on Windows retry, then restart a frozen C920 once."""
    if sys.platform != "win32":
        return _open_cv2_once(index, size)
    problem = ""
    for attempt in range(2):
        if attempt:
            time.sleep(REOPEN_WAIT_S)
        try:
            capture = _open_cv2_once(index, size)
        except OSError:
            problem = ("will not open. Close Logi Tune, Camera, Teams and other BlockCheck "
                       "windows, and check the camera number")
            continue
        if _healthy(capture) or (not attempt and _only_dark(capture)):
            return capture
        capture.release()
        problem = "opens but sends no picture"
    if not reset_webcam():
        raise OSError(f"USB camera {index} {problem}. If that does not help, replug it, or run "
                      "tools\\install_webcam_reset.ps1 once so it restarts itself")
    return _open_cv2_once(index, size)


def _open_cv2_once(index: int | None, size: tuple[int, int]):
    if sys.platform.startswith("linux"):
        index = resolve_usb_index(index)
        backend = cv2.CAP_V4L2
    elif sys.platform == "win32":
        backend = cv2.CAP_DSHOW
    else:
        backend = cv2.CAP_ANY
    if index is None:
        index = 0
    capture = cv2.VideoCapture(index, backend)
    if not capture.isOpened():
        raise OSError(f"cannot open USB camera {index}")
    capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
    if backend == cv2.CAP_V4L2:
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # DSHOW: black frames, then a frozen C920
    lock = load_lock()
    if lock is not None:  # fixed focus/exposure/white balance from tools\webcam_focus
        apply_lock(capture, lock)
    return capture


class UsbSlideCamera:
    """Slide-role camera on OpenCV; fixed settings if a webcam lock exists, else auto."""

    def __init__(
        self, index: int | None = None, size=DEFAULT_USB_SLIDE_SIZE, *, capture_factory=None,
    ):
        self._index = index
        self._size = tuple(size)
        self._open = capture_factory or _open_cv2
        self._capture = None
        self._bgr_gains = (1.0, 1.0, 1.0)
        self._black_frames = 0
        self._lock = threading.RLock()
        self._preview_size = PREVIEW_SIZE
        self._active_mode: str | None = None
        self.led_only_blocks = False
        self.role_settings: dict[str, CameraSettings] = {}
        self.block_presence_noise_floor = 8.0

    def _device(self):
        if self._capture is None:
            self._capture = self._open(self._index, self._size)
            lock = load_lock() if self._open is _open_cv2 else None
            if lock is not None:
                self._bgr_gains = lock.bgr_gains
        return self._capture

    def _read_skipping_black(self):
        """A frame, skipping short black dropouts. A light that is off stays black."""
        device = self._device()
        for attempt in range(BLACK_FRAME_RETRIES + 1):
            ok, frame = device.read()
            if not ok or frame is None or frame[::16, ::16].mean() > 1.0:
                break
        else:
            return ok, frame
        if attempt:
            self._black_frames += attempt
            print(f"Webcam sent a black frame; skipped ({self._black_frames} so far)", flush=True)
        return ok, frame

    def _read(self) -> np.ndarray:
        ok, frame = self._read_skipping_black()
        if not ok or frame is None:
            raise OSError(f"USB camera {self._index} returned no frame")
        height, width = frame.shape[:2]
        if (width, height) != self._size:
            raise OSError(
                f"USB camera {self._index} gave {width}x{height}, "
                f"expected {self._size[0]}x{self._size[1]}"
            )
        return correct_color(frame, self._bgr_gains)

    def start_preview(self, *, settings, size, fps):
        with self._lock:
            self._preview_size = tuple(size)
            self._device()

    def preview_frame(self):
        with self._lock:
            return cv2.resize(self._read(), self._preview_size, interpolation=cv2.INTER_AREA)

    def set_preview_exposure(self, exposure_us: int) -> None:
        """No-op: the webcam keeps its own auto exposure."""

    def set_preview_settings(self, settings: CameraSettings) -> None:
        """No-op: the webcam keeps its own auto exposure and white balance."""

    def capture_still(self, path: Path, *, settings, size):
        with self._lock:
            device = self._device()
            for _ in range(STILL_FLUSH_FRAMES):
                device.grab()
            if not cv2.imwrite(str(path), self._read()):
                raise OSError(f"could not write USB still to {path}")

    def resume_preview(self):
        """No-op: the webcam stream never leaves preview."""

    def restart_preview(self):
        with self._lock:
            self._release()
            self._device()

    def activate_mode(self, mode: str) -> ActivatedCameraMode:
        with self._lock:
            self._active_mode = None
            self._preview_size = PREVIEW_SIZE
            stack = np.stack([
                self.preview_frame().astype(np.float32) for _ in range(BASELINE_FRAMES)
            ])
            luma = np.mean(stack, axis=-1)
            height, width = luma.shape[1:]
            roi = luma[:, height // 5:height * 4 // 5, width // 5:width * 4 // 5]
            luma_median = float(np.median(roi))
            if luma_median < CALIBRATION_MIN_BACKGROUND_LUMA:
                raise CameraCalibrationError(
                    mode, "capture area too dark",
                    {
                        "background_luma_median": luma_median,
                        "minimum_background_luma": CALIBRATION_MIN_BACKGROUND_LUMA,
                    },
                )
            settings = self._settings_for(mode)
            calibration = PhaseCameraCalibration(
                mode=mode,
                controls=LockedCameraControls(
                    exposure_time_us=settings.exposure_us,
                    analogue_gain=settings.analogue_gain,
                    colour_gains=settings.colour_gains,
                ),
                quality=CalibrationQuality(
                    stable=True,
                    sample_count=BASELINE_FRAMES,
                    settling_frames=0,
                    exposure_cv=0.0,
                    gain_cv=0.0,
                    red_gain_cv=0.0,
                    blue_gain_cv=0.0,
                    background_luma_median=luma_median,
                    clipped_high_fraction=float(np.mean(roi >= 254)),
                    clipped_low_fraction=float(np.mean(roi <= 1)),
                ),
                metadata_samples=(),
                calibrated_at=datetime.now(timezone.utc),
                calibration_id=uuid4().hex,
            )
            self._active_mode = mode
            return ActivatedCameraMode(calibration=calibration, baseline=np.mean(stack, axis=0))

    def calibration_metadata(self) -> dict[str, object]:
        if self._active_mode is None:
            return {}
        return {
            "camera_mode": self._active_mode,
            "camera_backend": "usb",
            "usb_camera_index": self._index,
            "placement_illumination": "backlight",
        }

    def recovery_state(self):
        return {
            "active_mode": self._active_mode,
            "preview_size": self._preview_size,
            "role_settings": dict(self.role_settings),
        }

    def restore_recovery_state(self, state):
        with self._lock:
            self._active_mode = state["active_mode"]
            self._preview_size = tuple(state["preview_size"])
            self.role_settings = dict(state["role_settings"])
            self._device()

    def close(self):
        with self._lock:
            self._release()

    def _release(self):
        if self._capture is not None:
            try:
                self._capture.release()
            finally:
                self._capture = None

    def _settings_for(self, mode: str) -> CameraSettings:
        return (self.role_settings or {}).get(mode) or camera_settings_for(mode)


class RoleRoutingCamera:
    """Send block calls to the Pi camera and slide calls to the USB camera."""

    def __init__(self, block_camera, slide_camera):
        """``block_camera`` may be a factory: the Pi camera then opens only
        when a block needs it, so slides work with no Pi camera plugged in."""
        lazy = callable(block_camera) and not hasattr(block_camera, "preview_frame")
        self.__dict__["_block_factory"] = block_camera if lazy else None
        self.__dict__["_cameras"] = {
            "block": None if lazy else block_camera, "slide": slide_camera,
        }
        self.__dict__["_route"] = "block"

    # The camera worker sets these on every call; keep both cameras in step.
    def __setattr__(self, name, value):
        if name in ("led_only_blocks", "role_settings"):
            for camera in self._cameras.values():
                if camera is not None:
                    setattr(camera, name, value)
        self.__dict__[name] = value

    def _camera(self, role):
        if self._cameras[role] is None:
            camera = self._block_factory()
            for name in ("led_only_blocks", "role_settings"):
                if name in self.__dict__:
                    setattr(camera, name, self.__dict__[name])
            self._cameras[role] = camera
        return self._cameras[role]

    @property
    def block_presence_noise_floor(self):
        camera = self._cameras["block"] or self._cameras["slide"]
        return camera.block_presence_noise_floor

    @property
    def _active(self):
        return self._camera(self._route)

    def _role_for(self, settings) -> str:
        overrides = self.__dict__.get("role_settings") or {}
        for role in ("slide", "block"):
            if settings == (overrides.get(role) or camera_settings_for(role)):
                return role
        return self._route

    def start_preview(self, *, settings, size, fps):
        self.__dict__["_route"] = self._role_for(settings)
        return self._active.start_preview(settings=settings, size=size, fps=fps)

    def activate_mode(self, mode):
        self.__dict__["_route"] = mode
        return self._active.activate_mode(mode)

    def preview_frame(self):
        return self._active.preview_frame()

    def set_preview_exposure(self, exposure_us):
        return self._active.set_preview_exposure(exposure_us)

    def set_preview_settings(self, settings):
        return self._active.set_preview_settings(settings)

    def capture_still(self, path, *, settings, size):
        return self._active.capture_still(path, settings=settings, size=size)

    def resume_preview(self):
        return self._active.resume_preview()

    def restart_preview(self):
        return self._active.restart_preview()

    def calibration_metadata(self):
        return self._active.calibration_metadata()

    def recovery_state(self):
        block = self._cameras["block"]
        return {
            "route": self._route,
            "block": None if block is None else block.recovery_state(),
            "slide": self._cameras["slide"].recovery_state(),
        }

    def restore_recovery_state(self, state):
        self.__dict__["_route"] = state["route"]
        if state["block"] is not None:
            self._camera("block").restore_recovery_state(state["block"])
        self._cameras["slide"].restore_recovery_state(state["slide"])

    def close(self):
        for camera in {id(c): c for c in self._cameras.values() if c is not None}.values():
            camera.close()


def _open_pi_camera(camera_num: int = 0):
    from picamera2 import Picamera2  # Pi-only dependency

    # With no Pi camera, libcamera's only camera is the USB webcam.
    if not any("/usb" not in str(info.get("Id", "")) for info in Picamera2.global_camera_info()):
        raise OSError(
            "no Pi camera connected (only a USB webcam); start with --block-camera usb"
        )
    from picamera2_adapter import Picamera2Adapter

    return Picamera2Adapter(camera_num) if camera_num else Picamera2Adapter()


def _routing_camera(usb, *, block_camera: str = "pi", block_camera_num: int = 0):
    if block_camera == "usb":
        return RoleRoutingCamera(usb, usb)
    return RoleRoutingCamera(functools.partial(_open_pi_camera, block_camera_num), usb)


def _open_routing_camera(
    index: int | None, size: tuple[int, int], *, block_camera="pi", block_camera_num=0,
):
    return _routing_camera(
        UsbSlideCamera(index, size), block_camera=block_camera,
        block_camera_num=block_camera_num,
    )


def usb_slide_routing_factory(
    index: int | None, size=DEFAULT_USB_SLIDE_SIZE, *, block_camera: str = "pi",
    block_camera_num: int = 0,
):
    """Picklable factory for ProcessCameraAdapter's spawned worker."""
    extra = {"block_camera_num": block_camera_num} if block_camera_num else {}
    return functools.partial(
        _open_routing_camera, index, tuple(size), block_camera=block_camera, **extra,
    )

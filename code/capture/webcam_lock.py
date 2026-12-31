"""Fixed webcam settings: find the sharpest focus, lock focus/exposure/white balance.

The lock lives per machine (Pi or PC) in ~/.ljiblockcheck/webcam_lock.json and is
applied every time the session opens the webcam. Values are in the opening
backend's own units, so a lock only applies on the backend that made it.
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

LOCK_PATH = Path.home() / ".ljiblockcheck" / "webcam_lock.json"
COARSE_STEP = 10
FINE_STEP = 5
FOCUS_RANGE = (0, 250)  # C920 focus_absolute range
SETTLE_FRAMES = 6  # frames dropped after a focus move
AUTO_SETTLE_FRAMES = 60  # ~2 s for auto exposure/white balance to settle
SCORE_FRAMES = 5


def backend_name() -> str:
    if sys.platform.startswith("linux"):
        return "v4l2"
    return "dshow" if sys.platform == "win32" else "any"


# CAP_PROP_AUTO_EXPOSURE uses different magic numbers per backend.
_AUTO_EXPOSURE = {"v4l2": (3.0, 1.0), "dshow": (0.75, 0.25), "any": (0.75, 0.25)}


@dataclass(frozen=True)
class WebcamLock:
    backend: str
    focus: float
    exposure: float
    gain: float
    wb_temperature: float
    # White balance only shifts blue-yellow; these also remove a green cast.
    bgr_gains: tuple[float, float, float] = (1.0, 1.0, 1.0)


TILE_GRID = 8
TOP_TILE_FRACTION = 0.1


def sharpness(frame: np.ndarray) -> float:
    """Mean Laplacian variance of the most detailed 10% of tiles (higher = sharper).

    Blank backlight scores ~0 at any focus, so only textured tiles (label, tissue) count.
    """
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    h, w = gray.shape
    th, tw = h // TILE_GRID, w // TILE_GRID
    tiles = sorted(
        (lap[r * th:(r + 1) * th, c * tw:(c + 1) * tw].var()
         for r in range(TILE_GRID) for c in range(TILE_GRID)),
        reverse=True,
    )
    keep = max(1, int(len(tiles) * TOP_TILE_FRACTION))
    return float(np.mean(tiles[:keep]))


# Manual exposure candidates, longest first (dshow: log2 seconds; v4l2: 100 us units).
_EXPOSURES = {
    "dshow": [float(e) for e in range(-5, -14, -1)],
    "any": [float(e) for e in range(-5, -14, -1)],
    "v4l2": [2047.0, 1250.0, 625.0, 312.0, 156.0, 78.0, 39.0, 20.0, 10.0, 5.0, 3.0],
}
CLIP_LUMA = 250
CLIP_PERCENTILE = 99.5
FLICKER_WARN = 0.05  # frame-to-frame brightness swing, as a fraction of the mean


def measure_brightness(capture, frames: int = 6) -> tuple[float, float, float]:
    """(high-percentile luma, mean luma, frame-to-frame swing fraction)."""
    settle(capture)
    grays = [cv2.cvtColor(_read(capture), cv2.COLOR_BGR2GRAY) for _ in range(frames)]
    means = [float(g.mean()) for g in grays]
    high = float(np.median([np.percentile(g, CLIP_PERCENTILE) for g in grays]))
    mean = float(np.mean(means))
    return high, mean, float(np.ptp(means) / max(mean, 1.0))


def choose_exposure(capture, *, on_try: Callable[[float, float, float, float], None] | None = None
                    ) -> tuple[float, float]:
    """Longest manual exposure (gain at minimum) whose bright end doesn't clip.

    Returns (exposure, flicker fraction at that exposure).
    """
    _, manual = _AUTO_EXPOSURE[backend_name()]
    capture.set(cv2.CAP_PROP_AUTO_EXPOSURE, manual)
    capture.set(cv2.CAP_PROP_GAIN, 0)
    last = None
    for exposure in _EXPOSURES[backend_name()]:
        capture.set(cv2.CAP_PROP_EXPOSURE, exposure)
        high, mean, flicker = measure_brightness(capture)
        if on_try:
            on_try(exposure, high, mean, flicker)
        last = (exposure, flicker)
        if high < CLIP_LUMA:
            return last
    raise OSError("still overexposed at the shortest exposure; dim the slide light")


def _read(capture) -> np.ndarray:
    ok, frame = capture.read()
    if not ok or frame is None:
        raise OSError("webcam returned no frame")
    return frame


def _drop(capture, count: int) -> None:
    for _ in range(count):
        capture.grab()


SETTLE_MAX_FRAMES = 45
SETTLE_TOLERANCE = 1.5  # luma; settled when 3 frames in a row agree this closely


def settle(capture) -> None:
    """Read until the picture stops changing: the C920 applies settings frames late
    and emits black frames after a mode switch."""
    recent: list[float] = []
    for count in range(SETTLE_MAX_FRAMES):
        mean = float(_read(capture).mean())
        recent = (recent + [mean])[-3:]
        if (count >= SETTLE_FRAMES and len(recent) == 3 and min(recent) > 1.0
                and max(recent) - min(recent) <= SETTLE_TOLERANCE):
            return


def score_focus(capture, focus: float) -> float:
    capture.set(cv2.CAP_PROP_FOCUS, focus)
    _drop(capture, SETTLE_FRAMES)  # focus moves don't change brightness; a fixed wait is enough
    return float(np.median([sharpness(_read(capture)) for _ in range(SCORE_FRAMES)]))


def stream_healthy(capture, frames: int = 10) -> bool:
    """True when the webcam delivers real (non-black) frames."""
    good = 0
    for _ in range(frames * 2):
        ok, frame = capture.read()
        good += bool(ok and frame is not None and frame.mean() > 1.0)
        if good >= frames:
            return True
    return False


def focus_supported(capture) -> bool:
    return bool(capture.set(cv2.CAP_PROP_AUTOFOCUS, 0))


def sweep_focus(capture, *, on_score: Callable[[float, float], None] | None = None
                ) -> tuple[float, dict[float, float]]:
    """Coarse sweep, then a fine sweep around the best coarse position."""
    capture.set(cv2.CAP_PROP_AUTOFOCUS, 0)
    settle(capture)
    scores: dict[float, float] = {}

    def measure(position: float) -> None:
        if position not in scores:
            scores[position] = score_focus(capture, position)
            if on_score:
                on_score(position, scores[position])

    low, high = FOCUS_RANGE
    for position in range(low, high + 1, COARSE_STEP):
        measure(float(position))
    best = max(scores, key=scores.get)
    for position in range(int(best) - COARSE_STEP, int(best) + COARSE_STEP + 1, FINE_STEP):
        if low <= position <= high:
            measure(float(position))
    best = max(scores, key=scores.get)
    capture.set(cv2.CAP_PROP_FOCUS, best)
    return best, scores


def settle_white_balance(capture) -> float:
    """Let auto white balance settle on the lit slide, then read its colour temperature."""
    auto, _ = _AUTO_EXPOSURE[backend_name()]
    capture.set(cv2.CAP_PROP_AUTO_EXPOSURE, auto)
    capture.set(cv2.CAP_PROP_AUTO_WB, 1)
    _drop(capture, AUTO_SETTLE_FRAMES)
    return capture.get(cv2.CAP_PROP_WB_TEMPERATURE)


def apply_lock(capture, lock: WebcamLock) -> None:
    """Turn every auto control off and set the saved values."""
    _, manual = _AUTO_EXPOSURE[lock.backend]
    capture.set(cv2.CAP_PROP_AUTOFOCUS, 0)
    capture.set(cv2.CAP_PROP_FOCUS, lock.focus)
    capture.set(cv2.CAP_PROP_AUTO_EXPOSURE, manual)
    capture.set(cv2.CAP_PROP_EXPOSURE, lock.exposure)
    capture.set(cv2.CAP_PROP_GAIN, lock.gain)
    capture.set(cv2.CAP_PROP_AUTO_WB, 0)
    capture.set(cv2.CAP_PROP_WB_TEMPERATURE, lock.wb_temperature)


def set_auto_exposure(capture) -> None:
    auto, _ = _AUTO_EXPOSURE[backend_name()]
    capture.set(cv2.CAP_PROP_AUTO_EXPOSURE, auto)


def save_lock(lock: WebcamLock, path: Path = LOCK_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(lock), indent=2))


def load_lock(path: Path = LOCK_PATH) -> WebcamLock | None:
    """The saved lock for this backend, or None (webcam then runs on auto)."""
    try:
        lock = WebcamLock(**json.loads(path.read_text()))
        lock = replace(lock, bgr_gains=tuple(float(g) for g in lock.bgr_gains))
    except (OSError, ValueError, TypeError):
        return None
    return lock if lock.backend == backend_name() else None


def station_camera_index() -> int | None:
    """The webcam index saved for this PC, or None when there is no station setup."""
    path = Path(__file__).resolve().parents[2] / "tools" / "stations.local.json"
    try:
        return int(json.loads(path.read_text("utf-8-sig"))["pc_camera_index"])
    except (OSError, ValueError, TypeError, KeyError):
        return None


def centre_bgr(frame: np.ndarray) -> np.ndarray:
    """Median B, G, R of the middle ninth, away from any holder at the edges."""
    h, w = frame.shape[:2]
    return np.median(frame[h // 3:2 * h // 3, w // 3:2 * w // 3].reshape(-1, 3), axis=0)


def neutral_gains(bgr) -> tuple[float, float, float]:
    """Gains that turn the empty backlight's color neutral at the same brightness."""
    bgr = np.asarray(bgr, dtype=float)
    if bgr.max() >= CLIP_LUMA:
        raise ValueError("the light is too bright to judge its color")
    if bgr.min() < 20:
        raise ValueError("the picture is too dark; is the slide light on?")
    gains = bgr.mean() / bgr
    if gains.min() < 0.5 or gains.max() > 2.0:
        raise ValueError("the view is strongly colored; is only the white light in the middle?")
    return tuple(round(float(g), 4) for g in gains)


def correct_color(frame: np.ndarray, gains) -> np.ndarray:
    if all(g == 1.0 for g in gains):
        return frame
    table = np.clip(np.arange(256)[:, None] * np.asarray(gains) + 0.5, 0, 255)
    return cv2.LUT(frame, table.astype(np.uint8).reshape(256, 1, 3))


def read_tuned_lock(capture) -> WebcamLock:
    """Read the Windows camera's current controls without applying an old lock."""
    lock = WebcamLock(backend_name(), *(float(capture.get(prop)) for prop in (
        cv2.CAP_PROP_FOCUS, cv2.CAP_PROP_EXPOSURE, cv2.CAP_PROP_GAIN,
        cv2.CAP_PROP_WB_TEMPERATURE,
    )))
    if not (lock.backend == "dshow" and 0 <= lock.focus <= 250
            and -14 <= lock.exposure <= -2 and 0 <= lock.gain <= 255
            and 2000 <= lock.wb_temperature <= 10000):
        raise ValueError(f"Unsupported or missing C920 control readback: {lock}")
    return lock

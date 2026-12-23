"""White-balance calibration: ColourGains that make a white target read neutral.

The ISP applies ColourGains to linear sensor data, then a tone curve (gamma
and Contrast). Output channel ratios are therefore roughly the linear ratios
raised to 1/2.2, so each step corrects by the output ratio to the power 2.2.
Neutral is a fixed point of any tone curve, so the loop converges anyway.
"""
from __future__ import annotations

import cv2
import numpy as np

GAIN_RANGE = (0.5, 8.0)
TONE_EXPONENT = 2.2
NEUTRAL_TOLERANCE = 0.01
_VALID_LEVELS = (10, 250)  # drop shadows/slots and clipped highlights
_MIN_TARGET_FRACTION = 0.005  # smallest bright blob accepted, as a frame fraction
_MIN_TARGET_LEVEL = 30  # a blob dimmer than this is tray, not target


def target_bgr(
    image: np.ndarray, roi_fraction: float | None = None
) -> tuple[float, float, float]:
    """Median BGR of the white target, wherever it sits on the black tray.

    Takes the largest bright blob, shrinks it off its edges, and drops clipped
    and dark pixels. The median ignores tissue and labels on the target.
    A given `roi_fraction` uses the old fixed centre box instead.
    """
    if roi_fraction is not None:
        return roi_mean_bgr(image, roi_fraction)
    gray = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
    otsu, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright = (gray > max(otsu, _MIN_TARGET_LEVEL)).astype(np.uint8)
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(bright)
    if count < 2:
        raise ValueError("no bright target found; put a white block under the camera")
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, area = stats[largest]
    if area < _MIN_TARGET_FRACTION * gray.size:
        raise ValueError("no bright target found; put a white block under the camera")
    size = max(3, min(w, h) // 10)
    blob = cv2.erode((labels == largest).astype(np.uint8), np.ones((size, size), np.uint8))
    pixels = image[blob.astype(bool), :3].astype(float)
    low, high = _VALID_LEVELS
    valid = pixels[(pixels.max(1) < high) & (pixels.min(1) > low)]
    if len(valid) < 0.05 * max(len(pixels), 1):
        raise ValueError("white target is mostly clipped or dark; adjust light or exposure")
    return tuple(float(v) for v in np.median(valid, axis=0))


def roi_box(
    shape: tuple[int, ...], roi_fraction: float = 0.2, center: tuple[float, float] = (0.5, 0.5)
) -> tuple[int, int, int, int]:
    """(top, left, height, width) of the ROI; `center` is (x, y) as 0-1 fractions."""
    if not 0 < roi_fraction <= 1:
        raise ValueError("roi_fraction must be in (0, 1]")
    if not all(0 <= c <= 1 for c in center):
        raise ValueError("x and y must be fractions of the frame, 0 to 1")
    height, width = shape[:2]
    roi_h, roi_w = max(1, round(height * roi_fraction)), max(1, round(width * roi_fraction))
    top = min(max(round(height * center[1]) - roi_h // 2, 0), height - roi_h)
    left = min(max(round(width * center[0]) - roi_w // 2, 0), width - roi_w)
    return top, left, roi_h, roi_w


def roi_mean_bgr(
    image: np.ndarray, roi_fraction: float = 0.2, center: tuple[float, float] = (0.5, 0.5)
) -> tuple[float, float, float]:
    """Mean BGR of the ROI box, ignoring clipped and near-black pixels."""
    top, left, roi_h, roi_w = roi_box(image.shape, roi_fraction, center)
    pixels = image[top:top + roi_h, left:left + roi_w, :3].reshape(-1, 3).astype(float)
    low, high = _VALID_LEVELS
    valid = pixels[(pixels.max(1) < high) & (pixels.min(1) > low)]
    if len(valid) < 0.05 * len(pixels):
        raise ValueError("white target ROI is mostly clipped or dark; adjust light or exposure")
    return tuple(float(v) for v in valid.mean(0))


def is_neutral(bgr: tuple[float, float, float]) -> bool:
    blue, green, red = bgr
    return max(abs(blue / green - 1), abs(red / green - 1)) < NEUTRAL_TOLERANCE


def next_gains(
    gains: tuple[float, float], bgr: tuple[float, float, float]
) -> tuple[float, float]:
    """One correction step. `gains` is libcamera order (red, blue)."""
    red_gain, blue_gain = gains
    blue, green, red = (max(v, 1e-6) for v in bgr)
    low, high = GAIN_RANGE
    red_gain = float(np.clip(red_gain * (green / red) ** TONE_EXPONENT, low, high))
    blue_gain = float(np.clip(blue_gain * (green / blue) ** TONE_EXPONENT, low, high))
    return red_gain, blue_gain

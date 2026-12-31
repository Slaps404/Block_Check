"""Remove the webcam's color cast by measuring the empty, lit slide area.

Run webcam_focus first. Then turn the slide light on, take the slide out, close
any running session (it holds the camera) and run tools\\webcam_color.bat.
"""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for directory in (ROOT / "code", ROOT / "code" / "capture"):
    sys.path.insert(0, str(directory))

import cv2  # noqa: E402

from usb_camera import DEFAULT_USB_SLIDE_SIZE, _open_cv2  # noqa: E402
from webcam_lock import (  # noqa: E402
    _EXPOSURES,
    CLIP_LUMA,
    apply_lock,
    centre_bgr,
    correct_color,
    load_lock,
    neutral_gains,
    save_lock,
    settle,
    station_camera_index,
)

SETTLE_GRABS = 12
# Brightest channel of the empty light: high enough to be clean, never clipped.
MIN_LIGHT, MAX_LIGHT = 110, 240


def measure(capture, prop=None, value=None):
    if prop is not None:
        capture.set(prop, value)
    for _ in range(SETTLE_GRABS):
        capture.grab()
    settle(capture)  # the C920 applies settings some frames late
    ok, frame = capture.read()
    if not ok or frame is None:
        raise OSError("webcam returned no frame; replug it")
    return frame, centre_bgr(frame)


def pick_exposure(capture, lock):
    """Keep the saved exposure if the middle is well lit, else the brightest that fits."""
    _, bgr = measure(capture)
    print(f"  saved exposure {lock.exposure:g}: brightness {bgr.max():.0f}")
    if MIN_LIGHT <= bgr.max() <= MAX_LIGHT:
        return lock.exposure
    levels = {}
    for exposure in _EXPOSURES[lock.backend]:
        _, bgr = measure(capture, cv2.CAP_PROP_EXPOSURE, exposure)
        levels[exposure] = bgr.max()
        print(f"  exposure {exposure:g}: brightness {bgr.max():.0f}", flush=True)
        if bgr.max() < MIN_LIGHT:
            break  # shorter exposures are only darker
    usable = {e: level for e, level in levels.items() if MIN_LIGHT <= level <= MAX_LIGHT}
    if not usable:
        raise ValueError("no exposure shows the light clearly. Is the slide light ON, the slide "
                         "OUT and the white light in the middle of the view?")
    exposure = max(usable, key=usable.get)
    measure(capture, cv2.CAP_PROP_EXPOSURE, exposure)
    return exposure


def calibrate(capture, lock):
    """(new lock, corrected frame). Exposure first, then white balance, then gains."""
    apply_lock(capture, lock)
    exposure = pick_exposure(capture, lock)
    casts = {}
    for kelvin in range(2000, 7501, 500):
        _, bgr = measure(capture, cv2.CAP_PROP_WB_TEMPERATURE, kelvin)
        casts[kelvin] = abs(bgr[0] - bgr[2]) + (1000 if bgr.max() >= CLIP_LUMA else 0)
        print(f"  {kelvin} K  red {bgr[2]:.0f}  green {bgr[1]:.0f}  blue {bgr[0]:.0f}", flush=True)
    kelvin = min(casts, key=casts.get)
    frame, bgr = measure(capture, cv2.CAP_PROP_WB_TEMPERATURE, kelvin)
    gains = neutral_gains(bgr)
    new = replace(lock, exposure=float(exposure), wb_temperature=float(kelvin), bgr_gains=gains)
    return new, correct_color(frame, gains)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--index", type=int, default=None,
                        help="Webcam index (default: this PC's saved station setup)")
    args = parser.parse_args()
    index = args.index if args.index is not None else station_camera_index()
    lock = load_lock()
    if lock is None:
        print("No saved camera settings. Run LJI Webcam Focus first.")
        return 1
    print("The slide light must be ON and the slide OUT. Takes about 30 seconds.")
    capture = None
    try:
        capture = _open_cv2(index, DEFAULT_USB_SLIDE_SIZE)
        lock, frame = calibrate(capture, lock)
    except (OSError, ValueError) as exc:
        print(f"Nothing saved: {exc}")
        return 1
    finally:
        if capture is not None:
            capture.release()
    out = ROOT / "outputs" / "webcam_color.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), frame)
    blue, green, red = centre_bgr(frame)
    print(f"Corrected light: red {red:.0f}  green {green:.0f}  blue {blue:.0f}")
    print(f"The middle should be bright and white or light gray: {out}")
    if sys.platform == "win32":
        os.startfile(out)
    if input("Does the picture look right? Type y to save: ").strip().lower() != "y":
        print("Nothing changed.")
        return 1
    save_lock(lock)
    print("SAVED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

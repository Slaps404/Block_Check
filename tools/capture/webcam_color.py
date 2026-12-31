"""Remove the webcam's color cast by measuring the empty, lit slide area.

Run webcam_focus first. Then turn the slide light on, take the slide out, close
any running session (it holds the camera) and run tools\\webcam_color.bat.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for directory in (ROOT / "code", ROOT / "code" / "capture"):
    sys.path.insert(0, str(directory))

import cv2  # noqa: E402

from usb_camera import DEFAULT_USB_SLIDE_SIZE, _open_cv2  # noqa: E402
from webcam_lock import (  # noqa: E402
    CLIP_LUMA,
    apply_lock,
    centre_bgr,
    choose_exposure,
    correct_color,
    load_lock,
    neutral_gains,
    save_lock,
    station_camera_index,
)

SETTLE_GRABS = 12


def measure(capture, prop=None, value=None):
    if prop is not None:
        capture.set(prop, value)
    for _ in range(SETTLE_GRABS):
        capture.grab()
    ok, frame = capture.read()
    if not ok or frame is None:
        raise OSError("webcam returned no frame; replug it")
    return frame, centre_bgr(frame)


def calibrate(capture, lock):
    """(new lock, corrected frame). Exposure first, then white balance, then gains."""
    apply_lock(capture, lock)
    exposure, _ = choose_exposure(capture)
    frame, bgr = measure(capture)
    while bgr.max() >= CLIP_LUMA - 10 and exposure > -13 and lock.backend == "dshow":
        exposure -= 1  # one channel can clip before the overall brightness does
        frame, bgr = measure(capture, cv2.CAP_PROP_EXPOSURE, exposure)
    casts = {}
    for kelvin in range(2000, 7501, 500):
        _, bgr = measure(capture, cv2.CAP_PROP_WB_TEMPERATURE, kelvin)
        casts[kelvin] = abs(bgr[0] - bgr[2]) + (1000 if bgr.max() >= CLIP_LUMA else 0)
        print(f"  {kelvin} K  red {bgr[2]:.0f}  green {bgr[1]:.0f}  blue {bgr[0]:.0f}", flush=True)
    kelvin = min(casts, key=casts.get)
    frame, bgr = measure(capture, cv2.CAP_PROP_WB_TEMPERATURE, kelvin)
    gains = neutral_gains(bgr)
    new = replace(lock, exposure=float(exposure), gain=0.0, wb_temperature=float(kelvin),
                  bgr_gains=gains)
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
    save_lock(lock)
    out = ROOT / "outputs" / "webcam_color.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), frame)
    blue, green, red = centre_bgr(frame)
    print(f"SAVED. Corrected light: red {red:.0f}  green {green:.0f}  blue {blue:.0f}")
    print(f"Check that the middle looks white or gray: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Find the webcam's sharpest focus and lock focus, exposure and white balance.

Put a slide on the backlight first and stop any running session (it holds the
camera). Rerun whenever the camera, stand or lighting changes.

    PC:  tools\\webcam_focus.bat [--light-url http://127.0.0.1:8090]  (LJI Slide light open)
    Pi:  ./venv/bin/python tools/capture/webcam_focus.py --light-pin 17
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
    FLICKER_WARN,
    LOCK_PATH,
    WebcamLock,
    apply_lock,
    backend_name,
    choose_exposure,
    correct_color,
    focus_supported,
    load_lock,
    save_lock,
    settle_white_balance,
    sharpness,
    station_camera_index,
    stream_healthy,
    sweep_focus,
)


MIN_PEAK_SHARPNESS = 5.0


def default_out_dir() -> Path:
    desktop = Path.home() / "Desktop"
    return (desktop if desktop.exists() else Path.home()) / "webcam_focus"


def open_light(args):
    if args.light_url:
        from remote_light import RemoteLight
        return RemoteLight(args.light_url)
    if args.light_pin is not None:
        from illumination import GpiozeroPwmOutput
        return GpiozeroPwmOutput(args.light_pin)
    return None


def save_chart(scores: dict[float, float], best: float, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    positions = sorted(scores)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(positions, [scores[p] for p in positions], marker="o")
    ax.axvline(best, color="tab:green", linestyle="--", label=f"best = {best:g}")
    ax.set_xlabel("focus position (0 = far, 250 = close)")
    ax.set_ylabel("sharpness (higher = sharper)")
    ax.set_title("Webcam focus sweep")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--index", type=int, default=None,
                        help="Webcam index (default: this PC's saved station setup)")
    parser.add_argument("--light-pin", type=int, default=None,
                        help="Slide light GPIO when run on the slide Pi (e.g. 17)")
    parser.add_argument("--light-url", default=None,
                        help="Slide Pi light service when run on the PC")
    parser.add_argument("--out", type=Path, default=default_out_dir())
    args = parser.parse_args()
    if args.index is None and sys.platform == "win32":
        args.index = station_camera_index()

    args.out.mkdir(parents=True, exist_ok=True)
    light = open_light(args)
    try:
        capture = _open_cv2(args.index, DEFAULT_USB_SLIDE_SIZE)
    except OSError as exc:
        print(f"{exc}. Close anything using the webcam (Chrome tab, Camera app, a "
              "running session) or replug it, then rerun.")
        if light is not None:
            light.close()
        return 1
    try:
        if not stream_healthy(capture):
            print("The webcam gives no picture (black or no frames). Unplug and replug it, "
                  "then rerun.")
            return 1
        if not focus_supported(capture):
            print("This camera won't take manual focus. Wrong camera, or another app "
                  "(Chrome, Camera) has it open? Try --index 1 or 2.")
            return 1
        if light is not None:
            light.set_brightness(1.0)
        saved = load_lock()
        if saved is not None and saved.bgr_gains != (1.0, 1.0, 1.0):
            print("Keeping the saved color from LJI Webcam Color.")
            wb, gains = saved.wb_temperature, saved.bgr_gains
        else:
            print("Letting white balance settle on the lit slide...")
            wb, gains = settle_white_balance(capture), (1.0, 1.0, 1.0)
        print(f"white balance {wb:g} K\nFinding the brightest exposure that doesn't blow out:")
        exposure, flicker = choose_exposure(capture, on_try=lambda e, hi, m, f: print(
            f"  exposure {e:6g}  bright end {hi:5.1f}  mean {m:5.1f}  flicker {f * 100:4.1f}%"))
        lock = WebcamLock(backend_name(), 0.0, exposure, 0.0, wb, gains)
        apply_lock(capture, lock)  # freeze exposure so only focus changes during the sweep
        print(f"exposure {exposure:g}, gain 0")
        if flicker > FLICKER_WARN:
            print(f"WARNING: brightness swings {flicker * 100:.0f}% frame to frame. "
                  "The light flickers at this exposure (PWM or mains).")

        print("Sweeping focus:")
        best, scores = sweep_focus(
            capture, on_score=lambda p, s: print(f"  focus {p:5.0f}  sharpness {s:9.1f}"))
        if scores[best] < MIN_PEAK_SHARPNESS or scores[best] < 1.5 * min(scores.values()):
            print(f"\nNo clear sharpest focus (best {scores[best]:.1f}). Nothing saved. "
                  "Is a slide with a label in view and the picture not black or white?")
            return 1
        lock = replace(lock, focus=best)
        apply_lock(capture, lock)
        save_lock(lock)

        ok, frame = capture.read()
        if ok:
            cv2.imwrite(str(args.out / "best_focus.png"), correct_color(frame, gains))
        save_chart(scores, best, args.out / "focus_sweep.png")
        worst = min(scores, key=scores.get)
        print(f"\nBest focus {best:g} (sharpness {scores[best]:.1f}; worst {worst:g} "
              f"at {scores[worst]:.1f})")
        if ok:
            print(f"Check: best frame sharpness now {sharpness(frame):.1f}")
        print(f"Locked settings saved to {LOCK_PATH}")
        print(f"Chart and best frame in {args.out}")
    finally:
        capture.release()
        if light is not None:
            light.off()
            light.close()
        check_reopen(args.index)
    return 0


def check_reopen(index) -> None:
    """Prove the run left the webcam usable for the session."""
    try:
        capture = _open_cv2(index, DEFAULT_USB_SLIDE_SIZE)
    except OSError:
        print("WARNING: the webcam no longer opens after this run. Replug it.")
        return
    try:
        print("Webcam reopens fine." if stream_healthy(capture)
              else "WARNING: the webcam reopens but gives no picture. Replug it.")
    finally:
        capture.release()


if __name__ == "__main__":
    raise SystemExit(main())

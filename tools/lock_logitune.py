"""Import Logi Tune's manual C920 settings after closing its camera preview."""
import json
from pathlib import Path
import sys

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code/capture"))
from webcam_lock import apply_lock, read_tuned_lock, save_lock, LOCK_PATH


def read_camera(index, lock=None):
    camera = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    try:
        if not camera.isOpened():
            raise OSError("Close the kiosk and Logi Tune preview first.")
        camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        if lock is not None:
            apply_lock(camera, lock)
        for _ in range(12):
            if not camera.grab():
                raise OSError("No camera frames. Close other camera apps.")
        return read_tuned_lock(camera)
    finally:
        camera.release()


def main():
    config = json.loads(Path(__file__).with_name("stations.local.json").read_text("utf-8-sig"))
    index = int(config.get("pc_camera_index", 0))
    candidate = read_camera(index)
    print(f"Camera {index}: {candidate}")
    if input("Do these match your manual settings? Type SAVE to lock: ").strip() != "SAVE":
        return
    actual = read_camera(index, candidate)
    if actual != candidate:
        raise RuntimeError(f"Driver returned {actual} after reopening. Nothing saved.")
    save_lock(actual)
    print("Verified and saved", LOCK_PATH)


if __name__ == "__main__":
    main()

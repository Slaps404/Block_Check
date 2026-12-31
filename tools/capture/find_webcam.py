"""Find the slide webcam: free it, photograph every camera, save the chosen one.

Turn the slide light on and close other camera apps first, then run
tools\\find_webcam.bat.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "tools" / "stations.local.json"
MAX_CAMERAS = 5
READS = 60
# BlockCheck programs that open the webcam, plus their camera helper processes.
OWN_PROGRAMS = ("run_standalone_slide", "run_pi_session", "webcam_focus", "webcam_color",
                "lock_logitune")


def leftover_processes(processes, own_pid, root=ROOT):
    """BlockCheck camera programs still running, with their helpers."""
    ours = {p["ProcessId"] for p in processes
            if p["ProcessId"] != own_pid
            and any(name in (p["CommandLine"] or "") for name in OWN_PROGRAMS)}
    running = {p["ProcessId"] for p in processes}
    for p in processes:
        line = (p["CommandLine"] or "").lower()
        if "multiprocessing.spawn" not in line:
            continue
        # A helper from this folder whose parent is gone is a stuck camera worker.
        orphan = p["ParentProcessId"] not in running and str(root).lower() in line
        if p["ParentProcessId"] in ours or orphan:
            ours.add(p["ProcessId"])
    return sorted(ours)


def list_python_processes():
    command = ("Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | "
               "Select-Object ProcessId,ParentProcessId,CommandLine | ConvertTo-Json")
    result = subprocess.run(["powershell.exe", "-NoProfile", "-Command", command],
                            capture_output=True, text=True, timeout=30)
    found = json.loads(result.stdout) if result.stdout.strip() else []
    return [found] if isinstance(found, dict) else found


def photograph(index, folder):
    """Save a picture from the camera and say how it went."""
    capture = cv2.VideoCapture(index, cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
    try:
        if not capture.isOpened():
            return False, "does not open"
        capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        best = None
        for _ in range(READS):
            ok, frame = capture.read()
            if ok and frame is not None and (best is None or frame.mean() > 1.0):
                best = frame
        if best is None:
            return False, "opens but sends no picture"
        cv2.imwrite(str(folder / f"camera_{index}.png"), best)
        note = "black picture" if best.mean() <= 1.0 else "works"
        return best.mean() > 1.0, f"{note}, {best.shape[1]}x{best.shape[0]}"
    finally:
        capture.release()


def save_index(index, path=CONFIG):
    config = json.loads(path.read_text("utf-8-sig"))
    config["pc_camera_index"] = index
    path.write_text(json.dumps(config, indent=2), encoding="utf-8")


def main() -> int:
    if not CONFIG.exists():
        print("This PC has no station setup yet. Run Install.bat first.")
        return 1
    if sys.platform == "win32":
        stuck = leftover_processes(list_python_processes(), os.getpid())
        if stuck:
            print(f"{len(stuck)} BlockCheck camera process(es) still running. Unsent work is kept.")
            if input("Stop them to free the camera? Type y: ").strip().lower() == "y":
                for pid in stuck:
                    subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True)
    folder = ROOT / "outputs" / "camera_test"
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("camera_*.png"):
        old.unlink()
    working = []
    for index in range(MAX_CAMERAS):
        good, note = photograph(index, folder)
        print(f"camera {index}: {note}", flush=True)
        if good:
            working.append(index)
    if not working:
        print("\nNo camera works. Restart the PC, plug the webcam straight into it and run this "
              "again.\nAlso check Settings > Privacy & security > Camera > Let desktop apps "
              "access your camera.")
        return 1
    if sys.platform == "win32":
        os.startfile(folder)
    print("\nThe pictures just opened. Which number shows the slide area?")
    answer = input(f"Type one of {working}, or press Enter to change nothing: ").strip()
    if not answer.isdigit() or int(answer) not in working:
        print("Nothing changed.")
        return 1
    save_index(int(answer))
    print(f"Saved camera {answer}. Now open LJI Standalone slides.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

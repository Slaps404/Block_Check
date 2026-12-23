"""Independent slide intake. A local receiver, no block matching or remote uploads."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import threading
import time
from urllib.request import urlopen
import webbrowser

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "code"), str(ROOT / "code/capture")]
from app import pi_session
from session.workflow import LoopbackCaptureReceiver, ProcessingStore


def open_when_ready():
    for _ in range(90):
        try:
            with urlopen("http://127.0.0.1:8081/state", timeout=2):
                webbrowser.open("http://127.0.0.1:8081/")
            return
        except OSError:
            time.sleep(1)


def main():
    config = json.loads(Path(__file__).with_name("stations.local.json").read_text("utf-8-sig"))
    root = ROOT / "outputs/standalone_slides"
    store = ProcessingStore(root, workers=1)
    session = store.start_session(started_at=datetime.now(timezone.utc))
    store.begin_block_drain(session.number)
    if not store.try_enter_slides(session.number):
        raise RuntimeError("Cannot enter slide mode")
    with LoopbackCaptureReceiver(store, host="127.0.0.1", port=0) as receiver:
        print("Standalone slide intake. No reference blocks for matching.", root)
        threading.Thread(target=open_when_ready, daemon=True).start()
        return pi_session.main([
            "--receiver-url", receiver.url, "--session", str(session.number),
            "--station", "slide", "--slide-camera", "usb",
            "--slide-camera-index", str(config.get("pc_camera_index", 0)),
            "--slide-light", "manual", "--kiosk", "--kiosk-port", "8081",
            "--capture-root", str(root / "captures"), "--outbox-root", str(root / "outbox"),
        ])


if __name__ == "__main__":
    raise SystemExit(main())

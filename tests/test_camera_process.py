"""Camera driver restarts must not replace the session process."""
import os
import time
from pathlib import Path

import pytest

from camera_calibration import CameraCalibrationError
from camera_process import ProcessCameraAdapter


class ProcessTestCamera:
    """Hardware boundary double, running in a real spawned process."""

    def __init__(self):
        self.state = {}
        self.block_presence_noise_floor = 8.0

    def recovery_state(self):
        return dict(self.state)

    def restore_recovery_state(self, state):
        self.state = dict(state)

    def start_preview(self, **kwargs):
        self.state.update(kwargs)

    def set_preview_exposure(self, exposure_us):
        self.state["exposure"] = exposure_us

    def preview_frame(self):
        if "disconnect_once" in self.role_settings:
            marker = Path(self.role_settings["disconnect_once"])
            if not marker.exists():
                marker.touch()
                raise TimeoutError("simulated cable loss")
        return os.getpid(), dict(self.state), self.led_only_blocks, self.role_settings

    def capture_still(self, path, **kwargs):
        if path.name == "hang.png":
            time.sleep(60)
        elif path.name == "crash.png":
            os._exit(2)
        else:
            raise TimeoutError("sensor stopped producing frames")

    def activate_mode(self, mode):
        raise CameraCalibrationError(mode, "occupied", {"occupancy": 0.4})

    def close(self):
        # A wedged driver must not hang application shutdown or recovery.
        time.sleep(60)


@pytest.fixture
def camera():
    adapter = ProcessCameraAdapter(camera_factory=ProcessTestCamera)
    try:
        yield adapter
    finally:
        adapter.close()


def test_recovery_replaces_driver_process_and_preserves_preview(camera):
    camera.led_only_blocks = True
    camera.role_settings = {"block": "saved settings"}
    camera.start_preview(settings="block", size=(640, 480), fps=10.0)
    camera.set_preview_exposure(150000)
    old_pid, old_state, _, _ = camera.preview_frame()

    with pytest.raises(TimeoutError, match="sensor stopped"):
        camera.capture_still(Path("timeout.png"), settings="block", size=(10, 10))
    camera.restart_preview()

    new_pid, state, led_only, roles = camera.preview_frame()
    assert old_pid != new_pid
    assert new_pid != os.getpid()
    assert state == old_state
    assert led_only is True
    assert roles == {"block": "saved settings"}


@pytest.mark.parametrize("filename", ["hang.png", "crash.png"])
def test_native_hang_or_crash_is_bounded_and_can_recover(camera, filename):
    old_pid = camera.preview_frame()[0]
    camera._timeout = 0.2
    with pytest.raises((TimeoutError, OSError)):
        camera.capture_still(Path(filename), settings="block", size=(10, 10))
    camera._timeout = 20.0
    camera.restart_preview()
    assert camera.preview_frame()[0] != old_pid


def test_calibration_rejection_keeps_worker_and_error_details(camera):
    old_pid = camera.preview_frame()[0]
    with pytest.raises(CameraCalibrationError) as result:
        camera.activate_mode("slide")
    assert result.value.mode == "slide"
    assert result.value.reason == "occupied"
    assert result.value.diagnostics == {"occupancy": 0.4}
    assert camera.preview_frame()[0] == old_pid


def test_close_reaps_worker_even_if_driver_close_hangs(camera):
    worker = camera._process
    camera.close()
    assert not worker.is_alive()
    camera.close()


def test_live_camera_loop_recovers_without_replacing_session(camera, tmp_path):
    from threading import Event, RLock
    from types import SimpleNamespace
    from app.pi_session import PiCaptureRuntime

    camera.role_settings = {"disconnect_once": str(tmp_path / "disconnected")}
    original_worker = camera._process.pid
    runtime = PiCaptureRuntime.__new__(PiCaptureRuntime)
    runtime.camera = camera
    runtime._stop = Event()
    runtime._lock = RLock()
    runtime._action_logger = None
    runtime.led_only_blocks = False
    runtime.controller = SimpleNamespace(configuration=SimpleNamespace(preview_fps=10.0))
    runtime._poll_drain_if_needed = lambda: None
    session = runtime.capture_session = object()
    frames = []

    def process_frame(frame, **kwargs):
        frames.append(frame)
        runtime._stop.set()

    runtime.process_frame = process_frame
    runtime._camera_loop()

    assert len(frames) == 1
    assert camera._process.pid != original_worker
    assert runtime.capture_session is session
    assert runtime.last_error is None

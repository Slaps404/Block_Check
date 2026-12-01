"""Driver frame starvation must reach the existing session reconnect loop."""
from threading import RLock

import pytest

from capture_runtime import camera_settings_for
from picamera2_adapter import Picamera2Adapter


def test_recovery_state_restores_role_lock_and_live_exposure():
    from camera_calibration import LockedCameraControls
    from test_picamera2_adapter import _adapter, _FakeCamera

    original = _adapter(_FakeCamera())
    original.role_settings = {"block": camera_settings_for("block")}
    original.start_preview(settings=camera_settings_for("block"), size=(640, 480), fps=10.0)
    original._active_mode = "block"
    original._locked_by_mode["block"] = LockedCameraControls(33333, 1.0, (3.08, 1.492))
    original.set_preview_exposure(150000)
    state = original.recovery_state()

    restored = _adapter(_FakeCamera())
    restored.restore_recovery_state(state)

    assert restored._preview_config == original._preview_config
    assert restored.calibration_metadata() == original.calibration_metadata()
    assert restored.role_settings == original.role_settings
    restored.set_preview_exposure(40000)
    assert original._preview_config["controls"]["ExposureTime"] == 150000


class StalledCamera:
    def __init__(self):
        self.pending = False
        self.flushed = False

    def _wait(self, *, wait=None, **kwargs):
        self.pending = True
        # Model the driver API without actually blocking the test forever.
        assert isinstance(wait, float) and 0 < wait <= 10, "unbounded driver wait"
        raise TimeoutError("no camera frames")

    capture_request = _wait
    capture_metadata = _wait

    def create_still_configuration(self, **kwargs):
        return kwargs

    def switch_mode_and_capture_file(self, *args, **kwargs):
        return self._wait(**kwargs)

    def cancel_all_and_flush(self):
        self.pending = False
        self.flushed = True


def adapter_for(camera):
    adapter = Picamera2Adapter.__new__(Picamera2Adapter)
    adapter._camera = camera
    adapter._camera_lock = RLock()
    adapter._active_mode = None
    adapter._denoise_minimal = "minimal"
    return adapter


@pytest.mark.parametrize("operation", ["preview", "still", "calibration"])
def test_stalled_camera_times_out_and_cancels_pending_job(operation, tmp_path):
    camera = StalledCamera()
    adapter = adapter_for(camera)
    with pytest.raises(TimeoutError, match="no camera frames"):
        if operation == "preview":
            adapter.preview_frame()
        elif operation == "still":
            adapter.capture_still(
                tmp_path / "still.png", settings=camera_settings_for("block"),
                size=(640, 480),
            )
        else:
            adapter._discard_metadata(1)
    assert camera.flushed
    assert not camera.pending

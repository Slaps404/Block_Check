"""White-balance calibration: find ColourGains that make a white target neutral."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from white_balance import next_gains, roi_mean_bgr

from test_debug_snap import _illumination, _runtime

# Scene light reflected by a white target, in linear BGR, before the ISP's
# colour gains. Red is weak: the cast seen in the 2026-11-24 57-degree session.
SCENE_BGR = np.array([0.30, 0.42, 0.11])
TRUE_GAINS = (SCENE_BGR[1] / SCENE_BGR[2], SCENE_BGR[1] / SCENE_BGR[0])  # (red, blue)


def _render(gains, size=(120, 160)):
    """Fake ISP: apply (red, blue) gains in linear, then a gamma tone curve."""
    red, blue = gains
    linear = SCENE_BGR * np.array([blue, 1.0, red])
    out = np.clip(255 * (linear / linear.max() * 0.8) ** (1 / 2.2), 0, 255)
    return np.broadcast_to(out.astype(np.uint8), (*size, 3)).copy()


def test_roi_mean_ignores_clipped_and_dark_pixels():
    image = np.full((100, 100, 3), (150, 160, 110), np.uint8)
    image[45:50, 45:55] = 255  # specular highlight
    image[50:55, 45:55] = 2  # slot / shadow
    assert roi_mean_bgr(image, 0.2) == pytest.approx((150, 160, 110))


def test_next_gains_converges_through_a_tone_curve():
    gains = (3.08, 1.492)
    for _ in range(8):
        gains = next_gains(gains, roi_mean_bgr(_render(gains), 0.5))
    assert gains == pytest.approx(TRUE_GAINS, rel=0.02)


def test_next_gains_stays_in_libcamera_range():
    red, blue = next_gains((7.9, 0.6), (250.0, 120.0, 5.0))
    assert 0.5 <= blue <= 8.0 and 0.5 <= red <= 8.0


class _GainCamera:
    """Fake camera whose stills follow settings.colour_gains."""

    def __init__(self):
        self.gains_seen = []

    def start_preview(self, **_kwargs):
        pass

    def preview_frame(self):
        return _render((1.0, 1.0))

    def capture_still(self, path, **kwargs):
        gains = kwargs["settings"].colour_gains
        self.gains_seen.append(gains)
        assert cv2.imwrite(str(path), _render(gains))

    def resume_preview(self):
        pass

    def close(self):
        pass


def test_runtime_white_balance_reports_neutral_gains_and_saves_still(tmp_path):
    camera = _GainCamera()
    with _runtime(tmp_path, camera, illumination=_illumination()) as runtime:
        message = runtime.white_balance()

    red, blue = camera.gains_seen[-1]
    assert (red, blue) == pytest.approx(TRUE_GAINS, rel=0.02)
    assert f"colour_gains=({red:.3f}, {blue:.3f})" in message
    saved = Path(message.splitlines()[-1].split(":", 1)[1].strip())
    assert saved.exists() and "_wb_" in saved.name
    assert list((tmp_path / "captures").rglob("debug-snap-*.png")) == []


class _DarkCamera(_GainCamera):
    def capture_still(self, path, **kwargs):
        assert cv2.imwrite(str(path), np.zeros((120, 160, 3), np.uint8))


def test_runtime_white_balance_reports_a_dark_target_instead_of_help(tmp_path):
    with _runtime(tmp_path, _DarkCamera(), illumination=_illumination()) as runtime:
        with pytest.raises(RuntimeError, match="mostly clipped or dark"):
            runtime.white_balance()


def test_roi_mean_reads_an_off_centre_target():
    image = np.zeros((100, 200, 3), np.uint8)
    image[10:30, 150:190] = (150, 160, 110)  # white cassette, top right
    with pytest.raises(ValueError):
        roi_mean_bgr(image, 0.1)
    assert roi_mean_bgr(image, 0.1, center=(0.85, 0.2)) == pytest.approx((150, 160, 110))


def test_console_white_balance_takes_x_y_and_size():
    from session.console import COMMAND_ARITY

    assert COMMAND_ARITY["white_balance"] == (0, 3)


def test_runtime_white_balance_measures_at_x_y(tmp_path):
    class _CornerCamera(_GainCamera):
        def capture_still(self, path, **kwargs):
            gains = kwargs["settings"].colour_gains
            self.gains_seen.append(gains)
            image = np.zeros((120, 160, 3), np.uint8)
            image[:40, 120:] = _render(gains, size=(40, 40))
            assert cv2.imwrite(str(path), image)

    camera = _CornerCamera()
    with _runtime(tmp_path, camera, illumination=_illumination()) as runtime:
        message = runtime.white_balance("0.875", "0.167", "0.2")

    assert camera.gains_seen[-1] == pytest.approx(TRUE_GAINS, rel=0.02)
    assert "neutral:" in message

"""Checkerboard fitting and angle-specific calibration persistence."""
import json

import cv2
import numpy as np
import pytest

import checkerboard_deskew as calibration
from deskew import DeskewConfigError, apply_deskew


def checkerboard_image():
    image = np.full((540, 620), 255, np.uint8)
    for row in range(9):
        for col in range(11):
            if (row + col) % 2 == 0:
                image[65+row*44:65+(row+1)*44,
                      65+col*44:65+(col+1)*44] = 0
    source = np.float32([[65, 65], [549, 65], [549, 461], [65, 461]])
    tilted = np.float32([[105, 45], [550, 85], [500, 450], [65, 465]])
    return cv2.warpPerspective(image, cv2.getPerspectiveTransform(source, tilted),
                               (620, 540), borderValue=255)


def test_fit_rectifies_actual_tilted_checkerboard():
    image = checkerboard_image()
    config = calibration.fit_checkerboard(image)
    assert config.source_size == (620, 540)
    assert config.raw['matched'] >= 48
    assert config.raw['grid']['pitch_mm'] == 4.0
    assert config.raw['residual_mm']['p95'] < .16
    source = np.float32(config.raw['source_points'])
    target = np.float32(config.raw['target_points_mm'])
    corrected = cv2.perspectiveTransform(source[:, None], config.homography)[:, 0]
    steps = np.linalg.norm(np.diff(corrected, axis=0), axis=1)
    # Consecutive nodes in a row must be 4 mm apart at the output scale.
    target_steps = np.linalg.norm(np.diff(target, axis=0), axis=1)
    assert np.median(steps[np.isclose(target_steps, 4)]) == pytest.approx(
        4 * config.px_per_mm, rel=.03)
    assert apply_deskew(image, config).shape[::-1] == config.output_size


def test_fit_rejects_non_checkerboard():
    with pytest.raises(DeskewConfigError, match='checkerboard'):
        calibration.fit_checkerboard(np.full((540, 620), 100, np.uint8))


def test_saved_board_can_rebuild_missing_features_and_then_reuse(tmp_path, monkeypatch):
    base = tmp_path / 'deskew_grid.json'
    source = tmp_path / 'captured.png'
    cv2.imwrite(str(source), checkerboard_image())
    calibration.save_checkerboard(source, base, '45')
    board, features = calibration.calibration_paths(base, '45.0')
    assert board.exists()
    features.unlink()
    config = calibration.resolve_calibration(base, '45')
    assert features.exists()
    raw = json.loads(features.read_text())
    assert raw['camera_angle'] == '45'
    assert len(raw['source_points']) == raw['matched']

    def unexpected_fit(*args, **kwargs):
        pytest.fail('A saved calibration should be reused')
    monkeypatch.setattr(calibration, 'fit_checkerboard', unexpected_fit)
    cached = calibration.resolve_calibration(base, '45.00')
    np.testing.assert_allclose(cached.homography, config.homography)


def test_other_angle_never_uses_existing_calibration(tmp_path):
    base = tmp_path / 'deskew_grid.json'
    source = tmp_path / 'board.png'
    cv2.imwrite(str(source), checkerboard_image())
    calibration.save_checkerboard(source, base, '45')
    with pytest.raises(DeskewConfigError, match='30'):
        calibration.resolve_calibration(base, '30')


@pytest.mark.parametrize('angle', ['', '../45', 'NaN', 'Infinity'])
def test_checkerboard_requires_numeric_camera_angle(tmp_path, angle):
    with pytest.raises(DeskewConfigError, match='camera angle'):
        calibration.calibration_paths(tmp_path / 'deskew_grid.json', angle)


def test_replacing_board_does_not_reuse_old_features(tmp_path):
    base = tmp_path / 'deskew_grid.json'
    source = tmp_path / 'board.png'
    cv2.imwrite(str(source), checkerboard_image())
    calibration.save_checkerboard(source, base, '45')
    board, features = calibration.calibration_paths(base, '45')
    # A failed replacement must never leave a usable stale transform.
    cv2.imwrite(str(source), np.zeros((540, 620), np.uint8))
    with pytest.raises(DeskewConfigError, match='checkerboard'):
        calibration.save_checkerboard(source, base, '45')
    assert board.exists()
    assert not features.exists()


def test_no_angle_retains_explicit_legacy_config_behavior(tmp_path):
    with pytest.raises(DeskewConfigError, match='grid-deskew'):
        calibration.resolve_calibration(tmp_path / 'missing.json', '')

"""Fit and persist deskew calibrations from angle-labeled checkerboards."""
from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from deskew import DeskewConfig, DeskewConfigError, load_deskew_config


def calibration_paths(base: str | Path, camera_angle: str) -> tuple[Path, Path]:
    """Normalize numeric angle labels so 45 and 45.0 share one calibration."""
    try:
        angle = Decimal(camera_angle.strip())
        if not angle.is_finite() or abs(angle) > 360:
            raise InvalidOperation
    except (InvalidOperation, ValueError):
        raise DeskewConfigError('Enter a numeric camera angle before capturing a checkerboard.')
    label = format(angle.normalize(), 'f') if angle else '0'
    root = Path(base).parent / (Path(base).stem + '_angles') / label
    return root / 'checkerboard.png', root / 'features.json'


def fit_checkerboard(image: np.ndarray) -> DeskewConfig:
    """Detect a regular lattice and fit its 4 mm cells to a flat plane.

    At least 8 by 6 inner intersections must be visible. Detection happens on
    a smoothed preview, while the eventual specimen warp uses original pixels.
    """
    if image is None or image.ndim not in (2, 3):
        raise DeskewConfigError('Could not read the checkerboard image.')
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    shrink = min(1.0, 1024 / max(width, height))
    small = cv2.resize(gray, (round(width * shrink), round(height * shrink)))
    small = cv2.GaussianBlur(small, (5, 5), 1.5)
    flags = (cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_LARGER
             | cv2.CALIB_CB_EXHAUSTIVE)
    found, corners, meta = cv2.findChessboardCornersSBWithMeta(small, (8, 6), flags)
    if not found:
        raise DeskewConfigError(
            'Could not detect the 4 mm checkerboard. Show at least 8 by 6 '
            'inner intersections, keep it flat, and capture again.')
    lattice = corners.reshape(*meta.shape, 2).astype(np.float64)
    lattice *= [width / small.shape[1], height / small.shape[0]]
    # Keep source left/right and top/bottom orientation despite detector ordering.
    direction = lattice[0, -1] - lattice[0, 0]
    if abs(direction[1]) > abs(direction[0]):
        lattice = lattice.transpose(1, 0, 2)
    if lattice[0, -1, 0] < lattice[0, 0, 0]:
        lattice = lattice[:, ::-1]
    if lattice[-1, 0, 1] < lattice[0, 0, 1]:
        lattice = lattice[::-1]
    rows, cols = lattice.shape[:2]
    source = lattice.reshape(-1, 2)
    target = np.float64([[col * 4, row * 4]
                         for row in range(rows) for col in range(cols)])
    H_mm, _ = cv2.findHomography(source, target, 0)
    if H_mm is None or not np.isfinite(H_mm).all():
        raise DeskewConfigError('Cannot fit a stable checkerboard perspective correction.')
    projected = cv2.perspectiveTransform(source[:, None], H_mm)[:, 0]
    errors = np.linalg.norm(projected - target, axis=1)
    residual = dict(zip(('median', 'p95', 'max'),
                        map(float, np.percentile(errors, [50, 95, 100]))))
    if residual['p95'] > .16:
        raise DeskewConfigError(
            f"Checkerboard fit error is {residual['p95']:.3f} mm (limit 0.160 mm). "
            'Keep the board flat and improve focus or lighting, then capture again.')
    horizontal = np.median(np.linalg.norm(np.diff(lattice, axis=1), axis=2))
    vertical = np.median(np.linalg.norm(np.diff(lattice, axis=0), axis=2))
    px_per_mm = float(np.sqrt(horizontal * vertical) / 4)
    H = np.diag([px_per_mm, px_per_mm, 1.0]) @ H_mm
    frame = np.float64([[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]])
    denominators = np.column_stack([frame, np.ones(4)]) @ H[2]
    if np.min(denominators) <= 0 <= np.max(denominators):
        raise DeskewConfigError('Checkerboard fit puts the image across the perspective horizon.')
    mapped = cv2.perspectiveTransform(frame[:, None], H)[:, 0]
    low, high = np.floor(mapped.min(axis=0)), np.ceil(mapped.max(axis=0))
    size = high - low + 1
    if (not np.isfinite(size).all() or np.any(size <= 0)
            or np.any(size > 4 * np.array([width, height]))):
        raise DeskewConfigError('Checkerboard fit would create an implausibly large image.')
    H = np.array([[1, 0, -low[0]], [0, 1, -low[1]], [0, 0, 1]]) @ H
    output_size = tuple(map(int, size))
    raw = dict(homography=H.tolist(), output_size=list(output_size),
               source_size=[width, height], px_per_mm=px_per_mm,
               grid=dict(rows=rows, cols=cols, pitch_mm=4.0),
               matched=len(source), expected=len(source), residual_mm=residual,
               source_points=source.tolist(), target_points_mm=target.tolist(),
               fitted_at=datetime.now(timezone.utc).isoformat())
    return DeskewConfig(H, output_size, (width, height), px_per_mm, raw)


def _atomic_write(path: Path, body: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '-' + uuid4().hex + '.tmp')
    try:
        temporary.write_bytes(body)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def resolve_calibration(base: str | Path, camera_angle: str = '') -> DeskewConfig:
    """Reuse an angle's cache, or derive it from that angle's retained board."""
    if not camera_angle.strip():
        return load_deskew_config(base)
    board, features = calibration_paths(base, camera_angle)
    fingerprint = hashlib.sha256(board.read_bytes()).hexdigest() if board.exists() else None
    if features.exists():
        config = load_deskew_config(features)
        if fingerprint is None or config.raw.get('source_sha256') == fingerprint:
            return config
    if not board.exists():
        raise DeskewConfigError(
            f'No checkerboard saved for camera angle {camera_angle}. '
            'Place the 4 mm board at tissue height and use Capture checkerboard first.')
    config = fit_checkerboard(cv2.imread(str(board)))
    config.raw.update(camera_angle=board.parent.name, source_image=str(board),
                      source_sha256=fingerprint)
    _atomic_write(features, json.dumps(config.raw, indent=2).encode('utf-8'))
    return config


def save_checkerboard(source: str | Path, base: str | Path, camera_angle: str) -> DeskewConfig:
    """Retain the original board and replace that angle's derived features."""
    board, features = calibration_paths(base, camera_angle)
    # Invalidate first so interrupted or failed replacement cannot use an old fit.
    features.unlink(missing_ok=True)
    _atomic_write(board, Path(source).read_bytes())
    return resolve_calibration(base, camera_angle)

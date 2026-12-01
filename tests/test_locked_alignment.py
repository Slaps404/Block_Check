"""Behavior tests for the diagnostic-only locked shared alignment."""

from __future__ import annotations


import cv2
import numpy as np
import pytest


from verify.locked_alignment import (  # noqa: E402
    align_masks,
    radial_normalize_mask,
    transform_mask,
)
from diagnostic_metrics import (  # noqa: E402
    build_specimen_metric_cache,
    score_locked_metrics,
)
from session.preparation import PreparedSpecimen  # noqa: E402
from verify.scorer import score_pair_result_routed  # noqa: E402


def _asymmetric_mask() -> np.ndarray:
    mask = np.zeros((160, 160), dtype=np.uint8)
    cv2.rectangle(mask, (42, 42), (58, 122), 1, -1)
    cv2.rectangle(mask, (42, 104), (112, 122), 1, -1)
    cv2.circle(mask, (95, 58), 10, 1, -1)
    return mask


def test_aligner_recovers_rotated_flipped_mask_at_locked_pose():
    block = _asymmetric_mask()
    slide = transform_mask(block, angle=34.0, flip=True)

    alignment = align_masks(block, slide)

    assert alignment.best_flip is True
    assert min(abs(alignment.best_angle - 34.0), abs(alignment.best_angle - 326.0)) <= 2.0
    assert alignment.align_soft_iou > 0.90
    assert alignment.mask_iou > 0.85


def test_aligner_soft_iou_is_low_for_shape_mismatch():
    block = _asymmetric_mask()
    mismatch = np.zeros_like(block)
    cv2.circle(mismatch, (80, 80), 42, 1, -1)

    alignment = align_masks(block, mismatch)

    assert alignment.align_soft_iou < 0.65


def test_production_selected_metric_matches_diagnostic_locked_recipe():
    block_mask = _asymmetric_mask()
    slide_mask = transform_mask(block_mask, angle=34.0, flip=True)
    block = PreparedSpecimen("block", block_mask, True, "ok")
    slide = PreparedSpecimen("slide", slide_mask, True, "ok")

    production = score_pair_result_routed(block, slide)
    block_cache = build_specimen_metric_cache(block_mask)
    slide_cache = build_specimen_metric_cache(slide_mask)
    alignment = align_masks(block_mask, slide_mask)
    diagnostic = score_locked_metrics(
        block_cache,
        slide_cache,
        alignment.aligned_slide_mask,
    )

    assert production.score == pytest.approx(diagnostic[production.selected_metric])


def test_production_normalization_defaults_to_area_weighted_rms_radius():
    mask = np.zeros((640, 640), dtype=np.uint8)
    cv2.ellipse(mask, (235, 340), (78, 52), 20, 0, 360, 1, -1)
    cv2.ellipse(mask, (405, 325), (72, 50), -15, 0, 360, 1, -1)
    cv2.circle(mask, (600, 70), 12, 1, -1)

    default = radial_normalize_mask(mask)
    rms = radial_normalize_mask(mask, mode="rms")
    maximum = radial_normalize_mask(mask, mode="max")

    assert np.array_equal(default, rms)
    assert not np.array_equal(default, maximum)


def _place(mask: np.ndarray, matrix: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    return (cv2.warpAffine(
        mask, matrix, (shape[1], shape[0]), flags=cv2.INTER_NEAREST
    ) > 0).astype(np.uint8)


def test_slide_to_block_matrix_maps_slide_pixels_onto_block_frame():
    from verify.locked_alignment import slide_to_block_matrix

    shape = _asymmetric_mask()
    block = _place(shape, np.array([[2.0, 0.0, 300.0], [0.0, 2.0, 120.0]]), (700, 900))
    slide_pose = cv2.getRotationMatrix2D((80.0, 80.0), 57.0, 1.3)
    slide_pose[:, 2] += (500.0, 260.0)
    slide = _place(np.fliplr(shape).copy(), slide_pose, (900, 1200))

    alignment = align_masks(block, slide)
    matrix = slide_to_block_matrix(block, slide, alignment)
    mapped = _place(slide, matrix, block.shape)

    overlap = np.count_nonzero(mapped & block)
    union = np.count_nonzero(mapped | block)
    assert overlap / union > 0.85

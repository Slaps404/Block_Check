"""Known-distribution checks for the offline lighting diagnostic."""

import numpy as np
import pytest

from tools.visual_audit.compare_gcnr import gcnr, region_masks


def test_identical_distributions_have_zero_separation():
    assert gcnr(np.array([10, 20]), np.array([10, 20, 10, 20])) == 0


def test_disjoint_distributions_have_perfect_separation():
    assert gcnr(np.array([0, 0]), np.array([255, 255])) == 1


def test_partial_overlap_uses_normalized_probability_mass():
    assert gcnr(np.array([0, 0, 255, 255]), np.array([0, 0, 0, 255])) == 0.25


@pytest.mark.parametrize('values', [[], [-1], [256], [float('nan')]])
def test_invalid_samples_are_rejected(values):
    with pytest.raises(ValueError):
        gcnr(np.array(values), np.array([50]))


def test_regions_scale_to_native_image_and_reject_overlap():
    regions = {'reference_size': [10, 10],
               'tissue': [[[1, 1], [3, 1], [3, 3], [1, 3]]],
               'background': [[[6, 6], [8, 6], [8, 8], [6, 8]]]}
    tissue, background = region_masks((100, 100), regions)
    assert tissue[20, 20] and background[70, 70]
    assert not tissue[70, 70] and not background[20, 20]
    regions['background'] = regions['tissue']
    with pytest.raises(ValueError, match='overlap'):
        region_masks((100, 100), regions)

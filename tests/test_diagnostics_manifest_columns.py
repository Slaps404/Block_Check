"""Tests for pair_diagnostics manifest-column preference (TDD).

When set_id / block_tissue / slide_tissue are present on the row (from the
new v2 manifest), _diagnostic_label must use those directly.
When they are absent, the existing filename-regex fallback must still work.
"""
from __future__ import annotations

import pytest

from pair_diagnostics import _diagnostic_label_from_row

_V2 = "images/pi_images_v2/"
_V1 = "images/pi_images/"


@pytest.mark.parametrize("block_path, slide_path, ids, expected", [
    # Manifest-column path (v2 opaque filenames)
    (_V2 + "capture_001.jpg", _V2 + "capture_002.jpg",
     ("set_01", "set_01", "lung", "lung"), "true_pair"),
    (_V2 + "capture_001.jpg", _V2 + "capture_002.jpg",
     ("set_01", "set_02", "lung", "lung"), "wrong_pair"),
    (_V2 + "capture_001.jpg", _V2 + "capture_002.jpg",
     ("set_01", "set_02", "lung", "esophagus"), "wrong_pair"),
    # Filename-regex fallback (v1 structured names, no manifest columns)
    (_V1 + "set_01_block_silhouette_lung_HE_wt_W01.jpg", _V1 + "set_01_slide_lung_HE_wt_W01.jpg",
     (None, None, None, None), "true_pair"),
    (_V1 + "set_01_block_silhouette_lung_HE_wt_W01.jpg", _V1 + "set_02_slide_lung_HE_wt_W02.jpg",
     (None, None, None, None), "wrong_pair"),
    (_V1 + "set_01_block_silhouette_lung_HE_wt_W01.jpg", _V1 + "set_02_slide_liver_HE_wt_W02.jpg",
     (None, None, None, None), "wrong_pair"),
], ids=[
    "manifest-true", "manifest-same-tissue", "manifest-cross-tissue",
    "filename-true", "filename-same-tissue", "filename-cross-tissue",
])
def test_diagnostic_label_from_row(block_path, slide_path, ids, expected):
    block_set_id, slide_set_id, block_tissue, slide_tissue = ids
    label = _diagnostic_label_from_row(
        block_path=block_path,
        slide_path=slide_path,
        block_set_id=block_set_id,
        slide_set_id=slide_set_id,
        block_tissue=block_tissue,
        slide_tissue=slide_tissue,
    )
    assert label == expected

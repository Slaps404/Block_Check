"""Tests for block ROI masking."""
from __future__ import annotations

import numpy as np

import block.roi_mask as block_roi_mask
from constants import BLOCK_HOLDER_DILATE_PX
from block.roi_mask import (
    find_cassette_bbox,
    find_cassette_window,
    keep_components_in_window,
    expand_window_for_segmentation,
    window_relative_to_crop,
)


def test_window_masked_clips_to_cassette_window(monkeypatch):
    gray = np.zeros((10, 10), dtype=np.uint8)
    mask = np.full((10, 10), 255, dtype=np.uint8)

    monkeypatch.setattr(block_roi_mask, "find_cassette_window", lambda _gray: (1, 1, 6, 6))

    out = block_roi_mask.window_masked(gray, mask)

    assert np.count_nonzero(out) == 36
    assert out[1:7, 1:7].min() == 255
    assert out[:1, :].max() == 0
    assert out[:, :1].max() == 0


# --- clip_components_in_window: connectivity-aware clip --------------------
# The hard rectangle clip amputates tissue tips that poke past the inset line.
# A component-aware clip keeps any component that is mostly inside the window
# (so a straddling tissue piece is kept WHOLE, tail included) while still
# dropping isolated specks that sit fully outside. Window is (x, y, w, h);
# the inside region is rows y:y+h, cols x:x+w.


def test_straddling_component_kept_whole_including_outside_tail():
    """A component >= frac inside the window is kept entirely, tail and all."""
    mask = np.zeros((20, 20), dtype=np.uint8)
    # cols 3..12 (10 wide): 7 cols inside window (3..9), 3 cols outside (10..12).
    mask[5:9, 3:13] = 255
    window = (0, 0, 10, 20)  # left half

    out = keep_components_in_window(mask, window, 0.5)

    assert np.array_equal(out, mask), "mostly-inside component was not kept whole"


def test_fully_outside_component_dropped():
    """An isolated speck wholly outside the window is removed."""
    mask = np.zeros((20, 20), dtype=np.uint8)
    mask[5:9, 12:16] = 255  # entirely right of the window (cols 0..9)
    window = (0, 0, 10, 20)

    out = keep_components_in_window(mask, window, 0.5)

    assert np.count_nonzero(out) == 0, "fully-outside speck survived the clip"


def test_mostly_outside_component_dropped():
    """A component with < frac of its area inside the window is removed."""
    mask = np.zeros((20, 20), dtype=np.uint8)
    # cols 7..16 (10 wide): 3 cols inside (7..9), 7 outside -> 30% inside.
    mask[5:9, 7:17] = 255
    window = (0, 0, 10, 20)

    out = keep_components_in_window(mask, window, 0.5)

    assert np.count_nonzero(out) == 0, "mostly-outside component was kept"


def test_passthrough_when_window_none():
    """No window found -> mask is returned unchanged."""
    mask = np.zeros((20, 20), dtype=np.uint8)
    mask[5:9, 3:13] = 255

    out = keep_components_in_window(mask, None, 0.5)

    assert np.array_equal(out, mask)


def test_expand_window_for_segmentation_adds_buffer_and_clamps():
    window = (100, 100, 200, 100)
    expanded = expand_window_for_segmentation(window, (500, 500), buffer_frac=0.20)

    assert expanded == (60, 80, 280, 140)


def test_window_relative_to_crop_maps_inner_bbox():
    inner = (100, 100, 200, 100)
    crop = (60, 80, 280, 140)

    assert window_relative_to_crop(inner, crop) == (40, 20, 200, 100)


def test_find_cassette_bbox_is_full_blob_window_is_inset():
    """Full cassette bbox is the dark blob; window insets that bbox."""
    gray = np.full((200, 200), 220, dtype=np.uint8)
    gray[40:160, 30:170] = 40  # dark cassette body

    bbox = find_cassette_bbox(gray)
    window = find_cassette_window(gray)

    assert bbox is not None and window is not None
    bx, by, bw, bh = bbox
    wx, wy, ww, wh = window
    assert bx <= wx and by <= wy
    assert bx + bw >= wx + ww and by + bh >= wy + wh
    assert bw > ww and bh > wh


# --- black capture holder ---------------------------------------------------
# The block rig's black L-shaped holder (left fence + bottom ledge) touches the
# image border. Otsu must split backlight vs cassette, not holder vs the rest,
# and the holder must not join the cassette blob. Edges that touch the holder
# lose up to BLOCK_HOLDER_DILATE_PX to its edge dilation.

_TOL = BLOCK_HOLDER_DILATE_PX + 2


def _holder_scene(cassette_gray: int) -> np.ndarray:
    gray = np.full((300, 400), 255, dtype=np.uint8)  # backlight
    gray[60:240, 100:340] = cassette_gray  # cassette
    gray[40:300, 60:100] = 0  # left fence, touches the cassette
    gray[240:300, 0:400] = 0  # bottom ledge, touches every border
    return gray


def test_find_cassette_bbox_excludes_border_touching_black_holder():
    gray = _holder_scene(cassette_gray=150)

    bbox = find_cassette_bbox(gray, value=gray.copy())

    assert bbox is not None
    x, y, w, h = bbox
    assert abs(x - 100) <= _TOL and abs(y - 60) <= _TOL
    assert abs(w - 240) <= _TOL and abs(h - 180) <= _TOL


def test_find_cassette_bbox_finds_pale_cassette_beside_black_holder():
    """A white cassette is darker than backlight but far brighter than holder."""
    gray = _holder_scene(cassette_gray=225)
    rng = np.random.default_rng(0)
    gray[60:240, 100:340] = rng.integers(215, 236, (180, 240), dtype=np.uint8)

    bbox = find_cassette_bbox(gray, value=gray.copy())

    assert bbox is not None
    x, y, w, h = bbox
    assert abs(x - 100) <= _TOL and abs(y - 60) <= _TOL
    assert abs(w - 240) <= _TOL and abs(h - 180) <= _TOL


def test_dark_tissue_inside_cassette_is_not_treated_as_holder():
    """Near-black tissue does not touch the border, so it stays in the blob."""
    gray = np.full((300, 400), 255, dtype=np.uint8)
    gray[60:240, 100:340] = 150
    gray[120:180, 180:260] = 0  # dense tissue

    assert find_cassette_bbox(gray, value=gray.copy()) == find_cassette_bbox(gray)

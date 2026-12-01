"""Faint tissue on blue paraffin (iteration 079).

Thin tissue strands under blue wax read only slightly less blue (higher Lab b)
and slightly darker than the wax around them. They carry no brown chroma and
no dark core, so the brown/dark gates and the seeded halo grow find nothing.
The faint gate compares each window pixel against the local wax background:
higher Lab b and not brighter. White cassette slots are less blue but brighter,
so the brightness clause keeps them out.
"""
from __future__ import annotations

import numpy as np

from verify.segmentation import _brown_hsv_block_mask

_WINDOW = (100, 100, 600, 400)
_BLUE_WAX = (204, 147, 51)    # BGR, sampled from Training blue wax
_STRAND = (160, 132, 64)      # BGR, sampled from a faint strand (Lab b +17)
_PALE_WAX = (240, 226, 218)  # low-sat, faintly blue (Lab b 120)


def _scene(wax: tuple[int, int, int]) -> np.ndarray:
    bgr = np.empty((600, 800, 3), dtype=np.uint8)
    bgr[:] = wax
    # Wax brightness drifts across the window, as with the real backlight.
    ramp = np.linspace(0.85, 1.05, 800)[None, :, None]
    return np.clip(bgr * ramp, 0, 255).astype(np.uint8)


def _add_strand(bgr: np.ndarray, color: tuple[int, int, int]) -> None:
    bgr[280:320, 200:600] = color  # 40 x 400 px strand inside the window


def test_faint_strand_on_blue_wax_is_masked():
    bgr = _scene(_BLUE_WAX)
    _add_strand(bgr, _STRAND)

    out = _brown_hsv_block_mask(bgr, window=_WINDOW)

    assert out[300, 400] == 255, "faint strand on blue wax was missed"
    assert out[200, 400] == 0, "plain blue wax was masked"


def test_bright_less_blue_slot_on_blue_wax_is_not_masked():
    """A cassette slot (white backlight) is less blue but brighter than wax."""
    bgr = _scene(_BLUE_WAX)
    _add_strand(bgr, _STRAND)
    bgr[150:450, 640:660] = (250, 240, 220)  # bright slot bar inside window

    out = _brown_hsv_block_mask(bgr, window=_WINDOW)

    assert out[300, 650] == 0, "bright cassette slot was masked as tissue"


def test_faint_gate_does_not_fire_on_pale_wax():
    bgr = _scene(_PALE_WAX)
    _add_strand(bgr, (212, 214, 212))  # Lab b +9, darker, no brown chroma

    out = _brown_hsv_block_mask(bgr, window=_WINDOW)

    assert not np.any(out)


def test_faint_patch_touching_window_edge_is_not_masked():
    """Cassette frame shading steps are cut by the window edge; strands are not."""
    bgr = _scene(_BLUE_WAX)
    _add_strand(bgr, _STRAND)
    bgr[440:520, 300:330] = _STRAND  # crosses the window's bottom edge (y=500)

    out = _brown_hsv_block_mask(bgr, window=_WINDOW)

    assert out[300, 400] == 255
    assert out[480, 315] == 0, "edge-touching faint patch was masked"


def test_faint_strand_crossing_window_edge_into_interior_is_kept():
    """Real strands can run out past the window; they still reach deep inside."""
    bgr = _scene(_BLUE_WAX)
    bgr[60:320, 380:420] = _STRAND  # from above the window top (y=100) to deep inside

    out = _brown_hsv_block_mask(bgr, window=_WINDOW)

    assert out[250, 400] == 255, "deep strand touching the window edge was dropped"

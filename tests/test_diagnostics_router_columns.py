"""Diagnostic CSV must carry the exact production router signal.

Diagnostics once reconstructed routing from a bounding-box-fit column and
flipped set_002 lungs to the wrong metric. This locks the row's
router_size_signal, selected_metric and score to the production routed scorer.
"""
from __future__ import annotations

import csv
from pathlib import Path

import pytest

import pair_diagnostics
from pair_diagnostics import run_selected_pairs_diagnostic
from verify.scorer import score_pair_result_routed

_IMAGES = Path(__file__).resolve().parent.parent / "images" / "pi_images_v3"
_BLOCK_002 = _IMAGES / "block_002_lungs_NAIVE_01_HE.png"
_SLIDE_002 = _IMAGES / "slide_002_lungs_NAIVE_01_HE.png"


@pytest.mark.skipif(
    not (_BLOCK_002.exists() and _SLIDE_002.exists()),
    reason="pi_images_v3 set_002 images not found (gitignored, local-only fixtures)",
)
def test_router_columns_match_production_routed_scorer(monkeypatch, tmp_path):
    # Capture the specimens the diagnostic prepares so they are not prepared twice.
    prepared: dict[str, object] = {}
    real_prepare = pair_diagnostics.prepare_specimen

    def _capturing_prepare(path, role):
        prepared[role] = real_prepare(path, role=role)
        return prepared[role]

    monkeypatch.setattr(pair_diagnostics, "prepare_specimen", _capturing_prepare)
    out = tmp_path / "diag.csv"
    run_selected_pairs_diagnostic([(_BLOCK_002, _SLIDE_002)], out)

    with open(out, newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    row = rows[0]

    expected = score_pair_result_routed(prepared["block"], prepared["slide"])
    assert row["router_size_signal"] == f"{expected.router_size_signal:.4f}"
    assert row["selected_metric"] == expected.selected_metric
    assert row["score"] == f"{expected.score:.4f}"

    # set_002 lungs is the exact case the old reconstruction got wrong.
    assert expected.selected_metric == "mask_iou"
    assert abs(expected.router_size_signal - 0.0535) < 0.01

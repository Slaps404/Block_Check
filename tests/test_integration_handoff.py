"""TDD for the #249 diagnostic-side Hybrid integration handoff emitter.

`tools/scoring_diagnostics/integration_handoff.py` serializes an
already-selected `Architecture` + its calibration evidence (objects #242's
tooling already computes) into one versioned JSON artifact. Building it must
never touch images, the accurate matcher, or manifest loading -- see
`test_building_handoff_never_touches_image_preparation_or_scoring` below --
so adding the emitter cannot change any existing #242 analysis result.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from candidate_retrieval_analysis import (
    Architecture,
    ArchitectureKind,
    BandEvaluation,
    VetoCalibration,
)
from integration_handoff import (
    HANDOFF_SCHEMA_VERSION,
    PROOF_OF_CONCEPT_STATUS,
    REQUIRED_FALLBACK_IDS,
    build_integration_handoff,
    write_integration_handoff,
)
from retrieval.invariant_descriptors import descriptor_catalog


def _architecture():
    spec = descriptor_catalog()[0]
    return spec, Architecture(ArchitectureKind.INDIVIDUAL, spec.name, (spec.name,))


def _build(**overrides):
    spec, architecture = _architecture()
    kwargs = dict(
        architecture=architecture,
        descriptor_catalog=descriptor_catalog(),
        candidate_band_thresholds={spec.name: 0.2},
        veto=VetoCalibration(True, 0.3, ("W::S1",), (), "safe REVIEW-only veto"),
        candidate_evidence=BandEvaluation(8, 7, (1, 2, 3), ("W::S9",)),
        efficiency={
            "observed_runtime": 1.23, "estimated_runtime": 0.98,
            "full_comparison_reduction": 0.65,
        },
        known_misses=["W::S9"],
        weak_stratum={"field": "tissue", "group": "esophagus", "coverage": 0.7},
        provenance={
            "manifest_path": "manifest.csv", "manifest_hash": "c" * 64,
            "code_revision": "abc123", "implementation_hashes": {"scorer": "hash"},
        },
        calibration_run_id="run-42",
    )
    kwargs.update(overrides)
    return build_integration_handoff(**kwargs), spec


# --------------------------------------------------------------------------
# Field-by-field schema contract
# --------------------------------------------------------------------------


def test_handoff_carries_the_full_schema_contract():
    handoff, spec = _build()
    catalog_names = {item.name for item in descriptor_catalog()}
    assert len(catalog_names) > 1, "fixture assumes more than one catalog descriptor"

    # Only descriptors the architecture references make it into the recipe.
    recipe = handoff["descriptor_recipe"]
    assert [(entry["name"], entry["version"]) for entry in recipe] == [
        (spec.name, spec.version)
    ]
    assert isinstance(handoff["schema_version"], int)
    assert set(handoff["required_fallbacks"]) == set(REQUIRED_FALLBACK_IDS)
    assert "not_production_approved" in handoff["status"]
    assert handoff["candidate_evidence"]["mean_candidate_count"] == pytest.approx(2.0)

    expected = {
        "schema_version": HANDOFF_SCHEMA_VERSION,
        "architecture": {"kind": "individual", "name": spec.name, "methods": [spec.name]},
        "candidate_band_thresholds": {spec.name: 0.2},
        "veto": {"enabled": True, "threshold": 0.3, "reason": "safe REVIEW-only veto"},
        "candidate_evidence": {
            "p95_candidate_count": 3,
            "max_candidate_count": 3,
            "observed_runtime_seconds": 1.23,
            "estimated_runtime_seconds": 0.98,
            "full_comparison_reduction": 0.65,
        },
        "known_misses": ["W::S9"],
        "weak_stratum": {"field": "tissue", "group": "esophagus", "coverage": 0.7},
        "provenance": {
            "manifest_path": "manifest.csv",
            "manifest_hash": "c" * 64,
            "code_revision": "abc123",
            "implementation_hashes": {"scorer": "hash"},
            "calibration_run_id": "run-42",
        },
        "status": PROOF_OF_CONCEPT_STATUS,
    }
    for key, value in expected.items():
        if key in {"candidate_evidence", "provenance"}:  # checked as subsets
            assert {k: handoff[key][k] for k in value} == value, key
        else:
            assert handoff[key] == value, key


def test_handoff_weak_stratum_is_null_when_none_provided():
    handoff, _spec = _build(weak_stratum=None)
    assert handoff["weak_stratum"] is None


def test_handoff_is_json_serializable_round_trip(tmp_path):
    handoff, _spec = _build()
    path = tmp_path / "handoff.json"
    write_integration_handoff(path, handoff)
    assert json.loads(path.read_text(encoding="utf-8")) == handoff


def test_write_integration_handoff_writes_atomically(tmp_path, monkeypatch):
    """F10 (#249 review): must use `session.atomic_io.atomic_json`, not a
    plain `write_text`, so a crash/power-loss mid-write can never leave a
    truncated handoff at the path production's loader reads from."""
    import integration_handoff

    calls = []
    monkeypatch.setattr(
        integration_handoff,
        "atomic_json",
        lambda path, value: calls.append((path, value)),
    )
    handoff, _spec = _build()
    path = tmp_path / "handoff.json"
    write_integration_handoff(path, handoff)
    assert len(calls) == 1
    written_path, written_value = calls[0]
    assert Path(written_path) == path
    assert written_value == handoff


# --------------------------------------------------------------------------
# Emitting the handoff must not change any existing #242 analysis result
# --------------------------------------------------------------------------


def test_building_handoff_never_touches_image_preparation_or_scoring(monkeypatch):
    def _fail(*_args, **_kwargs):
        pytest.fail("building the handoff touched image preparation or scoring")

    monkeypatch.setattr("retrieval_evidence.prepare_specimen", _fail)
    monkeypatch.setattr("retrieval_evidence.build_locked_score_cache", _fail)
    monkeypatch.setattr("retrieval_evidence.score_routed_caches", _fail)
    handoff, _spec = _build()
    assert handoff["schema_version"] == HANDOFF_SCHEMA_VERSION

"""TDD for the #249 Hybrid Configuration loader/validator (production side).

CONTEXT.md "Hybrid Configuration": missing or incompatible configuration
must prevent Hybrid startup, loudly. `code/retrieval/hybrid_configuration.py`
is the pure parser (`parse_hybrid_configuration`) plus its thin file-reading
shell (`load_hybrid_configuration`); this module never imports
`tools/scoring_diagnostics` (see `tests/test_architecture_boundaries.py`).

#245/#242: the curated calibration manifest and real handoff do not exist
yet, so every test here uses a synthetic handoff built from the SAME
production descriptor catalog and implementation-hash helper the loader
itself calls -- proving the loader's OWN contract, not a value that merely
matches a hardcoded expectation.
"""
from __future__ import annotations

import json
import math

import pytest

from retrieval.hybrid_configuration import (
    HYBRID_CONFIGURATION_SCHEMA_VERSION,
    REQUIRED_FALLBACK_IDS,
    HybridConfigurationError,
    current_implementation_hashes,
    known_descriptor_names,
    load_hybrid_configuration,
    parse_hybrid_configuration,
)
from retrieval.hybrid_configuration import _ALLOWED_HANDOFF_STATUSES, _ARCHITECTURE_KINDS
from retrieval.invariant_descriptors import descriptor_catalog

from integration_handoff import (
    HANDOFF_SCHEMA_VERSION,
    PROOF_OF_CONCEPT_STATUS,
    build_integration_handoff,
    write_integration_handoff,
)
from integration_handoff import REQUIRED_FALLBACK_IDS as DIAGNOSTIC_REQUIRED_FALLBACK_IDS
from candidate_retrieval_analysis import (
    Architecture,
    ArchitectureKind,
    BandEvaluation,
    VetoCalibration,
)


def _real_descriptor_spec():
    return descriptor_catalog()[0]


def _recipe_entry(spec):
    return {
        "name": spec.name, "version": spec.version, "dimension": spec.dimension,
        "comparison": spec.comparison, "prior_evidence": spec.prior_evidence,
    }


def _valid_payload() -> dict:
    spec = _real_descriptor_spec()
    return {
        "schema_version": HYBRID_CONFIGURATION_SCHEMA_VERSION,
        "architecture": {"kind": "individual", "name": spec.name, "methods": [spec.name]},
        "descriptor_recipe": [_recipe_entry(spec)],
        "candidate_band_thresholds": {spec.name: 0.1},
        "veto": {"enabled": False, "threshold": None, "reason": "disabled: no safe threshold"},
        "candidate_evidence": {
            "mean_candidate_count": 2.0, "median_candidate_count": 2.0,
            "p95_candidate_count": 3, "max_candidate_count": 4,
            "observed_runtime_seconds": 0.02, "estimated_runtime_seconds": 0.02,
            "full_comparison_reduction": 0.6,
        },
        "known_misses": ["W::S3"],
        "weak_stratum": {"field": "tissue", "group": "lung", "coverage": 0.8},
        "required_fallbacks": list(REQUIRED_FALLBACK_IDS),
        "provenance": {
            "manifest_path": "retrieval_manifest.csv", "manifest_hash": "a" * 64,
            "code_revision": "deadbeef",
            "implementation_hashes": current_implementation_hashes(),
            "calibration_run_id": "run-1",
        },
        "status": "proof_of_concept_not_production_approved",
    }


def _parse(payload):
    return parse_hybrid_configuration(
        payload,
        known_descriptor_names=known_descriptor_names(),
        current_implementation_hashes=current_implementation_hashes(),
    )


def _two_real_descriptor_specs():
    specs = descriptor_catalog()[:2]
    assert len(specs) >= 2, "fixture assumes at least two catalog descriptors"
    return specs


def _fusion_payload() -> dict:
    """A FUSION-kind payload: thresholds are keyed by the literal "fusion",
    never by the individual method names (`candidate_retrieval_analysis
    ._threshold_keys`) -- used to prove F2's per-kind invariant is actually
    kind-aware rather than blindly requiring one threshold per method name.
    """
    spec_a, spec_b = _two_real_descriptor_specs()
    payload = _valid_payload()
    payload["architecture"] = {
        "kind": "fusion", "name": "equal_rank_fusion", "methods": [spec_a.name, spec_b.name],
    }
    payload["descriptor_recipe"] = [_recipe_entry(spec_a), _recipe_entry(spec_b)]
    payload["candidate_band_thresholds"] = {"fusion": 0.1}
    return payload


def _union_payload() -> dict:
    """A UNION-kind payload: thresholds ARE keyed by every method name
    (unlike FUSION), per `candidate_retrieval_analysis._threshold_keys`.
    """
    spec_a, spec_b = _two_real_descriptor_specs()
    payload = _valid_payload()
    payload["architecture"] = {
        "kind": "union", "name": "candidate_union", "methods": [spec_a.name, spec_b.name],
    }
    payload["descriptor_recipe"] = [_recipe_entry(spec_a), _recipe_entry(spec_b)]
    payload["candidate_band_thresholds"] = {spec_a.name: 0.1, spec_b.name: 0.2}
    return payload


# --------------------------------------------------------------------------
# Constant-drift binding: production-side vocabulary vs diagnostic-side
# --------------------------------------------------------------------------


def test_diagnostic_and_production_constants_agree():
    assert HANDOFF_SCHEMA_VERSION == HYBRID_CONFIGURATION_SCHEMA_VERSION
    assert set(DIAGNOSTIC_REQUIRED_FALLBACK_IDS) == set(REQUIRED_FALLBACK_IDS)
    assert _ARCHITECTURE_KINDS == frozenset(kind.value for kind in ArchitectureKind)
    assert _ALLOWED_HANDOFF_STATUSES == frozenset({PROOF_OF_CONCEPT_STATUS})


# --------------------------------------------------------------------------
# Pure parser: valid payloads
# --------------------------------------------------------------------------


def test_parse_valid_synthetic_handoff_returns_hybrid_configuration():
    config = _parse(_valid_payload())
    spec = _real_descriptor_spec()
    assert config.schema_version == HYBRID_CONFIGURATION_SCHEMA_VERSION
    assert config.architecture_kind == "individual"
    assert config.architecture_methods == (spec.name,)
    assert config.candidate_band_thresholds == {spec.name: 0.1}
    assert config.veto.enabled is False
    assert config.veto.threshold is None
    assert config.candidate_evidence.p95_candidate_count == 3
    assert config.known_misses == ("W::S3",)
    assert config.weak_stratum.field == "tissue"
    assert set(REQUIRED_FALLBACK_IDS) <= set(config.required_fallbacks)
    assert config.provenance.calibration_run_id == "run-1"
    assert config.status == "proof_of_concept_not_production_approved"


def test_union_kind_accepts_a_threshold_per_method_name():
    config = _parse(_union_payload())
    assert config.architecture_kind == "union"


def test_fusion_kind_accepts_a_single_fusion_threshold_not_per_method_names():
    """F2 "verify before enforcing": `candidate_retrieval_analysis
    ._threshold_keys` keys a FUSION architecture's thresholds by the literal
    "fusion", never by its member method names -- a rule that required a
    threshold per `architecture.methods` name would wrongly reject this
    valid, actually-emitted handoff shape.
    """
    config = _parse(_fusion_payload())
    assert config.architecture_kind == "fusion"
    assert config.candidate_band_thresholds == {"fusion": 0.1}


def test_veto_enabled_with_finite_positive_threshold_is_accepted():
    payload = _valid_payload()
    payload["veto"] = {"enabled": True, "threshold": 0.3, "reason": "on"}
    config = _parse(payload)
    assert config.veto.enabled is True
    assert config.veto.threshold == 0.3


# --------------------------------------------------------------------------
# Emitter -> loader round trip (the actual production/diagnostic seam)
# --------------------------------------------------------------------------


def test_synthetic_handoff_round_trips_emitter_to_loader(tmp_path):
    spec = _real_descriptor_spec()
    architecture = Architecture(ArchitectureKind.INDIVIDUAL, spec.name, (spec.name,))
    veto = VetoCalibration(False, None, (), (), "disabled: synthetic")
    candidate_evidence = BandEvaluation(10, 10, (1, 2, 2, 3), ())
    provenance = {
        "manifest_path": "retrieval_manifest.csv", "manifest_hash": "b" * 64,
        "code_revision": "cafebabe",
        "implementation_hashes": current_implementation_hashes(),
    }
    handoff = build_integration_handoff(
        architecture=architecture,
        descriptor_catalog=descriptor_catalog(),
        candidate_band_thresholds={spec.name: 0.15},
        veto=veto,
        candidate_evidence=candidate_evidence,
        efficiency={
            "observed_runtime": 0.5, "estimated_runtime": 0.4,
            "full_comparison_reduction": 0.7,
        },
        known_misses=["W::S9"],
        weak_stratum=None,
        provenance=provenance,
        calibration_run_id="run-xyz",
    )
    path = tmp_path / "handoff.json"
    write_integration_handoff(path, handoff)

    config = load_hybrid_configuration(path)

    assert config.architecture_name == spec.name
    assert config.architecture_methods == (spec.name,)
    assert config.candidate_band_thresholds == {spec.name: 0.15}
    assert (
        config.candidate_evidence.mean_candidate_count
        == candidate_evidence.mean_candidate_count
    )
    assert config.known_misses == ("W::S9",)
    assert config.weak_stratum is None
    assert config.provenance.calibration_run_id == "run-xyz"
    assert config.status == "proof_of_concept_not_production_approved"


# --------------------------------------------------------------------------
# Missing file / malformed JSON
# --------------------------------------------------------------------------


def test_load_missing_file_raises_hybrid_configuration_error(tmp_path):
    missing = tmp_path / "nope.json"
    with pytest.raises(HybridConfigurationError) as exc_info:
        load_hybrid_configuration(missing)
    assert str(missing) in str(exc_info.value)


def test_load_malformed_json_raises_hybrid_configuration_error(tmp_path):
    path = tmp_path / "handoff.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(HybridConfigurationError) as exc_info:
        load_hybrid_configuration(path)
    assert "not valid JSON" in str(exc_info.value)


def test_load_truncated_json_raises_hybrid_configuration_error(tmp_path):
    path = tmp_path / "handoff.json"
    full = json.dumps(_valid_payload())
    path.write_text(full[: len(full) // 2], encoding="utf-8")
    with pytest.raises(HybridConfigurationError):
        load_hybrid_configuration(path)


# --------------------------------------------------------------------------
# Schema version mismatch: names both expected and found
# --------------------------------------------------------------------------


@pytest.mark.parametrize("bad_version", [0, 2, 999])
def test_wrong_schema_version_names_expected_and_found(bad_version):
    payload = _valid_payload()
    payload["schema_version"] = bad_version
    with pytest.raises(HybridConfigurationError) as exc_info:
        _parse(payload)
    message = str(exc_info.value)
    assert str(HYBRID_CONFIGURATION_SCHEMA_VERSION) in message
    assert str(bad_version) in message


# --------------------------------------------------------------------------
# Unknown fields are tolerated (forward compatibility)
# --------------------------------------------------------------------------


def test_unknown_top_level_field_is_tolerated_not_rejected():
    payload = _valid_payload()
    payload["a_future_diagnostic_field_not_yet_defined"] = {"anything": 1}
    config = _parse(payload)
    assert config.extra_fields["a_future_diagnostic_field_not_yet_defined"] == {"anything": 1}


def test_unknown_nested_veto_field_is_tolerated_not_rejected():
    payload = _valid_payload()
    payload["veto"]["a_future_field"] = "ignored"
    config = _parse(payload)
    assert config.veto.enabled is False


def test_missing_candidate_evidence_runtime_fields_are_tolerated_as_optional():
    """observed/estimated runtime and full_comparison_reduction are legitimately
    optional: `retrieval_evidence._efficiency_summary` can genuinely have no
    runtime measurement, unlike the always-computed count fields."""
    payload = _valid_payload()
    del payload["candidate_evidence"]["observed_runtime_seconds"]
    del payload["candidate_evidence"]["estimated_runtime_seconds"]
    del payload["candidate_evidence"]["full_comparison_reduction"]
    config = _parse(payload)
    assert config.candidate_evidence.observed_runtime_seconds is None
    assert config.candidate_evidence.estimated_runtime_seconds is None
    assert config.candidate_evidence.full_comparison_reduction is None


# --------------------------------------------------------------------------
# Every malformed payload raises HybridConfigurationError naming the problem
# --------------------------------------------------------------------------


def test_hybrid_configuration_error_no_longer_subclasses_value_error():
    """F1: malformed payloads must surface as HybridConfigurationError, never
    a bare ValueError/TypeError from an unguarded coercion."""
    assert not issubclass(HybridConfigurationError, ValueError)
    assert issubclass(HybridConfigurationError, Exception)


_SPEC_NAME = _real_descriptor_spec().name
_SPEC_A_NAME = _two_real_descriptor_specs()[0].name
_REQUIRED_TOP_LEVEL = (
    "architecture", "descriptor_recipe", "candidate_band_thresholds", "veto",
    "candidate_evidence", "known_misses", "weak_stratum", "required_fallbacks",
    "provenance", "status",
)
_EVIDENCE_COUNTS = (
    "mean_candidate_count", "median_candidate_count",
    "p95_candidate_count", "max_candidate_count",
)


def _set(*path, value):
    def mutate(payload):
        target = payload
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
    return mutate


def _del(*path):
    def mutate(payload):
        target = payload
        for key in path[:-1]:
            target = target[key]
        del target[path[-1]]
    return mutate


def _union_missing_spec_a(payload):
    payload.clear()
    payload.update(_union_payload())
    del payload["candidate_band_thresholds"][_SPEC_A_NAME]


def _fusion_without_thresholds(payload):
    payload.clear()
    payload.update(_fusion_payload())
    payload["candidate_band_thresholds"] = {}


# (id, mutate, substrings the error message must contain)
_INVALID_CASES = [
    *[(f"missing-{f}", _del(f), (f,)) for f in _REQUIRED_TOP_LEVEL],
    # Descriptor absent from the production catalog
    ("unknown-method", _set("architecture", "methods", value=["not_a_real_descriptor"]),
     ("not_a_real_descriptor",)),
    ("unknown-recipe", _set("descriptor_recipe", 0, "name", value="not_a_real_descriptor"),
     ("not_a_real_descriptor",)),
    # Provenance mismatch
    ("stale-hash", _set("provenance", "implementation_hashes", "scorer", value="stale-hash"),
     ("stale", "scorer")),
    ("missing-hash", _del("provenance", "implementation_hashes", "evaluator"), ("evaluator",)),
    # Required safety fallback declarations
    ("missing-fallback",
     _set("required_fallbacks", value=[
         f for f in REQUIRED_FALLBACK_IDS
         if f != "claim_inserted_separately_from_candidate_band"
     ]),
     ("claim_inserted_separately_from_candidate_band",)),
    # F1: coercion failures
    ("string-threshold", _set("candidate_band_thresholds", _SPEC_NAME, value="abc"),
     ("candidate_band_thresholds",)),
    ("known-misses-int", _set("known_misses", value=5), ("known_misses",)),
    ("methods-int", _set("architecture", "methods", value=5), ("architecture.methods",)),
    ("fallbacks-int", _set("required_fallbacks", value=5), ("required_fallbacks",)),
    ("recipe-int", _set("descriptor_recipe", value=5), ("descriptor_recipe",)),
    # #250 F2: an empty recipe would freeze a pool with zero comparable evidence
    ("recipe-empty", _set("descriptor_recipe", value=[]), ("descriptor_recipe",)),
    ("dimension-string", _set("descriptor_recipe", 0, "dimension", value="abc"),
     ("dimension",)),
    ("veto-threshold-string",
     _set("veto", value={"enabled": False, "threshold": "abc", "reason": "bad"}),
     ("veto.threshold",)),
    ("evidence-string", _set("candidate_evidence", "mean_candidate_count", value="abc"),
     ("mean_candidate_count",)),
    # F2: candidate_band_thresholds contents
    ("thresholds-empty", _set("candidate_band_thresholds", value={}),
     ("candidate_band_thresholds",)),
    *[(f"threshold-{v}", _set("candidate_band_thresholds", value={_SPEC_NAME: v}),
       ("candidate_band_thresholds",))
      for v in (math.nan, math.inf, -math.inf, 0.0, -0.1)],
    # Machine-emitted handoff: a numeric string is a bug, not a value
    ("threshold-numeric-string", _set("candidate_band_thresholds", _SPEC_NAME, value="0.1"),
     ()),
    ("individual-wrong-key",
     _set("candidate_band_thresholds", value={"some_other_descriptor": 0.1}), (_SPEC_NAME,)),
    ("union-missing-method", _union_missing_spec_a, (_SPEC_A_NAME,)),
    ("fusion-missing-threshold", _fusion_without_thresholds, ()),
    # F3: veto.enabled=true needs a finite, positive threshold
    ("veto-on-null", _set("veto", value={"enabled": True, "threshold": None, "reason": "on"}),
     ("veto",)),
    *[(f"veto-on-{v}", _set("veto", value={"enabled": True, "threshold": v, "reason": "on"}),
       ("veto",))
      for v in (math.nan, math.inf, -math.inf, 0.0, -0.2)],
    # F4: status allowlist
    ("unknown-status", _set("status", value="approved_for_production"),
     ("approved_for_production",)),
    # F5: bool/float coercion cannot flip a field's meaning
    ("schema-true", _set("schema_version", value=True), ("schema_version",)),
    ("schema-float", _set("schema_version", value=1.0), ("schema_version",)),
    ("veto-enabled-string",
     _set("veto", value={"enabled": "no", "threshold": None, "reason": "off"}),
     ("veto.enabled",)),
    # F8: candidate_evidence counts are required, not defaulted to 0
    ("evidence-empty", _set("candidate_evidence", value={}), ("candidate_evidence",)),
    *[(f"missing-{f}", _del("candidate_evidence", f), (f,)) for f in _EVIDENCE_COUNTS],
]


@pytest.mark.parametrize(
    ("mutate", "substrings"),
    [pytest.param(m, s, id=i) for i, m, s in _INVALID_CASES],
)
def test_invalid_payload_raises_configuration_error_naming_the_problem(mutate, substrings):
    payload = _valid_payload()
    mutate(payload)
    with pytest.raises(HybridConfigurationError) as exc_info:
        _parse(payload)
    message = str(exc_info.value)
    for substring in substrings:
        assert substring in message

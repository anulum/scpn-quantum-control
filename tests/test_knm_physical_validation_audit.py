# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Tests for K_nm Physical Validation Audit Runner
"""Tests for K_nm physical validation audit helpers."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from _script_process import run_script

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "run_knm_physical_validation_audit.py"
BUILD_POWER_GRID_PATH = REPO_ROOT / "scripts" / "build_power_grid_measured_couplings.py"


def _load_script_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "_run_knm_physical_validation_audit",
        SCRIPT_PATH,
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


audit_module = _load_script_module()
build_audit_payload = audit_module.build_audit_payload
compare_measured_couplings = audit_module.compare_measured_couplings
evaluate_candidate_systems = audit_module.evaluate_candidate_systems
load_measured_couplings = audit_module.load_measured_couplings
measured_system_promotion_readiness = audit_module.measured_system_promotion_readiness


def _load_power_grid_builder() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "_build_power_grid_measured_couplings",
        BUILD_POWER_GRID_PATH,
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_compare_measured_couplings_marks_missing_dataset_open() -> None:
    """Without a measured dataset the comparison stays open."""
    result = compare_measured_couplings(np.ones((2, 2)), None)

    assert result["available"] is False
    assert result["status"] == "missing_measured_system_dataset"


def test_compare_measured_couplings_validates_with_uncertainty() -> None:
    """A measured dataset with uncertainty validates the matched edges."""
    K = np.array([[0.0, 0.302], [0.302, 0.0]])
    measured = {
        "system": "unit-test",
        "unit": "dimensionless",
        "normalisation": "already normalised",
        "normalisation_locked": True,
        "couplings": [{"i": 1, "j": 2, "value": 0.301, "uncertainty": 0.002}],
    }

    result = compare_measured_couplings(K, measured)

    assert result["available"] is True
    assert result["status"] == "validated_with_measured_dataset"
    assert result["matched_edges"] == 1


def test_measured_system_promotion_readiness_blocks_without_null_gate() -> None:
    """Promotion is blocked without the null-model gate."""
    K = np.array([[0.0, 0.302], [0.302, 0.0]])
    measured = {
        "system": "unit-test",
        "unit": "dimensionless",
        "normalisation": "already normalised",
        "normalisation_locked": True,
        "couplings": [{"i": 1, "j": 2, "value": 0.302, "uncertainty": 0.0}],
    }

    comparison = compare_measured_couplings(K, measured)
    readiness = measured_system_promotion_readiness(comparison, n_layers=2)

    assert readiness["ready"] is False
    assert readiness["decision"] == "blocked_measured_system_promotion_gate"
    assert readiness["normalisation_locked"] is True
    assert readiness["full_pairwise_matrix"] is True
    assert "candidate must beat node-label and edge-value null models" in readiness["blockers"]


def test_measured_system_promotion_readiness_blocks_association_observable_units() -> None:
    """Promotion is blocked for association measures such as phase locking."""
    K = np.array([[0.0, 0.302], [0.302, 0.0]])
    measured = {
        "system": "unit-test PLV observable",
        "unit": "phase_locking_value",
        "normalisation": "PLV after fixed alpha-band preprocessing",
        "normalisation_locked": True,
        "couplings": [{"i": 1, "j": 2, "value": 0.302, "uncertainty": 0.0}],
    }

    comparison = compare_measured_couplings(K, measured)
    readiness = measured_system_promotion_readiness(comparison, n_layers=2)

    assert readiness["ready"] is False
    assert readiness["coupling_unit"] == "phase_locking_value"
    assert readiness["coupling_unit_promotable"] is False
    assert readiness["unit_promotion_status"]["classification"] == (
        "association_observable_not_coupling_magnitude"
    )
    assert (
        "coupling unit must be a calibrated physical or model-derived coupling magnitude"
        in readiness["blockers"]
    )


def test_compare_measured_couplings_requires_locked_normalisation() -> None:
    """An unlocked normalisation keeps the comparison open."""
    K = np.array([[0.0, 0.302], [0.302, 0.0]])
    measured = {
        "system": "unit-test",
        "unit": "dimensionless",
        "normalisation": "same numeric scale but not locked",
        "normalisation_locked": False,
        "couplings": [{"i": 1, "j": 2, "value": 0.302, "uncertainty": 0.002}],
    }

    result = compare_measured_couplings(K, measured)

    assert result["status"] == "open"
    assert result["normalisation_locked"] is False


def test_compare_measured_couplings_reports_null_model_diagnostics() -> None:
    """The comparison reports its null-model diagnostics."""
    K = np.array(
        [
            [0.0, 0.3, 0.2],
            [0.3, 0.0, 0.1],
            [0.2, 0.1, 0.0],
        ]
    )
    measured = {
        "system": "unit-test",
        "unit": "dimensionless",
        "normalisation": "locked unit conversion",
        "normalisation_locked": True,
        "couplings": [
            {"i": 1, "j": 2, "value": 0.29, "uncertainty": 0.02},
            {"i": 1, "j": 3, "value": 0.21, "uncertainty": 0.02},
            {"i": 2, "j": 3, "value": 0.11, "uncertainty": 0.02},
        ],
    }

    result = compare_measured_couplings(K, measured)

    assert result["status"] == "validated_with_measured_dataset"
    assert result["null_models"]["available"] is True
    assert result["null_models"]["node_label_sampling_mode"] == "exhaustive"
    assert result["null_models"]["node_label_permutation"]["spearman"]["n_null"] == 6
    assert result["null_models"]["edge_value_permutation"]["spearman"]["n_null"] == 4096
    assert result["null_models"]["gate_rule"]


def test_compare_measured_couplings_reports_spectral_diagnostics() -> None:
    """The comparison reports its spectral diagnostics."""
    K = np.array(
        [
            [0.0, 0.3, 0.2],
            [0.3, 0.0, 0.1],
            [0.2, 0.1, 0.0],
        ]
    )
    measured = {
        "system": "unit-test",
        "unit": "dimensionless",
        "normalisation": "locked unit conversion",
        "normalisation_locked": True,
        "couplings": [
            {"i": 1, "j": 2, "value": 0.3, "uncertainty": 0.0},
            {"i": 1, "j": 3, "value": 0.2, "uncertainty": 0.0},
            {"i": 2, "j": 3, "value": 0.1, "uncertainty": 0.0},
        ],
    }

    result = compare_measured_couplings(K, measured)

    assert result["spectral"]["available"] is True
    assert result["spectral"]["graph_spectrum"]["rmse"] == 0.0
    assert result["spectral"]["laplacian_spectrum"]["rmse"] == 0.0
    assert (
        result["spectral"]["critical_coupling_response"][
            "threshold_proxy_ratio_measured_over_canonical"
        ]
        == 1.0
    )


def test_a_dataset_without_couplings_has_no_diagnostics() -> None:
    """Without matched edges the null-model and the spectral diagnostics are unavailable."""
    result = compare_measured_couplings(np.zeros((2, 2)), {"couplings": []})

    assert result["matched_edges"] == 0
    for diagnostics in (result["null_models"], result["spectral"]):
        assert diagnostics["available"] is False
        assert diagnostics["reason"] == "no matched measured-system edges"


def _write_three_couplings(path: Path, *, value: float, uncertainty: float) -> Path:
    """Write a measured dataset of three edges and give its first edge the two numbers."""
    path.write_text(
        json.dumps(
            {
                "system": "toy",
                "unit": "rad/s",
                "normalisation": "none",
                "couplings": [
                    {"i": 1, "j": 2, "value": value, "uncertainty": uncertainty},
                    {"i": 1, "j": 3, "value": 0.1, "uncertainty": 0.1},
                    {"i": 2, "j": 3, "value": 0.2, "uncertainty": 0.1},
                ],
            }
        ),
        encoding="utf-8",
    )
    return path


def test_load_measured_couplings_refuses_a_value_that_is_not_finite(tmp_path: Path) -> None:
    """A coupling without a number is named, before an eigenvalue routine fails on it."""
    measured = _write_three_couplings(tmp_path / "measured.json", value=np.nan, uncertainty=0.1)

    with pytest.raises(ValueError, match="Measured coupling 1-2 is not a finite number"):
        load_measured_couplings(measured)


def test_command_stores_an_unknown_uncertainty_as_strict_json(tmp_path: Path) -> None:
    """An uncertainty of NaN reaches the record as null with its place, and the gap stays open."""
    measured = _write_three_couplings(tmp_path / "measured.json", value=0.3, uncertainty=np.nan)
    output = tmp_path / "audit.json"

    done = run_script(SCRIPT_PATH, "--measured", measured, "--output", output, "--n-layers", "3")

    assert done.returncode == 0, done.stderr
    record = json.loads(output.read_text(encoding="utf-8"))
    comparison = record["measured_system_comparison"]
    assert comparison["rows"][0]["uncertainty"] is None
    assert record["not_finite"]["measured_system_comparison.rows[0].uncertainty"] == "NaN"
    assert comparison["status"] == "open"
    assert record["decision"]["physical_validation_closed"] is False


def test_load_measured_couplings_requires_couplings_list(tmp_path: Path) -> None:
    """A file without a couplings list is refused."""
    path = tmp_path / "bad.json"
    path.write_text("[]", encoding="utf-8")

    try:
        load_measured_couplings(path)
    except ValueError as exc:
        assert "JSON object" in str(exc)
    else:
        raise AssertionError("Expected non-object measured coupling payload to fail")

    path.write_text(
        json.dumps({"system": "bad", "unit": "dimensionless", "normalisation": "bad"}),
        encoding="utf-8",
    )

    try:
        load_measured_couplings(path)
    except ValueError as exc:
        assert "couplings list" in str(exc)
    else:
        raise AssertionError("Expected invalid measured coupling schema to fail")


def test_evaluate_candidate_systems_marks_curated_topology_as_non_closing(tmp_path: Path) -> None:
    """Curated topologies are scanned but do not close the gap."""
    candidate_dir = tmp_path / "candidates"
    candidate_dir.mkdir()
    candidate_path = candidate_dir / "unit_candidate.json"
    candidate_path.write_text("[]", encoding="utf-8")

    try:
        evaluate_candidate_systems(candidate_dir, k_base=0.45, alpha=0.3)
    except ValueError as exc:
        assert "JSON object" in str(exc)
    else:
        raise AssertionError("Expected non-object candidate artifact to fail")

    canonical = np.asarray(audit_module.build_knm_paper27(L=4, K_base=0.45, K_alpha=0.3))
    measured = canonical * 2.0
    np.fill_diagonal(measured, 0.0)
    artifact = {
        "K_nm": measured.tolist(),
        "domain": "unit",
        "metadata": {
            "public_reference": "unit-test reference",
            "normalisation_locked": False,
        },
        "normalisation": "curated topology matrix scaled to [0, 1]",
        "source_mode": "curated",
        "source_name": "unit_candidate",
    }
    candidate_path.write_text(json.dumps(artifact), encoding="utf-8")

    scan = evaluate_candidate_systems(candidate_dir, k_base=0.45, alpha=0.3)

    assert scan["available"] is True
    assert scan["status"] == "topology_candidates_scanned"
    assert scan["best_topology_candidate"]["source_name"] == "unit_candidate"
    assert scan["systems"][0]["topology"]["spearman_offdiag"] == 1.0
    assert scan["systems"][0]["decision"]["closes_physical_magnitude_gap"] is False
    assert scan["systems"][0]["decision"]["status"] == "does_not_close_exact_magnitude_gap"


def test_build_audit_payload_records_candidate_scan_without_closing_gap(tmp_path: Path) -> None:
    """The audit payload records the candidate scan without closing the gap."""
    candidate_dir = tmp_path / "empty-candidates"
    candidate_dir.mkdir()
    payload = build_audit_payload(
        codebase_path=None,
        measured_path=None,
        candidate_dir=candidate_dir,
        n_layers=4,
        k_base=0.45,
        alpha=0.3,
        command=["python", "scripts/run_knm_physical_validation_audit.py"],
    )

    assert payload["schema_version"] == 3
    assert payload["candidate_system_scan"]["status"] == "missing_candidate_artifacts"
    assert payload["implementation_parity"]["sibling_scpn_codebase"]["authority"] == (
        "disabled_outdated_context"
    )
    assert payload["decision"]["physical_validation_closed"] is False
    assert payload["measured_system_promotion_readiness"]["ready"] is False
    assert (
        payload["decision"]["current_label"] == "open_requires_measured_system_coupling_magnitudes"
    )


def test_ieee14_power_grid_payload_is_non_promotional_physical_unit_candidate() -> None:
    """The 14-bus power-grid payload is a physical-unit candidate that promotes nothing."""
    builder = _load_power_grid_builder()
    payload = builder.build_ieee14_payload(
        command=["python", "scripts/build_power_grid_measured_couplings.py", "--case", "ieee14"]
    )

    assert (
        payload["system"] == "IEEE 14-bus power-grid voltage-weighted admittance coupling matrix"
    )
    assert payload["normalisation_locked"] is True
    assert len(payload["couplings"]) == 91
    assert sum(1 for item in payload["couplings"] if item["raw_reactance_per_unit"]) == 20
    assert payload["source_dataset"]["known_limitations"] == [
        "no measured per-bus inertia constants for all load buses",
        "network-admittance control candidate only",
    ]

    canonical = np.asarray(audit_module.build_knm_paper27(L=14, K_base=0.45, K_alpha=0.3))
    comparison = compare_measured_couplings(canonical, payload)
    readiness = measured_system_promotion_readiness(comparison, n_layers=14)

    assert comparison["available"] is True
    assert comparison["matched_edges"] == 91
    assert comparison["status"] == "open"
    assert comparison["null_models"]["node_label_sampling_mode"] == "seeded_permutation_sample"
    assert comparison["null_models"]["node_label_permutation"]["spearman"]["n_null"] == 4096
    assert readiness["ready"] is False
    assert "canonical K_nm values must fall within per-edge uncertainty" in readiness["blockers"]

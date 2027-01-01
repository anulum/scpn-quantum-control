# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — K_nm Physical Validation Audit Runner
"""Audit K_nm implementation parity and measured-system validation status.

This runner does not pretend that internal constants are physical validation.
It verifies the Python/Rust/sibling-repo K_nm implementations, records the
current canonical coupling magnitudes, and optionally compares them to a
measured coupling dataset with explicit units and uncertainty.
"""

from __future__ import annotations

import argparse
import importlib
import json
import platform
import subprocess
import sys
from itertools import permutations
from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from scpn_quantum_control._source_checkout import source_commit
from scpn_quantum_control.bridge.knm_hamiltonian import build_knm_paper27
from scpn_quantum_control.hardware.measured_record import measured_record_json

FloatArray = NDArray[np.float64]

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CODEBASE: Path | None = None
DEFAULT_OUTPUT = REPO_ROOT / "docs" / "internal" / "knm_physical_validation_audit_2026-04-30.json"
DEFAULT_MEASURED = REPO_ROOT / "data" / "knm_physical_validation" / "measured_couplings.json"
DEFAULT_CANDIDATE_DIR = REPO_ROOT / "data" / "public_application_benchmarks"
NULL_MODEL_SEED = 20260430
EDGE_VALUE_NULL_SAMPLES = 4096
NODE_LABEL_NULL_EXHAUSTIVE_MAX_N = 8
NODE_LABEL_NULL_SAMPLES = 4096
DEFAULT_PROMOTION_TOLERANCE = 0.05
ASSOCIATION_OBSERVABLE_UNITS = frozenset(
    {
        "coherence",
        "correlation",
        "mutual_information",
        "pearson_correlation",
        "phase_coherence",
        "phase_locking_value",
        "plv",
        "spearman_correlation",
        "transfer_entropy",
    }
)
MODEL_DERIVED_COUPLING_UNIT_TOKENS = (
    "admittance",
    "coupling",
    "hz",
    "per_second",
    "rad/s",
    "susceptance",
    "swing_equation",
)

ANCHORS_1_INDEXED = {
    (1, 2): 0.302,
    (2, 3): 0.201,
    (3, 4): 0.252,
    (4, 5): 0.154,
}
CROSS_BOOSTS_1_INDEXED = {
    (1, 16): 0.05,
    (5, 7): 0.15,
}


def _repo_git_value(repo: Path, args: list[str], *, default: str) -> str:
    try:
        return subprocess.check_output(
            ["git", *args],
            cwd=repo,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return default


def _repo_git_info(repo: Path) -> dict[str, Any]:
    if not (repo / ".git").exists():
        return {"available": False, "path": str(repo)}
    return {
        "available": True,
        "path": str(repo),
        "commit": _repo_git_value(repo, ["rev-parse", "HEAD"], default="unknown"),
        "commit_date": _repo_git_value(
            repo,
            ["log", "-1", "--format=%cI"],
            default="unknown",
        ),
        "subject": _repo_git_value(repo, ["log", "-1", "--format=%s"], default="unknown"),
    }


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(item) for item in value]
    return value


def _matrix_stats(K: FloatArray) -> dict[str, Any]:
    offdiag = K[~np.eye(K.shape[0], dtype=bool)]
    return {
        "shape": list(K.shape),
        "symmetric": bool(np.allclose(K, K.T, atol=1e-12)),
        "diagonal_min": float(np.min(np.diag(K))),
        "diagonal_max": float(np.max(np.diag(K))),
        "offdiag_min": float(np.min(offdiag)),
        "offdiag_mean": float(np.mean(offdiag)),
        "offdiag_max": float(np.max(offdiag)),
        "offdiag_nonzero": int(np.count_nonzero(np.abs(offdiag) > 1e-12)),
    }


def _offdiag_values(matrix: FloatArray) -> FloatArray:
    return np.asarray(matrix[~np.eye(matrix.shape[0], dtype=bool)], dtype=np.float64)


def _upper_triangle_values(matrix: FloatArray) -> FloatArray:
    return np.asarray(matrix[np.triu_indices(matrix.shape[0], k=1)], dtype=np.float64)


def _pearson_corr(left: FloatArray, right: FloatArray) -> float | None:
    if left.size == 0 or right.size == 0:
        return None
    if float(np.std(left)) == 0.0 or float(np.std(right)) == 0.0:
        return None
    return float(np.corrcoef(left, right)[0, 1])


def _rankdata(values: FloatArray) -> FloatArray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=np.float64)
    start = 0
    while start < values.size:
        end = start + 1
        while end < values.size and values[order[end]] == values[order[start]]:
            end += 1
        rank = (start + end - 1) / 2.0 + 1.0
        ranks[order[start:end]] = rank
        start = end
    return ranks


def _spearman_corr(left: FloatArray, right: FloatArray) -> float | None:
    if left.size == 0 or right.size == 0:
        return None
    return _pearson_corr(_rankdata(left), _rankdata(right))


def _fit_through_origin(canonical: FloatArray, observed: FloatArray) -> dict[str, float]:
    denom = float(np.dot(canonical, canonical))
    scale = float(np.dot(canonical, observed) / denom) if denom else 0.0
    scaled = scale * canonical
    mean_abs_observed = float(np.mean(np.abs(observed))) if observed.size else 0.0
    rmse = float(np.sqrt(np.mean((scaled - observed) ** 2))) if observed.size else 0.0
    return {
        "scale": scale,
        "rmse": rmse,
        "relative_rmse_vs_mean_abs_observed": (
            rmse / mean_abs_observed if mean_abs_observed > 0.0 else 0.0
        ),
        "max_abs_error": float(np.max(np.abs(scaled - observed))) if observed.size else 0.0,
    }


def _matrix_from_comparison_rows(rows: list[dict[str, Any]], *, key: str) -> FloatArray:
    n = max(max(row["edge_1_indexed"]) for row in rows) if rows else 0
    matrix = np.zeros((n, n), dtype=np.float64)
    for row in rows:
        i_1, j_1 = row["edge_1_indexed"]
        value = float(row[key])
        matrix[i_1 - 1, j_1 - 1] = value
        matrix[j_1 - 1, i_1 - 1] = value
    return matrix


def _rmse(left: FloatArray, right: FloatArray) -> float:
    return float(np.sqrt(np.mean((left - right) ** 2))) if left.size else 0.0


def _finite_metric(value: float | None) -> float:
    return float(value) if value is not None and np.isfinite(value) else 0.0


def _coupling_unit_promotion_status(unit: Any) -> dict[str, Any]:
    unit_text = str(unit or "").strip().lower()
    if not unit_text:
        return {
            "promotable": False,
            "classification": "missing_unit",
            "reason": "measured coupling artifact lacks a unit label",
        }
    if unit_text in ASSOCIATION_OBSERVABLE_UNITS:
        return {
            "promotable": False,
            "classification": "association_observable_not_coupling_magnitude",
            "reason": (
                "association observables such as PLV, coherence, correlation, "
                "or transfer entropy cannot be promoted as calibrated K_nm magnitudes"
            ),
        }
    if any(token in unit_text for token in MODEL_DERIVED_COUPLING_UNIT_TOKENS):
        return {
            "promotable": True,
            "classification": "calibrated_or_model_derived_coupling_magnitude",
            "reason": (
                "unit label denotes a physical or model-derived coupling quantity; "
                "promotion still requires uncertainty, magnitude, spectral, and null gates"
            ),
        }
    return {
        "promotable": False,
        "classification": "unknown_unit_class",
        "reason": (
            "unit label is not recognised as a calibrated physical or "
            "model-derived coupling magnitude"
        ),
    }


def _weighted_laplacian(matrix: FloatArray) -> FloatArray:
    return np.asarray(np.diag(np.sum(matrix, axis=1)) - matrix, dtype=np.float64)


def _spectrum_summary(left: FloatArray, right: FloatArray) -> dict[str, Any]:
    left_eigs = np.asarray(np.linalg.eigvalsh(left), dtype=np.float64)
    right_eigs = np.asarray(np.linalg.eigvalsh(right), dtype=np.float64)
    diff = right_eigs - left_eigs
    return {
        "canonical": left_eigs.tolist(),
        "measured": right_eigs.tolist(),
        "rmse": _rmse(left_eigs, right_eigs),
        "max_abs_error": float(np.max(np.abs(diff))) if diff.size else 0.0,
        "pearson": _pearson_corr(left_eigs, right_eigs),
    }


def _critical_coupling_response_summary(
    canonical_matrix: FloatArray,
    measured_matrix: FloatArray,
) -> dict[str, Any]:
    canonical_radius = float(np.max(np.abs(np.linalg.eigvalsh(canonical_matrix))))
    measured_radius = float(np.max(np.abs(np.linalg.eigvalsh(measured_matrix))))
    canonical_proxy = 1.0 / canonical_radius if canonical_radius > 0.0 else None
    measured_proxy = 1.0 / measured_radius if measured_radius > 0.0 else None
    if canonical_proxy is not None and measured_proxy is not None:
        ratio = measured_proxy / canonical_proxy
        relative_difference = abs(measured_proxy - canonical_proxy) / canonical_proxy
    else:
        ratio = None
        relative_difference = None
    return {
        "model": (
            "dimensionless Kuramoto threshold proxy; for fixed oscillator distribution, "
            "critical coupling is proportional to 1 / adjacency spectral radius"
        ),
        "canonical_adjacency_spectral_radius": canonical_radius,
        "measured_adjacency_spectral_radius": measured_radius,
        "canonical_threshold_proxy": canonical_proxy,
        "measured_threshold_proxy": measured_proxy,
        "threshold_proxy_ratio_measured_over_canonical": ratio,
        "relative_difference": relative_difference,
    }


def _spectral_diagnostics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"available": False, "reason": "no matched measured-system edges"}

    canonical_matrix = _matrix_from_comparison_rows(rows, key="canonical")
    measured_matrix = _matrix_from_comparison_rows(rows, key="measured")
    return {
        "available": True,
        "graph_spectrum": _spectrum_summary(canonical_matrix, measured_matrix),
        "laplacian_spectrum": _spectrum_summary(
            _weighted_laplacian(canonical_matrix),
            _weighted_laplacian(measured_matrix),
        ),
        "critical_coupling_response": _critical_coupling_response_summary(
            canonical_matrix,
            measured_matrix,
        ),
    }


def _null_summary(
    values: FloatArray,
    *,
    observed: float,
    alternative: str,
) -> dict[str, Any]:
    if values.size == 0:
        return {
            "observed": observed,
            "n_null": 0,
            "empirical_p": None,
            "beats_95pct_null": False,
        }

    if alternative == "greater_equal":
        empirical_p = float((np.count_nonzero(values >= observed) + 1) / (values.size + 1))
        beats_95 = bool(observed > np.quantile(values, 0.95))
    elif alternative == "less_equal":
        empirical_p = float((np.count_nonzero(values <= observed) + 1) / (values.size + 1))
        beats_95 = bool(observed < np.quantile(values, 0.05))
    else:
        raise ValueError(f"Unknown null alternative: {alternative}")

    return {
        "observed": observed,
        "n_null": int(values.size),
        "null_mean": float(np.mean(values)),
        "null_std": float(np.std(values)),
        "null_min": float(np.min(values)),
        "null_median": float(np.median(values)),
        "null_max": float(np.max(values)),
        "empirical_p": empirical_p,
        "beats_95pct_null": beats_95,
    }


def _null_model_diagnostics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare measured-system diagnostics to deterministic null models."""
    if not rows:
        return {"available": False, "reason": "no matched measured-system edges"}

    canonical_matrix = _matrix_from_comparison_rows(rows, key="canonical")
    measured_matrix = _matrix_from_comparison_rows(rows, key="measured")
    canonical = _upper_triangle_values(canonical_matrix)
    measured = _upper_triangle_values(measured_matrix)
    observed_pearson = _finite_metric(_pearson_corr(canonical, measured))
    observed_spearman = _finite_metric(_spearman_corr(canonical, measured))
    observed_rmse = _rmse(canonical, measured)

    rng = np.random.default_rng(NULL_MODEL_SEED)
    n_nodes = measured_matrix.shape[0]
    if n_nodes <= NODE_LABEL_NULL_EXHAUSTIVE_MAX_N:
        node_orders = list(permutations(range(n_nodes)))
        node_sampling_mode = "exhaustive"
    else:
        node_orders = [
            tuple(rng.permutation(n_nodes).tolist()) for _ in range(NODE_LABEL_NULL_SAMPLES)
        ]
        node_sampling_mode = "seeded_permutation_sample"

    node_pearson = []
    node_spearman = []
    node_rmse = []
    for order in node_orders:
        permuted = measured_matrix[np.ix_(order, order)]
        permuted_values = _upper_triangle_values(permuted)
        node_pearson.append(_finite_metric(_pearson_corr(canonical, permuted_values)))
        node_spearman.append(_finite_metric(_spearman_corr(canonical, permuted_values)))
        node_rmse.append(_rmse(canonical, permuted_values))

    value_pearson = []
    value_spearman = []
    value_rmse = []
    for _ in range(EDGE_VALUE_NULL_SAMPLES):
        permuted_values = rng.permutation(measured)
        value_pearson.append(_finite_metric(_pearson_corr(canonical, permuted_values)))
        value_spearman.append(_finite_metric(_spearman_corr(canonical, permuted_values)))
        value_rmse.append(_rmse(canonical, permuted_values))

    node_label_gate = bool(
        _null_summary(
            np.asarray(node_spearman, dtype=np.float64),
            observed=observed_spearman,
            alternative="greater_equal",
        )["beats_95pct_null"]
        and _null_summary(
            np.asarray(node_rmse, dtype=np.float64),
            observed=observed_rmse,
            alternative="less_equal",
        )["beats_95pct_null"]
    )
    edge_value_gate = bool(
        _null_summary(
            np.asarray(value_spearman, dtype=np.float64),
            observed=observed_spearman,
            alternative="greater_equal",
        )["beats_95pct_null"]
        and _null_summary(
            np.asarray(value_rmse, dtype=np.float64),
            observed=observed_rmse,
            alternative="less_equal",
        )["beats_95pct_null"]
    )

    return {
        "available": True,
        "seed": NULL_MODEL_SEED,
        "edge_value_samples": EDGE_VALUE_NULL_SAMPLES,
        "node_label_sampling_mode": node_sampling_mode,
        "node_label_samples": len(node_orders),
        "node_label_permutation": {
            "description": (
                "Measured-system node relabellings; exhaustive for small systems and "
                "seeded sampled permutations for larger systems. Preserves measured "
                "graph weights and degree sequence."
            ),
            "pearson": _null_summary(
                np.asarray(node_pearson, dtype=np.float64),
                observed=observed_pearson,
                alternative="greater_equal",
            ),
            "spearman": _null_summary(
                np.asarray(node_spearman, dtype=np.float64),
                observed=observed_spearman,
                alternative="greater_equal",
            ),
            "rmse": _null_summary(
                np.asarray(node_rmse, dtype=np.float64),
                observed=observed_rmse,
                alternative="less_equal",
            ),
        },
        "edge_value_permutation": {
            "description": "Seeded permutations of measured upper-triangle edge values; preserves measured value distribution.",
            "pearson": _null_summary(
                np.asarray(value_pearson, dtype=np.float64),
                observed=observed_pearson,
                alternative="greater_equal",
            ),
            "spearman": _null_summary(
                np.asarray(value_spearman, dtype=np.float64),
                observed=observed_spearman,
                alternative="greater_equal",
            ),
            "rmse": _null_summary(
                np.asarray(value_rmse, dtype=np.float64),
                observed=observed_rmse,
                alternative="less_equal",
            ),
        },
        "beats_null_gate": bool(node_label_gate and edge_value_gate),
        "node_label_gate": node_label_gate,
        "edge_value_gate": edge_value_gate,
        "gate_rule": (
            "Promotion requires topology and magnitude diagnostics to beat preregistered "
            "nulls and still pass per-edge uncertainty checks."
        ),
    }


def _edge_values(K: FloatArray, edges: dict[tuple[int, int], float]) -> list[dict[str, Any]]:
    rows = []
    for (i_1, j_1), expected in edges.items():
        if i_1 <= K.shape[0] and j_1 <= K.shape[1]:
            value = float(K[i_1 - 1, j_1 - 1])
            rows.append(
                {
                    "edge_1_indexed": [i_1, j_1],
                    "expected": expected,
                    "actual": value,
                    "absolute_error": abs(value - expected),
                }
            )
    return rows


def _max_diff_entry(a: FloatArray, b: FloatArray, *, offdiag_only: bool) -> dict[str, Any]:
    diff = np.abs(a - b)
    if offdiag_only:
        diff = diff.copy()
        diff[np.eye(diff.shape[0], dtype=bool)] = -1.0
    i, j = np.unravel_index(int(np.argmax(diff)), diff.shape)
    return {
        "edge_1_indexed": [int(i + 1), int(j + 1)],
        "absolute_diff": float(abs(a[i, j] - b[i, j])),
        "left": float(a[i, j]),
        "right": float(b[i, j]),
    }


def load_measured_couplings(path: Path | None) -> dict[str, Any] | None:
    """Load optional measured-system coupling data.

    Expected schema:
    {
      "system": "...",
      "unit": "dimensionless|Hz|rad/s|...",
      "normalisation": "...",
      "couplings": [
        {"i": 1, "j": 2, "value": 0.302, "uncertainty": 0.01, "source": "..."}
      ]
    }
    """
    if path is None or not path.exists():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Measured coupling file must contain a JSON object: {path}")
    payload = cast(dict[str, Any], raw)
    for key in ("system", "unit", "normalisation"):
        if key not in payload:
            raise ValueError(f"Measured coupling file lacks required key {key!r}: {path}")
    if not isinstance(payload.get("couplings"), list):
        raise ValueError(f"Measured coupling file lacks a couplings list: {path}")
    for item in payload["couplings"]:
        if not np.isfinite(float(item["value"])):
            edge = f"{item['i']}-{item['j']}"
            raise ValueError(f"Measured coupling {edge} is not a finite number: {path}")
    return payload


def _load_candidate_artifact(path: Path) -> dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Candidate artifact must contain a JSON object: {path}")
    payload = cast(dict[str, Any], raw)
    matrix = payload.get("K_nm")
    if not isinstance(matrix, list):
        raise ValueError(f"Candidate artifact lacks K_nm matrix: {path}")
    return payload


def _candidate_paths(candidate_dir: Path | None) -> list[Path]:
    if candidate_dir is None or not candidate_dir.exists():
        return []
    return sorted(path for path in candidate_dir.glob("*.json") if path.is_file())


def _display_path(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def evaluate_candidate_systems(
    candidate_dir: Path | None,
    *,
    k_base: float,
    alpha: float,
) -> dict[str, Any]:
    """Evaluate committed public benchmark artifacts as non-closing candidates.

    These artifacts can support topology-similarity claims. They do not close
    the physical-magnitude gate unless a future artifact supplies locked
    normalisation and uncertainty provenance.
    """
    paths = _candidate_paths(candidate_dir)
    if not paths:
        return {
            "available": False,
            "status": "missing_candidate_artifacts",
            "candidate_dir": str(candidate_dir) if candidate_dir is not None else None,
            "systems": [],
        }

    systems = []
    for path in paths:
        artifact = _load_candidate_artifact(path)
        measured_k = np.asarray(artifact["K_nm"], dtype=np.float64)
        if measured_k.ndim != 2 or measured_k.shape[0] != measured_k.shape[1]:
            raise ValueError(f"Candidate K_nm must be square: {path}")
        canonical_k = np.asarray(
            build_knm_paper27(L=int(measured_k.shape[0]), K_base=k_base, K_alpha=alpha),
            dtype=np.float64,
        )
        observed = _offdiag_values(measured_k)
        canonical = _offdiag_values(canonical_k)
        direct_error = observed - canonical
        scale_fit = _fit_through_origin(canonical, observed)
        normalisation_locked = bool(
            artifact.get("metadata", {}).get("normalisation_locked", False)
        )
        uncertainty_model = artifact.get("metadata", {}).get("uncertainty_model")
        closes_gap = bool(normalisation_locked and uncertainty_model)
        systems.append(
            {
                "source_name": artifact.get("source_name", path.stem),
                "domain": artifact.get("domain"),
                "artifact_path": _display_path(path),
                "source_mode": artifact.get("source_mode"),
                "public_reference": artifact.get("metadata", {}).get("public_reference"),
                "normalisation": artifact.get("normalization") or artifact.get("normalisation"),
                "n_layers": int(measured_k.shape[0]),
                "topology": {
                    "pearson_offdiag": _pearson_corr(canonical, observed),
                    "spearman_offdiag": _spearman_corr(canonical, observed),
                },
                "magnitude": {
                    "direct_rmse": float(np.sqrt(np.mean(direct_error**2))),
                    "direct_max_abs_error": float(np.max(np.abs(direct_error))),
                    "direct_relative_rmse_vs_mean_abs_observed": float(
                        np.sqrt(np.mean(direct_error**2)) / np.mean(np.abs(observed))
                    )
                    if float(np.mean(np.abs(observed))) > 0.0
                    else 0.0,
                    "best_scale_through_origin": scale_fit,
                },
                "decision": {
                    "claim_scope": "topology_candidate_not_magnitude_validation",
                    "normalisation_locked": normalisation_locked,
                    "has_uncertainty_model": uncertainty_model is not None,
                    "closes_physical_magnitude_gap": closes_gap,
                    "status": (
                        "candidate_has_required_metadata"
                        if closes_gap
                        else "does_not_close_exact_magnitude_gap"
                    ),
                },
            }
        )

    best = max(
        systems,
        key=lambda item: (
            item["topology"]["spearman_offdiag"]
            if item["topology"]["spearman_offdiag"] is not None
            else -2.0
        ),
    )
    return {
        "available": True,
        "status": "topology_candidates_scanned",
        "candidate_dir": str(candidate_dir),
        "best_topology_candidate": {
            "source_name": best["source_name"],
            "domain": best["domain"],
            "spearman_offdiag": best["topology"]["spearman_offdiag"],
            "pearson_offdiag": best["topology"]["pearson_offdiag"],
            "magnitude_status": best["decision"]["status"],
        },
        "systems": systems,
    }


def compare_measured_couplings(K: FloatArray, measured: dict[str, Any] | None) -> dict[str, Any]:
    """Compare expected K_nm entries against a measured coupling dataset."""
    if measured is None:
        return {
            "available": False,
            "status": "missing_measured_system_dataset",
            "matched_edges": 0,
            "reason": (
                "No measured coupling dataset with units, normalisation, and uncertainty "
                "was provided or found at the default path."
            ),
        }

    rows = []
    for item in measured["couplings"]:
        i_1 = int(item["i"])
        j_1 = int(item["j"])
        expected = float(K[i_1 - 1, j_1 - 1])
        observed = float(item["value"])
        uncertainty = item.get("uncertainty")
        abs_error = abs(observed - expected)
        within_uncertainty = (
            bool(abs_error <= float(uncertainty)) if uncertainty is not None else None
        )
        rows.append(
            {
                "edge_1_indexed": [i_1, j_1],
                "canonical": expected,
                "measured": observed,
                "absolute_error": abs_error,
                "uncertainty": uncertainty,
                "within_uncertainty": within_uncertainty,
                "source": item.get("source"),
            }
        )

    has_uncertainties = all(row["uncertainty"] is not None for row in rows)
    normalisation_locked = bool(measured.get("normalisation_locked", False))
    all_within = bool(rows) and all(row["within_uncertainty"] is True for row in rows)
    canonical_values = np.asarray([row["canonical"] for row in rows], dtype=np.float64)
    measured_values = np.asarray([row["measured"] for row in rows], dtype=np.float64)
    direct_error = measured_values - canonical_values
    status = (
        "validated_with_measured_dataset"
        if normalisation_locked and has_uncertainties and all_within
        else "open"
    )
    return {
        "available": True,
        "status": status,
        "system": measured.get("system"),
        "unit": measured.get("unit"),
        "normalisation": measured.get("normalisation"),
        "normalisation_locked": normalisation_locked,
        "source_dataset": measured.get("source_dataset"),
        "signal_processing": measured.get("signal_processing"),
        "matched_edges": len(rows),
        "max_absolute_error": max((row["absolute_error"] for row in rows), default=0.0),
        "topology": {
            "pearson": _pearson_corr(canonical_values, measured_values),
            "spearman": _spearman_corr(canonical_values, measured_values),
        },
        "magnitude": {
            "direct_rmse": float(np.sqrt(np.mean(direct_error**2))) if rows else 0.0,
            "direct_relative_rmse_vs_mean_abs_measured": (
                float(np.sqrt(np.mean(direct_error**2)) / np.mean(np.abs(measured_values)))
                if rows and float(np.mean(np.abs(measured_values))) > 0.0
                else 0.0
            ),
            "best_scale_through_origin": _fit_through_origin(canonical_values, measured_values),
        },
        "spectral": _jsonable(_spectral_diagnostics(rows)),
        "null_models": _jsonable(_null_model_diagnostics(rows)),
        "rows": rows,
    }


def measured_system_promotion_readiness(
    comparison: dict[str, Any],
    *,
    n_layers: int,
    promotion_tolerance: float = DEFAULT_PROMOTION_TOLERANCE,
) -> dict[str, Any]:
    """Return the strict promotion-readiness gate for measured K_nm candidates."""
    required_edges = n_layers * (n_layers - 1) // 2
    if not comparison.get("available"):
        return {
            "ready": False,
            "decision": "blocked_missing_measured_dataset",
            "required_edges": required_edges,
            "blockers": ["measured coupling dataset is missing"],
        }

    rows = comparison.get("rows", [])
    within_uncertainty = bool(rows) and all(row.get("within_uncertainty") is True for row in rows)
    full_pairwise_matrix = int(comparison.get("matched_edges", 0)) >= required_edges
    normalisation_locked = bool(comparison.get("normalisation_locked", False))
    has_uncertainty = bool(rows) and all(row.get("uncertainty") is not None for row in rows)
    coupling_unit = comparison.get("unit")
    unit_status = _coupling_unit_promotion_status(coupling_unit)
    nulls = comparison.get("null_models", {})
    spectral = comparison.get("spectral", {})
    magnitude = comparison.get("magnitude", {})
    critical = spectral.get("critical_coupling_response", {}) if isinstance(spectral, dict) else {}
    relative_rmse = float(magnitude.get("direct_relative_rmse_vs_mean_abs_measured", np.inf))
    critical_relative = critical.get("relative_difference")
    spectral_available = (
        bool(spectral.get("available", False)) if isinstance(spectral, dict) else False
    )
    critical_ok = (
        critical_relative is not None
        and np.isfinite(float(critical_relative))
        and float(critical_relative) <= promotion_tolerance
    )
    magnitude_ok = bool(np.isfinite(relative_rmse) and relative_rmse <= promotion_tolerance)
    null_gate = bool(nulls.get("beats_null_gate", False)) if isinstance(nulls, dict) else False

    blockers: list[str] = []
    if not unit_status["promotable"]:
        blockers.append(
            "coupling unit must be a calibrated physical or model-derived coupling magnitude"
        )
    if not normalisation_locked:
        blockers.append("normalisation must be locked to a named physical-unit conversion")
    if not has_uncertainty:
        blockers.append("every measured edge must include uncertainty")
    if not full_pairwise_matrix:
        blockers.append("full pairwise measured matrix is required")
    if not within_uncertainty:
        blockers.append("canonical K_nm values must fall within per-edge uncertainty")
    if not magnitude_ok:
        blockers.append("direct relative RMSE must be within preregistered tolerance")
    if not spectral_available or not critical_ok:
        blockers.append("spectral and critical-response diagnostics must be within tolerance")
    if not null_gate:
        blockers.append("candidate must beat node-label and edge-value null models")

    ready = not blockers
    return {
        "ready": ready,
        "decision": (
            "ready_to_close_measured_system_gap"
            if ready
            else "blocked_measured_system_promotion_gate"
        ),
        "promotion_tolerance": promotion_tolerance,
        "required_edges": required_edges,
        "matched_edges": int(comparison.get("matched_edges", 0)),
        "coupling_unit": coupling_unit,
        "coupling_unit_promotable": bool(unit_status["promotable"]),
        "unit_promotion_status": unit_status,
        "normalisation_locked": normalisation_locked,
        "has_uncertainty": has_uncertainty,
        "full_pairwise_matrix": full_pairwise_matrix,
        "within_uncertainty": within_uncertainty,
        "magnitude_relative_rmse": relative_rmse,
        "critical_response_relative_difference": critical_relative,
        "beats_null_gate": null_gate,
        "blockers": blockers,
    }


def _load_rust_knm(n_layers: int, k_base: float, alpha: float) -> dict[str, Any]:
    try:
        engine = importlib.import_module("scpn_quantum_engine")
        matrix = np.asarray(engine.build_knm(n_layers, k_base, alpha), dtype=np.float64)
        return {"available": True, "matrix": matrix, "module": "scpn_quantum_engine"}
    except (ImportError, AttributeError, IndexError, ValueError) as exc:
        return {"available": False, "matrix": None, "error": str(exc)}


def _load_codebase_knm(codebase_path: Path | None, n_layers: int) -> dict[str, Any]:
    if codebase_path is None:
        return {
            "available": False,
            "matrix": None,
            "error": "disabled: SCPN-CODEBASE is archived/outdated and not an audit authority",
            "authority": "disabled_outdated_context",
        }
    if not codebase_path.exists():
        return {"available": False, "matrix": None, "error": f"missing path: {codebase_path}"}

    codebase_text = str(codebase_path)
    if codebase_text not in sys.path:
        sys.path.insert(0, codebase_text)

    try:
        params = importlib.import_module("optimizations.scpn_params")
        matrix = np.asarray(params.build_knm_matrix(n_layers=n_layers), dtype=np.float64)
        module_file = cast(str, params.__file__)
        return {
            "available": True,
            "matrix": matrix,
            "module": "optimizations.scpn_params",
            "file": str(Path(module_file).resolve()),
        }
    except (ImportError, AttributeError, IndexError, ValueError) as exc:
        return {"available": False, "matrix": None, "error": str(exc)}


def build_audit_payload(
    *,
    codebase_path: Path | None,
    measured_path: Path | None,
    candidate_dir: Path | None,
    n_layers: int,
    k_base: float,
    alpha: float,
    command: list[str] | None = None,
) -> dict[str, Any]:
    """Build the full physical-validation audit payload."""
    python_k = np.asarray(build_knm_paper27(L=n_layers, K_base=k_base, K_alpha=alpha))
    rust = _load_rust_knm(n_layers, k_base, alpha)
    codebase = _load_codebase_knm(codebase_path, n_layers)
    measured = load_measured_couplings(measured_path)

    parity: dict[str, Any] = {
        "python_stats": _matrix_stats(python_k),
        "anchors": _edge_values(python_k, ANCHORS_1_INDEXED),
        "cross_boosts": _edge_values(python_k, CROSS_BOOSTS_1_INDEXED),
    }

    if rust["available"]:
        rust_k = np.asarray(rust["matrix"], dtype=np.float64)
        parity["rust"] = {
            "available": True,
            "stats": _matrix_stats(rust_k),
            "max_abs_diff_vs_python": float(np.max(np.abs(rust_k - python_k))),
            "max_abs_diff_edge_vs_python": _max_diff_entry(rust_k, python_k, offdiag_only=False),
            "offdiag_max_abs_diff_vs_python": float(
                np.max(np.abs((rust_k - python_k)[~np.eye(n_layers, dtype=bool)]))
            ),
            "offdiag_max_abs_diff_edge_vs_python": _max_diff_entry(
                rust_k, python_k, offdiag_only=True
            ),
        }
    else:
        parity["rust"] = {"available": False, "error": rust.get("error")}

    if codebase["available"] and codebase_path is not None:
        codebase_k = np.asarray(codebase["matrix"], dtype=np.float64)
        parity["sibling_scpn_codebase"] = {
            "available": True,
            "authority": "legacy_context_only",
            "repo_git": _repo_git_info(codebase_path),
            "file": codebase.get("file"),
            "stats": _matrix_stats(codebase_k),
            "max_abs_diff_vs_python": float(np.max(np.abs(codebase_k - python_k))),
            "max_abs_diff_edge_vs_python": _max_diff_entry(
                codebase_k, python_k, offdiag_only=False
            ),
            "offdiag_max_abs_diff_vs_python": float(
                np.max(np.abs((codebase_k - python_k)[~np.eye(n_layers, dtype=bool)]))
            ),
            "offdiag_max_abs_diff_edge_vs_python": _max_diff_entry(
                codebase_k, python_k, offdiag_only=True
            ),
            "diagonal_convention": (
                "SCPN-CODEBASE zeroes the diagonal; scpn-quantum-control and Rust "
                "retain K_base on the diagonal while Hamiltonian compilers ignore self-edges."
            ),
            "cross_boost_convention": (
                "SCPN-CODEBASE overwrites cross-boost values; scpn-quantum-control "
                "and Rust use max(existing exponential, boost)."
            ),
            "current_use": (
                "Recorded to prevent accidental reuse of stale claims. It is not "
                "treated as the authoritative K_nm implementation for this audit."
            ),
        }
    else:
        parity["sibling_scpn_codebase"] = {
            "available": False,
            "authority": codebase.get("authority", "unavailable"),
            "error": codebase.get("error"),
        }

    measured_comparison = compare_measured_couplings(python_k, measured)
    promotion_readiness = measured_system_promotion_readiness(
        measured_comparison,
        n_layers=n_layers,
    )
    candidate_scan = evaluate_candidate_systems(candidate_dir, k_base=k_base, alpha=alpha)
    closed = bool(promotion_readiness["ready"])

    return {
        "schema_version": 3,
        "audit": "knm_physical_validation",
        "created_date": "2026-04-30",
        "command": command or sys.argv,
        "provenance": {
            "repo_root": str(REPO_ROOT),
            "git_commit": source_commit(Path(__file__)),
            "python": sys.version,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "numpy": np.__version__,
            "scpn_codebase": str(codebase_path) if codebase_path is not None else None,
            "measured_path": str(measured_path) if measured_path is not None else None,
            "candidate_dir": str(candidate_dir) if candidate_dir is not None else None,
        },
        "parameters": {
            "n_layers": n_layers,
            "k_base": k_base,
            "alpha": alpha,
            "anchor_source_label": "Paper 27 Table 2 constants in code",
            "cross_boost_source_label": "Paper 27 cross-hierarchy constants in code",
        },
        "implementation_parity": _jsonable(parity),
        "measured_system_comparison": _jsonable(measured_comparison),
        "measured_system_promotion_readiness": _jsonable(promotion_readiness),
        "candidate_system_scan": _jsonable(candidate_scan),
        "decision": {
            "current_label": (
                "validated_against_measured_system"
                if closed
                else "open_requires_measured_system_coupling_magnitudes"
            ),
            "physical_validation_closed": closed,
            "requires_ibm_hardware": False,
            "ibm_rationale": (
                "No IBM job is required for this gate unless K_nm is redefined as a "
                "QPU-device coupling-map claim. The current gap asks for measured "
                "system coupling magnitudes, not additional shot data."
            ),
            "next_gate": (
                "Promote one candidate only after a locked measured-system "
                "normalisation and per-edge uncertainty model are committed, or "
                "provide data/knm_physical_validation/measured_couplings.json with "
                "system name, units, normalisation, uncertainty, and source per edge."
            ),
        },
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse K_nm physical-validation audit options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--codebase", type=Path, default=DEFAULT_CODEBASE)
    parser.add_argument("--measured", type=Path, default=DEFAULT_MEASURED)
    parser.add_argument("--candidate-dir", type=Path, default=DEFAULT_CANDIDATE_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--n-layers", type=int, default=16)
    parser.add_argument("--k-base", type=float, default=0.45)
    parser.add_argument("--alpha", type=float, default=0.3)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the K_nm physical-validation audit and write its artefact."""
    args = parse_args(argv)
    payload = build_audit_payload(
        codebase_path=args.codebase.resolve() if args.codebase else None,
        measured_path=args.measured.resolve() if args.measured else None,
        candidate_dir=args.candidate_dir.resolve() if args.candidate_dir else None,
        n_layers=int(args.n_layers),
        k_base=float(args.k_base),
        alpha=float(args.alpha),
        command=[Path(sys.executable).name, *sys.argv],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(measured_record_json(payload, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote K_nm audit: {args.output}")
    print(f"Decision: {payload['decision']['current_label']}")
    print(f"Measured comparison: {payload['measured_system_comparison']['status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

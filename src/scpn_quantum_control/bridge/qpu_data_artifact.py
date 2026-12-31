# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — QPU Data Artifact
"""QPU-ready oscillator artifact with provenance gates."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

SCHEMA_VERSION = "scpn-quantum-control.qpu-data-artifact.v1"
SC_NEUROCORE_STREAM_SCHEMA = "sc-neurocore.scpn.datastream.v1"
REAL_SOURCE_MODES = frozenset({"recorded", "replay", "curated", "derived"})
SYNTHETIC_SOURCE_MODES = frozenset({"synthetic", "simulation", "fixture"})
ALL_SOURCE_MODES = REAL_SOURCE_MODES | SYNTHETIC_SOURCE_MODES
ARRAY_HASH_KEYS = frozenset({"K_nm_sha256", "omega_sha256", "theta0_sha256"})
SHA256_HEX_CHARS = frozenset("0123456789abcdef")

if TYPE_CHECKING:
    from ..kuramoto_core import KuramotoProblem


def _array_sha256(array: NDArray[np.float64]) -> str:
    contiguous = np.ascontiguousarray(array, dtype=np.float64)
    return hashlib.sha256(contiguous.tobytes()).hexdigest()


def _json_sha256(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _required_text(name: str, value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string")
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{name} must be non-empty")
    return stripped


def _optional_text(name: str, value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string")
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{name} must be non-empty")
    return stripped


def _require_mapping(name: str, value: Any) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return value


def _layer_assignment_tuple(value: Any) -> tuple[str, ...]:
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise ValueError("layer_assignments must be a sequence of strings")
    labels: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise ValueError("layer_assignments entries must be strings")
        label = item.strip()
        if not label:
            raise ValueError("layer_assignments entries must be non-empty")
        labels.append(label)
    return tuple(labels)


def _freeze_json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        frozen: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("metadata keys must be strings")
            frozen[key] = _freeze_json_value(item)
        return MappingProxyType(frozen)
    if isinstance(value, list | tuple):
        return tuple(_freeze_json_value(item) for item in value)
    if isinstance(value, bool | str) or value is None:
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not np.isfinite(value):
            raise ValueError("metadata floats must be finite")
        return value
    raise ValueError("metadata values must be JSON-compatible")


def _thaw_json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _thaw_json_value(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return [_thaw_json_value(item) for item in value]
    return value


def _verify_or_set_array_hash(
    hashes: dict[str, str],
    key: str,
    array: NDArray[np.float64] | None,
) -> None:
    if array is None:
        if key in hashes:
            raise ValueError(f"{key} is present but the corresponding array is absent")
        return
    digest = _array_sha256(array)
    supplied = hashes.get(key)
    if supplied is not None and supplied != digest:
        raise ValueError(f"{key} does not match the artifact array payload")
    hashes.setdefault(key, digest)


def _validate_hash_map(hashes: Mapping[str, Any]) -> dict[str, str]:
    validated: dict[str, str] = {}
    for key, value in _require_mapping("hashes", hashes).items():
        if key not in ARRAY_HASH_KEYS:
            raise ValueError(f"unknown hash key: {key}")
        validated[key] = _validate_sha256_hex(key, value)
    return validated


def _validate_sha256_hex(name: str, value: Any) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(char not in SHA256_HEX_CHARS for char in value)
    ):
        raise ValueError(f"{name} must be lowercase SHA-256 hex")
    return value


def _reject_implicit_numeric_coercion(name: str, value: Any) -> None:
    array = np.asarray(value, dtype=object)
    for item in array.flat:
        if isinstance(item, bool | np.bool_ | str | bytes | np.str_ | np.bytes_):
            raise ValueError(f"{name} entries must be numeric")
        if isinstance(item, complex | np.complexfloating):
            raise ValueError(f"{name} entries must be real numeric")


def _positive_finite_float(name: str, value: Any) -> float:
    if isinstance(value, bool | np.bool_ | str | bytes | np.str_ | np.bytes_):
        raise ValueError(f"{name} must be positive finite")
    if isinstance(value, complex | np.complexfloating):
        raise ValueError(f"{name} must be positive finite")
    try:
        scalar = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be positive finite") from exc
    if not np.isfinite(scalar) or scalar <= 0.0:
        raise ValueError(f"{name} must be positive finite")
    return scalar


def _positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _finite_float_array(name: str, value: Any, *, ndim: int) -> NDArray[np.float64]:
    _reject_implicit_numeric_coercion(name, value)
    try:
        array = np.array(value, dtype=np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a rectangular numeric array") from exc
    if array.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-D, got shape {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    array.setflags(write=False)
    return array


@dataclass(frozen=True)
class QPUDataArtifact:
    """Validated oscillator data ready for quantum-control compilation.

    ``K_nm`` follows the Phase Orchestrator convention: row ``i`` receives
    coupling from column ``j``. Current Kuramoto-XY circuits require a
    symmetric, non-negative, zero-diagonal matrix unless the caller explicitly
    opts into more specialised models.

    Attributes
    ----------
    domain
        Application domain that produced the oscillator data.
    source_name
        Human-readable source dataset or stream name.
    source_mode
        Provenance mode from ``ALL_SOURCE_MODES``.
    K_nm
        Finite symmetric non-negative coupling matrix with zero diagonal.
    omega
        Finite natural-frequency vector aligned with ``K_nm``.
    theta0
        Optional finite initial-phase vector aligned with ``omega``.
    layer_assignments
        Optional oscillator-to-layer labels.
    normalization
        Description of the applied normalization.
    extraction_method
        Description of the source-to-oscillator extraction method.
    source_timestamp
        Optional source acquisition timestamp.
    replay_id
        Optional reproducible source-run identifier.
    metadata
        Recursively immutable JSON-compatible provenance metadata.
    hashes
        SHA-256 digests of the canonical numeric arrays.

    """

    domain: str
    source_name: str
    source_mode: str
    K_nm: Any
    omega: Any
    theta0: Any | None = None
    layer_assignments: Sequence[str] = ()
    normalization: str = ""
    extraction_method: str = ""
    source_timestamp: str | None = None
    replay_id: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    hashes: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate, hash, copy, and freeze all artifact fields."""
        domain = _required_text("domain", self.domain)
        source_name = _required_text("source_name", self.source_name)
        source_mode = _required_text("source_mode", self.source_mode)
        normalization = _required_text("normalization", self.normalization)
        extraction_method = _required_text("extraction_method", self.extraction_method)
        source_timestamp = _optional_text("source_timestamp", self.source_timestamp)
        replay_id = _optional_text("replay_id", self.replay_id)
        K_nm = _finite_float_array("K_nm", self.K_nm, ndim=2)
        omega = _finite_float_array("omega", self.omega, ndim=1)
        theta0 = (
            None if self.theta0 is None else _finite_float_array("theta0", self.theta0, ndim=1)
        )
        layer_assignments = _layer_assignment_tuple(self.layer_assignments)
        metadata = dict(_require_mapping("metadata", self.metadata))
        hashes = _validate_hash_map(self.hashes)

        if source_mode not in ALL_SOURCE_MODES:
            raise ValueError(f"source_mode must be one of {sorted(ALL_SOURCE_MODES)}")
        if K_nm.shape[0] != K_nm.shape[1]:
            raise ValueError("K_nm must be square")
        if K_nm.shape[0] == 0:
            raise ValueError("K_nm must describe at least one oscillator")
        if omega.shape != (K_nm.shape[0],):
            raise ValueError(f"omega shape must be ({K_nm.shape[0]},), got {omega.shape}")
        if theta0 is not None and theta0.shape != omega.shape:
            raise ValueError(f"theta0 shape must match omega shape, got {theta0.shape}")
        if layer_assignments and len(layer_assignments) != K_nm.shape[0]:
            raise ValueError("layer_assignments length must match K_nm dimension")
        if np.any(np.diag(K_nm) != 0.0):
            raise ValueError("K_nm diagonal must be zero")
        if np.any(K_nm < 0.0):
            raise ValueError("K_nm must be non-negative; encode lag in alpha metadata")
        if not np.allclose(K_nm, K_nm.T, atol=1e-12, rtol=0.0):
            raise ValueError("K_nm must be symmetric for current Kuramoto-XY circuits")

        _verify_or_set_array_hash(hashes, "K_nm_sha256", K_nm)
        _verify_or_set_array_hash(hashes, "omega_sha256", omega)
        _verify_or_set_array_hash(hashes, "theta0_sha256", theta0)

        object.__setattr__(self, "domain", domain)
        object.__setattr__(self, "source_name", source_name)
        object.__setattr__(self, "source_mode", source_mode)
        object.__setattr__(self, "K_nm", K_nm)
        object.__setattr__(self, "omega", omega)
        object.__setattr__(self, "theta0", theta0)
        object.__setattr__(self, "layer_assignments", layer_assignments)
        object.__setattr__(self, "normalization", normalization)
        object.__setattr__(self, "extraction_method", extraction_method)
        object.__setattr__(self, "source_timestamp", source_timestamp)
        object.__setattr__(self, "replay_id", replay_id)
        object.__setattr__(self, "metadata", _freeze_json_value(metadata))
        object.__setattr__(self, "hashes", MappingProxyType(hashes))

    @property
    def n_oscillators(self) -> int:
        """Number of oscillators/qubits implied by the artifact."""
        return int(self.K_nm.shape[0])

    @property
    def is_synthetic(self) -> bool:
        """Whether this artifact is non-publication synthetic data."""
        return self.source_mode in SYNTHETIC_SOURCE_MODES

    def require_publication_safe(self) -> None:
        """Reject synthetic or insufficiently traceable artifacts.

        Raises
        ------
        ValueError
            If the source mode is synthetic or lacks a timestamp and replay ID.

        """
        if self.is_synthetic:
            raise ValueError("synthetic artifacts are not publication-safe")
        if not (self.source_timestamp or self.replay_id):
            raise ValueError("publication artifacts require source_timestamp or replay_id")

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-compatible hash-locked mapping.

        Returns
        -------
        dict[str, Any]
            Canonical artifact payload with an ``artifact_sha256`` digest.

        """
        payload = {
            "schema_version": SCHEMA_VERSION,
            "domain": self.domain,
            "source_name": self.source_name,
            "source_mode": self.source_mode,
            "K_nm": self.K_nm.tolist(),
            "omega": self.omega.tolist(),
            "theta0": None if self.theta0 is None else self.theta0.tolist(),
            "layer_assignments": list(self.layer_assignments),
            "normalization": self.normalization,
            "extraction_method": self.extraction_method,
            "source_timestamp": self.source_timestamp,
            "replay_id": self.replay_id,
            "metadata": _thaw_json_value(self.metadata),
            "hashes": dict(self.hashes),
        }
        payload["artifact_sha256"] = _json_sha256(payload)
        return payload

    def to_json(self, *, indent: int | None = 2) -> str:
        """Serialise to deterministic key-sorted JSON.

        Parameters
        ----------
        indent
            JSON indentation width, or ``None`` for compact output.

        Returns
        -------
        str
            Serialized hash-locked artifact.

        """
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True, allow_nan=False)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> QPUDataArtifact:
        """Load and validate an artifact from a mapping.

        Parameters
        ----------
        data
            Versioned artifact mapping, optionally carrying its artifact hash.

        Returns
        -------
        QPUDataArtifact
            Validated immutable artifact.

        Raises
        ------
        ValueError
            If the schema, fields, array hashes, or artifact hash are invalid.

        """
        data = _require_mapping("artifact payload", data)
        if data.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("unsupported QPU data artifact schema version")
        artifact = cls(
            domain=data["domain"],
            source_name=data["source_name"],
            source_mode=data["source_mode"],
            K_nm=data["K_nm"],
            omega=data["omega"],
            theta0=data.get("theta0"),
            layer_assignments=data.get("layer_assignments", []),
            normalization=data["normalization"],
            extraction_method=data["extraction_method"],
            source_timestamp=data.get("source_timestamp"),
            replay_id=data.get("replay_id"),
            metadata=data.get("metadata", {}),
            hashes=data.get("hashes", {}),
        )
        supplied_artifact_sha256 = data.get("artifact_sha256")
        if supplied_artifact_sha256 is not None:
            supplied_artifact_sha256 = _validate_sha256_hex(
                "artifact_sha256", supplied_artifact_sha256
            )
            computed_artifact_sha256 = artifact.to_dict()["artifact_sha256"]
            if supplied_artifact_sha256 != computed_artifact_sha256:
                raise ValueError("artifact_sha256 does not match the artifact payload")
        return artifact

    @classmethod
    def from_json(cls, payload: str) -> QPUDataArtifact:
        """Load and validate an artifact from JSON.

        Parameters
        ----------
        payload
            JSON-encoded versioned artifact mapping.

        Returns
        -------
        QPUDataArtifact
            Validated immutable artifact.

        """
        return cls.from_dict(json.loads(payload))

    @classmethod
    def from_scpn_datastream_payload(
        cls,
        payload: Mapping[str, Any],
        *,
        source_mode: str = "synthetic",
        domain: str = "scpn",
        source_name: str = "sc-neurocore-datastream",
        normalization: str = "sc-neurocore canonical stream",
        extraction_method: str = "sc_neurocore.scpn.datastream",
    ) -> QPUDataArtifact:
        """Adapt the current SC-NeuroCore datastream payload for smoke tests.

        The SC-NeuroCore stream generated by commit ``52bd3649`` is deterministic
        and useful for interface tests, but it is not a recorded source artifact.
        It therefore defaults to ``source_mode='synthetic'``.

        Parameters
        ----------
        payload
            Canonical ``sc-neurocore.scpn.datastream.v1`` payload.
        source_mode
            Smoke-test provenance mode for the adapted artifact.
        domain
            Domain label assigned to the artifact.
        source_name
            Source stream name assigned to the artifact.
        normalization
            Normalization description assigned to the artifact.
        extraction_method
            Extraction-method description assigned to the artifact.

        Returns
        -------
        QPUDataArtifact
            Hash-locked synthetic artifact with deterministic replay identity.

        Raises
        ------
        ValueError
            If the stream schema, replay fields, arrays, or identity fields are
            invalid, or if a non-smoke-test provenance mode is requested.

        """
        domain = _required_text("domain", domain)
        source_name = _required_text("source_name", source_name)
        source_mode = _required_text("source_mode", source_mode)
        normalization = _required_text("normalization", normalization)
        extraction_method = _required_text("extraction_method", extraction_method)
        payload = _require_mapping("SC-NeuroCore datastream payload", payload)
        if payload.get("schema_version") != SC_NEUROCORE_STREAM_SCHEMA:
            raise ValueError("unsupported SC-NeuroCore datastream schema version")
        if source_mode not in SYNTHETIC_SOURCE_MODES:
            raise ValueError("SC-NeuroCore datastream artifacts must be smoke-test modes")
        seed = payload.get("seed")
        if seed is None:
            raise ValueError("seed is required for SC-NeuroCore replay identity")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("seed must be an integer")
        K_nm = payload["knm"]
        omega = payload["omega_rad_s"]
        layer_ids = payload.get("layer_ids", [])
        n_layers = payload.get("n_layers")
        canonical_layer_ids = _layer_assignment_tuple(layer_ids)
        if isinstance(n_layers, bool) or not isinstance(n_layers, int):
            raise ValueError("n_layers must be an integer")
        if n_layers != len(canonical_layer_ids):
            raise ValueError("n_layers must match layer_ids length")
        dt_s = _positive_finite_float("dt_s", payload.get("dt_s"))
        n_steps = _positive_int("n_steps", payload.get("n_steps"))
        source_project = _required_text(
            "source_project", payload.get("source_project", "sc-neurocore")
        )
        canonical_K_nm = _finite_float_array("K_nm", K_nm, ndim=2).tolist()
        canonical_omega = _finite_float_array("omega", omega, ndim=1).tolist()
        canonical_payload = {
            "schema_version": SC_NEUROCORE_STREAM_SCHEMA,
            "source_project": source_project,
            "seed": seed,
            "dt_s": dt_s,
            "n_steps": n_steps,
            "n_layers": n_layers,
            "layer_ids": list(canonical_layer_ids),
            "knm": canonical_K_nm,
            "omega_rad_s": canonical_omega,
        }
        metadata = {
            "source_project": source_project,
            "dt_s": dt_s,
            "seed": seed,
            "n_steps": n_steps,
            "n_layers": n_layers,
            "payload_sha256": _json_sha256(canonical_payload),
        }
        return cls(
            domain=domain,
            source_name=source_name,
            source_mode=source_mode,
            K_nm=K_nm,
            omega=omega,
            layer_assignments=canonical_layer_ids,
            normalization=normalization,
            extraction_method=extraction_method,
            replay_id=f"seed:{seed}",
            metadata=metadata,
        )


def read_qpu_data_artifact(path: str | Path) -> QPUDataArtifact:
    """Read a QPU data artifact from JSON.

    Parameters
    ----------
    path
        Artifact JSON path.

    Returns
    -------
    QPUDataArtifact
        Validated immutable artifact.

    """
    return QPUDataArtifact.from_json(Path(path).read_text(encoding="utf-8"))


def write_qpu_data_artifact(path: str | Path, artifact: QPUDataArtifact) -> None:
    """Write a QPU data artifact to JSON.

    Parameters
    ----------
    path
        Destination JSON path.
    artifact
        Validated artifact to serialize with its digest.

    """
    Path(path).write_text(artifact.to_json() + "\n", encoding="utf-8")


def validate_qpu_data_artifact(
    artifact: QPUDataArtifact | Mapping[str, Any],
    *,
    require_publication_safe: bool = True,
) -> QPUDataArtifact:
    """Validate a QPU artifact and optionally enforce publication safety.

    Parameters
    ----------
    artifact
        Existing artifact or versioned artifact mapping.
    require_publication_safe
        Whether to reject synthetic or insufficiently traceable provenance.

    Returns
    -------
    QPUDataArtifact
        Validated immutable artifact.

    Raises
    ------
    ValueError
        If artifact validation or the requested publication-safety gate fails.

    """
    parsed = (
        artifact if isinstance(artifact, QPUDataArtifact) else QPUDataArtifact.from_dict(artifact)
    )
    if require_publication_safe:
        parsed.require_publication_safe()
    return parsed


def artifact_to_kuramoto_problem(artifact: QPUDataArtifact) -> KuramotoProblem:
    """Adapt a validated QPU data artifact to the public Kuramoto facade.

    Parameters
    ----------
    artifact : QPUDataArtifact
        Hash-locked oscillator artifact carrying a symmetric ``K_nm`` matrix
        and natural-frequency vector.

    Returns
    -------
    KuramotoProblem
        Immutable Kuramoto facade with provenance metadata copied from the
        artifact identity fields and artifact digest.

    """
    from ..kuramoto_core import build_kuramoto_problem

    artifact_digest = str(artifact.to_dict()["artifact_sha256"])
    metadata: dict[str, str | None] = {
        "artifact_sha256": artifact_digest,
        "domain": artifact.domain,
        "extraction_method": artifact.extraction_method,
        "normalization": artifact.normalization,
        "replay_id": artifact.replay_id,
        "source_mode": artifact.source_mode,
        "source_name": artifact.source_name,
        "source_timestamp": artifact.source_timestamp,
    }
    return build_kuramoto_problem(
        np.array(artifact.K_nm, dtype=np.float64, copy=True),
        np.array(artifact.omega, dtype=np.float64, copy=True),
        metadata=metadata,
    )


def artifact_from_arrays(
    *,
    domain: str,
    source_name: str,
    source_mode: str,
    K_nm: NDArray[np.float64] | Sequence[Sequence[float]],
    omega: NDArray[np.float64] | Sequence[float],
    normalization: str,
    extraction_method: str,
    theta0: NDArray[np.float64] | Sequence[float] | None = None,
    layer_assignments: Sequence[str] = (),
    source_timestamp: str | None = None,
    replay_id: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> QPUDataArtifact:
    """Construct a QPU data artifact from oscillator arrays.

    Parameters
    ----------
    domain
        Application domain that produced the oscillator data.
    source_name
        Source dataset or stream name.
    source_mode
        Provenance mode from ``ALL_SOURCE_MODES``.
    K_nm
        Coupling matrix.
    omega
        Natural-frequency vector.
    normalization
        Applied normalization description.
    extraction_method
        Source-to-oscillator extraction description.
    theta0
        Optional initial-phase vector.
    layer_assignments
        Optional oscillator-to-layer labels.
    source_timestamp
        Optional source acquisition timestamp.
    replay_id
        Optional reproducible source-run identifier.
    metadata
        Optional JSON-compatible provenance metadata.

    Returns
    -------
    QPUDataArtifact
        Validated immutable and hash-locked artifact.

    """
    return QPUDataArtifact(
        domain=domain,
        source_name=source_name,
        source_mode=source_mode,
        K_nm=K_nm,
        omega=omega,
        theta0=theta0,
        layer_assignments=layer_assignments,
        normalization=normalization,
        extraction_method=extraction_method,
        source_timestamp=source_timestamp,
        replay_id=replay_id,
        metadata={} if metadata is None else metadata,
    )


__all__ = [
    "ALL_SOURCE_MODES",
    "QPUDataArtifact",
    "REAL_SOURCE_MODES",
    "SCHEMA_VERSION",
    "SC_NEUROCORE_STREAM_SCHEMA",
    "SYNTHETIC_SOURCE_MODES",
    "artifact_to_kuramoto_problem",
    "artifact_from_arrays",
    "read_qpu_data_artifact",
    "validate_qpu_data_artifact",
    "write_qpu_data_artifact",
]

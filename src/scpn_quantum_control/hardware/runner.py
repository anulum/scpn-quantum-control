# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Runner
"""IBM Quantum hardware runner.

Handles authentication, backend selection, transpilation, job submission,
and result collection. Falls back to AerSimulator when no hardware available.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

from ..dense_budget import require_dense_allocation
from ..structured_log_fallback import get_structured_logger as _get_structured_logger
from .backends import QuantumBackendDescriptor, describe_backend
from .measured_record import measured_record_json

if TYPE_CHECKING:
    from ..mitigation.zne import ZNEResult

_slog = _get_structured_logger(__name__)


def _require_local_statevector_simulator(
    circuit: QuantumCircuit,
    max_dense_gib: float | None,
    *,
    label: str = "local statevector simulator",
) -> None:
    """Guard local statevector simulator paths before exponential allocation."""
    require_dense_allocation(
        circuit.num_qubits,
        rank=1,
        max_gib=max_dense_gib,
        label=label,
    )


def _extract_counts(pub_result: Any) -> dict[str, int]:
    """Extract counts from a SamplerV2 PubResult DataBin.

    Handles both 'meas' (legacy) and user-named classical registers
    ('c', 'cr', 'c0', etc.) robustly. Qiskit-ibm-runtime 0.46+ uses the
    actual register name from the circuit, not a hard-coded 'meas'.
    """
    data = pub_result.data
    # Try explicit final-readout register names before generic/monitor names.
    for reg_name in ("readout", "meas", "c", "cr", "c0"):
        reg = getattr(data, reg_name, None)
        if reg is not None and hasattr(reg, "get_counts"):
            counts: dict[str, int] = reg.get_counts()
            return counts
    # Fallback: introspect all attributes
    for attr in dir(data):
        if attr.startswith("_"):
            continue
        obj = getattr(data, attr, None)
        if obj is not None and hasattr(obj, "get_counts"):
            counts_fb: dict[str, int] = obj.get_counts()
            return counts_fb
    raise RuntimeError(
        f"Could not find classical register with counts in DataBin "
        f"(attrs: {[a for a in dir(data) if not a.startswith('_')]})"
    )


@dataclass
class JobResult:
    """Result from a single hardware or simulator job."""

    job_id: str
    backend_name: str
    experiment_name: str
    counts: dict[str, int] | None = None
    expectation_values: NDArray[np.float64] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    wall_time_s: float = 0.0
    timestamp: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict."""
        d = {
            "job_id": self.job_id,
            "backend": self.backend_name,
            "experiment": self.experiment_name,
            "wall_time_s": self.wall_time_s,
            "timestamp": self.timestamp,
            "metadata": self.metadata,
        }
        if self.counts is not None:
            d["counts"] = self.counts
        if self.expectation_values is not None:
            d["expectation_values"] = self.expectation_values.tolist()
        return d


class HardwareRunner:
    """Manages IBM Quantum backend lifecycle.

    Usage:
        runner = HardwareRunner(token="...")  # or token from saved account
        runner.connect()
        result = runner.run_sampler(circuit, shots=10000, name="my_experiment")
    """

    # Lazy accessor so test monkeypatch.setenv + reload_config() works.
    @staticmethod
    def _default_instance() -> str:
        """IBM instance CRN from SCPNConfig (preferred) or env-var fallback.

        Reads via :class:`scpn_quantum_control.config.SCPNConfig` when
        that extra is installed so the rest of the codebase sees a single
        source of truth; falls back to the raw ``SCPN_IBM_CRN`` env var
        and then the legacy ``SCPN_IBM_INSTANCE`` env var for minimal
        installs without the ``[config]`` extra.
        """
        try:
            from ..config import get_config

            return get_config().ibm_instance
        except Exception:
            return os.environ.get("SCPN_IBM_CRN") or os.environ.get("SCPN_IBM_INSTANCE", "")

    # Backward-compat class attribute — existing callers treat it like a
    # static lookup. The staticmethod above is the authoritative path.
    DEFAULT_INSTANCE = os.environ.get("SCPN_IBM_CRN") or os.environ.get("SCPN_IBM_INSTANCE", "")

    def __init__(
        self,
        token: str | None = None,
        channel: str = "ibm_cloud",
        instance: str | None = None,
        backend_name: str | None = None,
        use_simulator: bool = False,
        optimization_level: int = 2,
        resilience_level: int = 2,
        use_fractional_gates: bool = True,
        results_dir: str = "results",
        noise_model: Any = None,
        max_dense_gib: float | None = None,
        seed_transpiler: int = 20260718,
    ) -> None:
        """Configure runner. Call connect() before submitting jobs.

        resilience_level: IBM Runtime error mitigation level.
            0 = no mitigation
            1 = TREX (readout error mitigation)
            2 = PEA (probabilistic error amplification + noise learning + extrapolation)
            Default changed to 2 (PEA) for better accuracy on Heron r2+.
        use_fractional_gates: Enable native RZZ on Heron r2+ (50-68% depth reduction).
            Requires Qiskit >= 1.3 and a backend that supports fractional gates.
            Falls back gracefully if the backend does not support them.
        """
        self.token = token
        self.channel = channel
        self.instance = instance or self._default_instance()
        self._backend_name = backend_name
        self.use_simulator = use_simulator
        self.optimization_level = optimization_level
        self.resilience_level = resilience_level
        self.use_fractional_gates = use_fractional_gates
        self.seed_transpiler = seed_transpiler
        self.results_dir = Path(results_dir)
        try:
            self.results_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            self.results_dir = Path(tempfile.gettempdir()) / "scpn_results"
            self.results_dir.mkdir(parents=True, exist_ok=True)
        self._noise_model = noise_model
        self.max_dense_gib = max_dense_gib

        self._service: Any = None
        self._backend: Any = None
        self._pm: Any = None
        self._calls = 0
        self._retained_jobs: dict[str, Any] = {}
        self._backend_descriptor: QuantumBackendDescriptor | None = None

    def connect(self) -> None:
        """Authenticate and select backend."""
        if self.use_simulator:
            self._connect_simulator()
            return

        from qiskit_ibm_runtime import QiskitRuntimeService

        if self.token:
            self._service = QiskitRuntimeService(
                channel=self.channel,
                token=self.token,
                instance=self.instance,
            )
        else:
            self._service = QiskitRuntimeService()

        if self._service is None:
            raise RuntimeError("call connect() first")
        if self._backend_name:
            self._backend = self._service.backend(self._backend_name)
        else:
            self._backend = self._service.least_busy(operational=True, simulator=False)

        if self._backend is None:
            raise RuntimeError("call connect() first")
        self._backend_descriptor = describe_backend("qiskit_ibm")
        self._pm = generate_preset_pass_manager(
            backend=self._backend,
            optimization_level=self.optimization_level,
            seed_transpiler=self.seed_transpiler,
        )
        _slog.info(
            "backend_connected",
            backend=self._backend.name,
            qubits=self._backend.num_qubits,
            mode="hardware",
            provider=self._backend_descriptor.provider,
            submit_requires_approval=self._backend_descriptor.submit_requires_approval,
        )

    def _connect_simulator(self) -> None:
        simulator_kind = "aer"
        try:
            from qiskit_aer import AerSimulator

            if self._noise_model is not None:
                self._backend = AerSimulator(noise_model=self._noise_model)
            else:
                self._backend = AerSimulator()
        except Exception as exc:
            from qiskit.providers.basic_provider import BasicSimulator

            simulator_kind = "basic"
            self._backend = BasicSimulator()
            if self._noise_model is not None:
                _slog.warning(
                    "aer_unavailable_noise_model_ignored",
                    reason=str(exc),
                    fallback=self._backend.name,
                )
            else:
                _slog.warning(
                    "aer_unavailable_using_basic_simulator",
                    reason=str(exc),
                    fallback=self._backend.name,
                )
        self._backend_descriptor = describe_backend("qiskit_aer")
        basis = ["ecr", "id", "rz", "sx", "x"]
        if self.use_fractional_gates:
            basis.extend(["rx", "rzz"])
        self._pm = generate_preset_pass_manager(
            optimization_level=self.optimization_level,
            basis_gates=basis,
            seed_transpiler=self.seed_transpiler,
        )
        _slog.info(
            "backend_connected",
            backend=self.backend_name,
            mode="simulator",
            simulator_kind=simulator_kind,
            noisy=self._noise_model is not None,
            provider=self._backend_descriptor.provider,
            can_submit=self._backend_descriptor.can_submit,
        )

    @property
    def backend(self) -> Any:
        """Active Qiskit backend (None before connect())."""
        return self._backend

    @property
    def backend_name(self) -> str:
        """Backend name string, or 'not_connected' before connect()."""
        if self._backend is None:
            return "not_connected"
        return getattr(self._backend, "name", "aer_simulator")

    @property
    def backend_descriptor(self) -> QuantumBackendDescriptor:
        """Provider-neutral descriptor for the connected execution route."""
        if self._backend_descriptor is None:
            raise RuntimeError("call connect() first")
        return self._backend_descriptor

    def calibration_snapshot(self) -> dict[str, Any]:
        """Capture the connected backend's calibration for archival in a result pack.

        Returns a JSON-serialisable snapshot (backend name, seed_transpiler,
        median T1/T2 and readout error, and the calibration date) so every run's
        result pack can carry the device state it was measured against, closing
        the "no archived calibration snapshot" reproducibility gap. Returns a
        ``{"available": False}`` record when the backend exposes no properties
        (e.g. a local simulator).
        """
        if self._backend is None:
            raise RuntimeError("call connect() first")
        snapshot: dict[str, Any] = {
            "backend": self.backend_name,
            "seed_transpiler": self.seed_transpiler,
        }
        properties = getattr(self._backend, "properties", None)
        props = properties() if callable(properties) else None
        if props is None:
            snapshot["available"] = False
            return snapshot
        n = getattr(self._backend, "num_qubits", 0)
        t1 = [props.t1(q) for q in range(n) if props.t1(q)]
        t2 = [props.t2(q) for q in range(n) if props.t2(q)]
        readout = [props.readout_error(q) for q in range(n) if props.readout_error(q) is not None]
        snapshot.update(
            available=True,
            last_update_date=str(getattr(props, "last_update_date", None)),
            num_qubits=n,
            t1_median_us=(float(np.median(t1)) * 1e6 if t1 else None),
            t2_median_us=(float(np.median(t2)) * 1e6 if t2 else None),
            readout_error_median=(float(np.median(readout)) if readout else None),
        )
        return snapshot

    def transpile(self, circuit: QuantumCircuit) -> QuantumCircuit:
        """Transpile circuit for target backend."""
        if self._pm is None:
            raise RuntimeError("call connect() first")
        return self._pm.run(circuit)

    def transpile_observable(
        self, obs: SparsePauliOp, isa_circuit: QuantumCircuit
    ) -> SparsePauliOp:
        """Map observable to transpiled circuit layout."""
        return obs.apply_layout(isa_circuit.layout)

    def circuit_stats(self, isa_circuit: QuantumCircuit) -> dict[str, int]:
        """Return depth, gate counts, qubit count for transpiled circuit."""
        ops = isa_circuit.count_ops()
        return {
            "depth": isa_circuit.depth(),
            "n_qubits": isa_circuit.num_qubits,
            "ecr_gates": ops.get("ecr", 0),
            "total_gates": sum(ops.values()),
        }

    def _log_job(self, job_id: str, name: str) -> None:
        """Append job metadata to jobs.json for recovery."""
        jobs_path = self.results_dir / "jobs.json"
        entries: list[dict[str, Any]] = []
        if jobs_path.exists():
            with open(jobs_path) as f:
                entries = json.load(f)
        entries.append(
            {
                "job_id": job_id,
                "name": name,
                "timestamp": datetime.now().isoformat(),
                "backend": self.backend_name,
            }
        )
        with open(jobs_path, "w") as f:
            json.dump(entries, f, indent=2, allow_nan=False)

    def retain_job(self, job: Any) -> None:
        """Keep a submitted job until its results are stored.

        The handle of a job is known here even when it could not be stored
        elsewhere, and a job of the local simulator can be found again only
        here, because no service returns it. The job stays in this process
        until it is released or the runner ends; nothing of it is written to
        disk.

        Parameters
        ----------
        job
            Native job that the installed SDK returned.

        """
        self._retained_jobs[str(job.job_id())] = job

    def release_job(self, job_id: str) -> None:
        """Forget a retained job whose results are stored elsewhere.

        Parameters
        ----------
        job_id
            Handle of a job. An unknown handle changes nothing.

        """
        self._retained_jobs.pop(job_id, None)

    @property
    def retained_job_ids(self) -> tuple[str, ...]:
        """Handles of the retained jobs, the oldest first."""
        return tuple(self._retained_jobs)

    def retrieve_job(self, job_id: str) -> Any:
        """Return a submitted job by its handle and submit nothing.

        Parameters
        ----------
        job_id
            Native provider handle.

        Returns
        -------
        Any
            The job of the connected service. Without a service, as with the
            local simulator, the retained job.

        Raises
        ------
        RuntimeError
            If no service is connected and no retained job has this handle.

        """
        if self._service is not None:
            return self._service.job(job_id)
        if job_id not in self._retained_jobs:
            raise RuntimeError("call connect() first (hardware mode required)")
        return self._retained_jobs[job_id]

    def run_sampler(
        self,
        circuits: list[QuantumCircuit] | QuantumCircuit,
        shots: int = 10000,
        name: str = "experiment",
        timeout_s: float = 600,
    ) -> list[JobResult]:
        """Submit circuits via SamplerV2, return counts."""
        if isinstance(circuits, QuantumCircuit):
            circuits = [circuits]

        isa_circuits = [self.transpile(qc) for qc in circuits]

        self._calls += 1
        if self._calls <= 3:
            for i, isa in enumerate(isa_circuits):
                stats = self.circuit_stats(isa)
                _slog.debug(
                    "circuit_stats",
                    circuit_index=i,
                    depth=stats["depth"],
                    ecr_gates=stats["ecr_gates"],
                    qubits=stats["n_qubits"],
                )

        if self.use_simulator:
            return self._run_sampler_simulator(isa_circuits, shots, name)

        from qiskit_ibm_runtime import SamplerV2 as Sampler

        sampler = Sampler(mode=self._backend)
        sampler.options.default_shots = shots

        t0 = time.time()
        job = sampler.run(isa_circuits)
        job_id = job.job_id()
        _slog.info(
            "job_submitted",
            job_id=job_id,
            backend=self.backend_name,
            experiment=name,
            shots=shots,
            n_circuits=len(isa_circuits),
        )
        self._log_job(job_id, name)

        result = job.result(timeout=timeout_s)
        wall = time.time() - t0

        results = []
        for i, pub_result in enumerate(result):
            counts = _extract_counts(pub_result)
            jr = JobResult(
                job_id=job_id,
                backend_name=self.backend_name,
                experiment_name=f"{name}_{i}",
                counts=counts,
                wall_time_s=wall,
                timestamp=datetime.now().isoformat(),
                metadata=self.circuit_stats(isa_circuits[i]),
            )
            results.append(jr)
        return results

    def run_estimator(
        self,
        circuit: QuantumCircuit,
        observables: list[SparsePauliOp],
        parameter_values: list[list[float]] | None = None,
        name: str = "experiment",
        timeout_s: float = 600,
    ) -> JobResult:
        """Submit circuit+observables via EstimatorV2, return expectation values."""
        isa_circuit = self.transpile(circuit)
        isa_obs = [self.transpile_observable(obs, isa_circuit) for obs in observables]
        stats = self.circuit_stats(isa_circuit)
        _slog.debug(
            "circuit_stats",
            depth=stats["depth"],
            ecr_gates=stats["ecr_gates"],
            qubits=stats["n_qubits"],
            mode="estimator",
        )

        if self.use_simulator:
            return self._run_estimator_simulator(
                isa_circuit, isa_obs, parameter_values, name, stats
            )

        from qiskit_ibm_runtime import EstimatorV2 as Estimator

        estimator = Estimator(mode=self._backend)
        estimator.options.resilience_level = self.resilience_level

        pubs: list[Any] = [(isa_circuit, isa_obs)]
        if parameter_values is not None:
            pubs = [(isa_circuit, isa_obs, pv) for pv in parameter_values]

        t0 = time.time()
        job = estimator.run(pubs)
        job_id = job.job_id()
        _slog.info(
            "job_submitted",
            job_id=job_id,
            backend=self.backend_name,
            experiment=name,
            mode="estimator",
            n_pubs=len(pubs),
        )
        self._log_job(job_id, name)

        result = job.result(timeout=timeout_s)
        wall = time.time() - t0

        evs = np.array([r.data.evs for r in result])
        return JobResult(
            job_id=job_id,
            backend_name=self.backend_name,
            experiment_name=name,
            expectation_values=evs,
            wall_time_s=wall,
            timestamp=datetime.now().isoformat(),
            metadata=stats,
        )

    def _run_sampler_simulator(
        self, isa_circuits: list[Any], shots: int, name: str
    ) -> list[JobResult]:
        from qiskit import transpile as qk_transpile

        results = []
        t0 = time.time()
        for i, qc in enumerate(isa_circuits):
            _require_local_statevector_simulator(qc, self.max_dense_gib)
            tc = qk_transpile(qc, self._backend)
            job = self._backend.run(tc, shots=shots)
            counts = job.result().get_counts()
            wall = time.time() - t0
            jr = JobResult(
                job_id=f"sim_{i}",
                backend_name=self.backend_name,
                experiment_name=f"{name}_{i}",
                counts=counts,
                wall_time_s=wall,
                timestamp=datetime.now().isoformat(),
                metadata=self.circuit_stats(qc),
            )
            results.append(jr)
        return results

    def _run_estimator_simulator(
        self,
        isa_circuit: Any,
        isa_obs: Any,
        parameter_values: Any,
        name: str,
        stats: dict[str, Any],
    ) -> JobResult:
        from qiskit.quantum_info import Statevector

        _require_local_statevector_simulator(isa_circuit, self.max_dense_gib)
        t0 = time.time()
        if parameter_values is not None:
            all_evs = []
            for pv in parameter_values:
                bound = isa_circuit.assign_parameters(pv)
                sv = Statevector.from_instruction(bound)
                evs = [float(sv.expectation_value(obs).real) for obs in isa_obs]
                all_evs.append(evs)
            evs_arr = np.array(all_evs)
        else:
            sv = Statevector.from_instruction(isa_circuit)
            evs_arr = np.array([float(sv.expectation_value(obs).real) for obs in isa_obs])
        wall = time.time() - t0
        return JobResult(
            job_id="sim_estimator",
            backend_name=self.backend_name,
            experiment_name=name,
            expectation_values=evs_arr,
            wall_time_s=wall,
            timestamp=datetime.now().isoformat(),
            metadata=stats,
        )

    def run_estimator_zne(
        self,
        circuit: QuantumCircuit,
        observables: list[SparsePauliOp],
        scales: list[int] | None = None,
        order: int = 1,
        name: str = "zne_experiment",
    ) -> ZNEResult:
        """Run ZNE: fold circuit at multiple noise scales, extrapolate to zero."""
        from ..mitigation.zne import gate_fold_circuit, zne_extrapolate

        if scales is None:
            scales = [1, 3, 5]

        evs_per_scale = []
        for s in scales:
            folded = gate_fold_circuit(circuit, s)
            result = self.run_estimator(folded, observables, name=f"{name}_s{s}")
            if result.expectation_values is None:
                raise ValueError("job returned no expectation values")
            evs_per_scale.append(float(np.mean(result.expectation_values)))

        return zne_extrapolate(scales, evs_per_scale, order=order)

    def transpile_with_dd(
        self,
        circuit: QuantumCircuit,
        dd_sequence: list[str] | None = None,
    ) -> QuantumCircuit:
        """Transpile with Qiskit's PadDynamicalDecoupling pass.

        Default sequence is XY4: [X, Y, X, Y].
        """
        from qiskit.circuit.library import XGate, YGate
        from qiskit.transpiler import PassManager
        from qiskit.transpiler.exceptions import TranspilerError
        from qiskit.transpiler.passes import PadDynamicalDecoupling

        if self._pm is None:
            raise RuntimeError("call connect() first")
        isa = self._pm.run(circuit)

        if dd_sequence is None:
            dd_sequence_gates = [XGate(), YGate(), XGate(), YGate()]
        else:
            gate_map = {"x": XGate, "y": YGate}
            dd_sequence_gates = [gate_map[g.lower()]() for g in dd_sequence]

        dd_pm = PassManager(
            [
                PadDynamicalDecoupling(
                    durations=None,
                    dd_sequence=dd_sequence_gates,
                    target=getattr(self._backend, "target", None),
                ),
            ]
        )
        try:
            return dd_pm.run(isa)
        except (ValueError, TypeError, TranspilerError) as exc:
            logging.getLogger(__name__).warning(
                "DD pass failed, returning original circuit: %s", exc
            )
            return isa

    def _calibration_for_pack(self) -> dict[str, Any]:
        """Best-effort calibration snapshot for embedding in a saved pack.

        Mirrors provenance's fail-open contract: a save must never be
        blocked by calibration capture. When the runner is not connected
        (``connect()`` never called), returns an ``available: False``
        record naming the reason rather than raising.
        """
        if self._backend is None:
            return {"available": False, "reason": "not connected"}
        return self.calibration_snapshot()

    def save_result(
        self, result: JobResult | list[JobResult], filename: str | None = None
    ) -> Path:
        """Save result(s) to JSON in `results_dir` with provenance.

        A `provenance` block is embedded at the top level of the
        output document describing the git state, installed package
        versions, Python runtime, and host of the writer. Outsiders
        use it to trace published numbers back to a specific commit.

        A `calibration` block records the device state (backend name,
        ``seed_transpiler``, median T1/T2 and readout error, calibration
        date) the run was measured against, so every pack carries the
        calibration snapshot needed to reproduce it.

        A number that is not finite never stops the save: the file holds null in
        its place, and the top-level key ``not_finite`` names the place and the
        value.
        """
        from .provenance import capture_provenance

        payload: dict[str, Any]
        if isinstance(result, list):
            payload = {
                "results": [r.to_dict() for r in result],
                "provenance": capture_provenance(),
                "calibration": self._calibration_for_pack(),
            }
        else:
            payload = result.to_dict()
            payload["provenance"] = capture_provenance()
            payload["calibration"] = self._calibration_for_pack()

        if filename is None:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            name = result.experiment_name if isinstance(result, JobResult) else "batch"
            filename = f"{name}_{ts}.json"

        path = self.results_dir / filename
        path.write_text(measured_record_json(payload), encoding="utf-8")
        _slog.info("result_saved", path=str(path))
        return path

    @staticmethod
    def save_token(token: str, instance: str | None = None, channel: str = "ibm_cloud") -> None:
        """Save IBM Quantum API token to disk (one-time setup)."""
        from qiskit_ibm_runtime import QiskitRuntimeService

        inst = instance or HardwareRunner._default_instance()
        QiskitRuntimeService.save_account(
            channel=channel,
            token=token,
            instance=inst,
            overwrite=True,
        )
        _slog.info("token_saved", channel=channel)

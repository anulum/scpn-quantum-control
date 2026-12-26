# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Phase Vector QNode Transforms
"""Executable vector-output phase-QNode Jacobian and native vmap evidence."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..differentiable import Parameter, ParameterShiftRule
from ..real_inputs import checked_scalar_objective, read_real_array
from .derivative_coordinates import snapshot_parameters
from .param_shift import parameter_shift_gradient, parameter_shift_hessian
from .qnode_execution_counts import (
    CallMeter,
    ExecutionCounts,
    count_execution,
    validate_execution_terms,
)
from .qnode_shared_probes import checked_product, shared_derivative, validate_reuse
from .transform_nesting import GradientTransformNestingPlan, plan_gradient_transform_nesting

FloatArray: TypeAlias = NDArray[np.float64]
ScalarObjective = Callable[[FloatArray], float]
VectorObjective = Callable[[FloatArray], ArrayLike]

EVIDENCE_CLASS = "phase_qnode_vector_transform_execution"
CLAIM_BOUNDARY = (
    "supported deterministic native local vector-output phase-QNode Jacobian, "
    "vector-output phase-QNode directional transforms, and manual vmap(grad) evidence only; not provider "
    "vectorization, hardware execution, or arbitrary framework-native transform algebra"
)


@dataclass(frozen=True)
class PhaseQNodeVectorTransformResult:
    """Execution or fail-closed evidence for vector-QNode transforms."""

    transform: str
    plan: GradientTransformNestingPlan
    supported: bool
    params: FloatArray | None
    values: FloatArray | None
    jacobian: FloatArray | None
    hessian_tensor: FloatArray | None
    tangent: FloatArray | None
    cotangent: FloatArray | None
    jvp: FloatArray | None
    vjp: FloatArray | None
    batched_params: FloatArray | None
    batched_values: FloatArray | None
    batched_gradients: FloatArray | None
    parameter_shift_evaluations: int
    failure_reason: str
    evidence_class: str = EVIDENCE_CLASS
    claim_boundary: str = CLAIM_BOUNDARY
    hardware_execution: bool = False
    execution_counts: ExecutionCounts | None = None
    shared_probes: bool = False

    @property
    def fail_closed(self) -> bool:
        """True when execution was intentionally refused."""
        return not self.supported

    @property
    def output_dim(self) -> int:
        """The vector-output dimension for Jacobian records."""
        return 0 if self.values is None else int(self.values.size)

    @property
    def batch_size(self) -> int:
        """The batch size for vmap records."""
        return 0 if self.batched_params is None else int(self.batched_params.shape[0])

    def to_dict(self) -> dict[str, object]:
        """Return JSON-ready vector-transform evidence."""
        return {
            "transform": self.transform,
            "plan": self.plan.to_dict(),
            "supported": self.supported,
            "fail_closed": self.fail_closed,
            "params": None if self.params is None else self.params.tolist(),
            "values": None if self.values is None else self.values.tolist(),
            "jacobian": None if self.jacobian is None else self.jacobian.tolist(),
            "hessian_tensor": (
                None if self.hessian_tensor is None else self.hessian_tensor.tolist()
            ),
            "tangent": None if self.tangent is None else self.tangent.tolist(),
            "cotangent": None if self.cotangent is None else self.cotangent.tolist(),
            "jvp": None if self.jvp is None else self.jvp.tolist(),
            "vjp": None if self.vjp is None else self.vjp.tolist(),
            "batched_params": (
                None if self.batched_params is None else self.batched_params.tolist()
            ),
            "batched_values": (
                None if self.batched_values is None else self.batched_values.tolist()
            ),
            "batched_gradients": (
                None if self.batched_gradients is None else self.batched_gradients.tolist()
            ),
            "output_dim": self.output_dim,
            "batch_size": self.batch_size,
            "parameter_shift_evaluations": self.parameter_shift_evaluations,
            **({"shared_probes": True} if self.shared_probes else {}),
            "execution_counts": None
            if self.execution_counts is None
            else self.execution_counts.to_dict(),
            "failure_reason": self.failure_reason,
            "evidence_class": self.evidence_class,
            "claim_boundary": self.claim_boundary,
            "hardware_execution": self.hardware_execution,
        }


@dataclass(frozen=True)
class PhaseQNodeVectorTransformReadinessSuiteResult:
    """Readiness evidence for supported and blocked vector QNode transforms."""

    records: tuple[PhaseQNodeVectorTransformResult, ...]
    evidence_class: str = EVIDENCE_CLASS
    claim_boundary: str = CLAIM_BOUNDARY
    hardware_execution: bool = False

    @property
    def record_count(self) -> int:
        """Total records."""
        return len(self.records)

    @property
    def supported_count(self) -> int:
        """Supported records."""
        return sum(1 for record in self.records if record.supported)

    @property
    def fail_closed_count(self) -> int:
        """Fail-closed records."""
        return sum(1 for record in self.records if record.fail_closed)

    @property
    def total_parameter_shift_evaluations(self) -> int:
        """Total parameter-shift evaluations across supported records."""
        return sum(record.parameter_shift_evaluations for record in self.records)

    @property
    def passed(self) -> bool:
        """True when supported routes execute and unsafe routes refuse."""
        supported = {record.transform for record in self.records if record.supported}
        return (
            {"jacfwd", "jacrev", "jvp", "vjp", "hessian", "vmap.grad"}.issubset(supported)
            and self.fail_closed_count >= 3
            and not self.hardware_execution
        )

    def to_dict(self) -> dict[str, object]:
        """Return JSON-ready suite evidence."""
        return {
            "passed": self.passed,
            "record_count": self.record_count,
            "supported_count": self.supported_count,
            "fail_closed_count": self.fail_closed_count,
            "total_parameter_shift_evaluations": self.total_parameter_shift_evaluations,
            "records": [record.to_dict() for record in self.records],
            "evidence_class": self.evidence_class,
            "claim_boundary": self.claim_boundary,
            "hardware_execution": self.hardware_execution,
        }


def _evaluate_vector_jacobian(
    objective: VectorObjective,
    params: FloatArray,
    *,
    parameters: Sequence[Parameter] | None,
    rule: ParameterShiftRule | None,
    shift_terms: int,
    meter: CallMeter,
    assume_pure: bool,
    checked_base: FloatArray | None = None,
) -> tuple[FloatArray, FloatArray, int]:
    vector_value = (
        _as_vector_output("objective(params)", meter.base(objective, params.copy()))
        if checked_base is None
        else checked_base
    )
    if assume_pure:
        jacobian = shared_derivative(
            objective, params, vector_value, meter, parameters, rule, second=False
        )
        return (
            vector_value,
            jacobian,
            _parameter_shift_evaluations(params.size, vector_value.size, shift_terms),
        )
    rows: list[FloatArray] = []
    objective = meter.kernel(objective)
    for output_index in range(vector_value.size):
        objective.restart()

        def scalar_component(candidate: FloatArray, *, index: int = output_index) -> float:
            candidate_value = _as_vector_output(
                "objective(shifted_params)",
                objective(candidate.copy()),
                width=vector_value.size,
            )
            return float(candidate_value[index])

        rows.append(
            parameter_shift_gradient(
                scalar_component,
                params,
                parameters=parameters,
                rule=rule,
            )
        )

    jacobian = np.vstack(rows).astype(np.float64, copy=True)
    evaluations = _parameter_shift_evaluations(params.size, vector_value.size, shift_terms)
    return vector_value, jacobian, evaluations


def execute_phase_qnode_vector_jacobian(
    transform: str,
    objective: VectorObjective,
    params: ArrayLike,
    *,
    gate: str = "ry",
    observable: str = "pauli_expectation",
    backend: str = "statevector",
    adapter: str = "native",
    shots: int | None = None,
    shift_terms: int = 1,
    allow_hardware: bool = False,
    assume_pure: bool = False,
    parameters: Sequence[Parameter] | None = None,
    rule: ParameterShiftRule | None = None,
) -> PhaseQNodeVectorTransformResult:
    """Execute a deterministic native vector-output QNode Jacobian.

    Set assume_pure only for a deterministic, side-effect-free local objective.
    This permits sharing each shifted vector across output components. The
    legacy estimate remains component-wise. Read execution_counts for attempts.
    """
    with count_execution() as meter:
        values = _as_parameter_vector("params", params)
        plan = plan_gradient_transform_nesting(
            transform,
            gate=gate,
            observable=observable,
            backend=backend,
            adapter=adapter,
            n_params=values.size,
            shift_terms=shift_terms if rule is None else len(rule.terms),
            shots=shots,
            allow_hardware=allow_hardware,
        )
        label = ".".join(plan.transforms)
        if plan.fail_closed:
            result = _blocked_result(label, plan, params=values)
            return replace(result, execution_counts=meter.finish(result.supported))
        if plan.transforms not in {("jacfwd",), ("jacrev",)}:
            result = _blocked_result(
                label,
                plan,
                params=values,
                reason="vector QNode execution supports only jacfwd or jacrev",
            )
            return replace(result, execution_counts=meter.finish(result.supported))

        validate_reuse(assume_pure, backend, adapter, shots, allow_hardware)
        validate_execution_terms(shift_terms, rule)
        parameters = snapshot_parameters(parameters, width=values.size)
        vector_value, jacobian, evaluations = _evaluate_vector_jacobian(
            objective,
            values,
            parameters=parameters,
            rule=rule,
            meter=meter,
            assume_pure=assume_pure,
            shift_terms=plan.support_plan.backend_plan.shift_terms,
        )
        result = _supported_result(
            label,
            plan,
            params=values,
            values=vector_value,
            jacobian=jacobian,
            parameter_shift_evaluations=evaluations,
        )
        return replace(
            result, execution_counts=meter.finish(result.supported), shared_probes=assume_pure
        )


def execute_phase_qnode_vector_hessian(
    objective: VectorObjective,
    params: ArrayLike,
    *,
    gate: str = "ry",
    observable: str = "pauli_expectation",
    backend: str = "statevector",
    adapter: str = "native",
    shots: int | None = None,
    shift_terms: int = 1,
    allow_hardware: bool = False,
    assume_pure: bool = False,
    parameters: Sequence[Parameter] | None = None,
    rule: ParameterShiftRule | None = None,
) -> PhaseQNodeVectorTransformResult:
    """Execute deterministic local vector-output Hessians for every output.

    Set assume_pure only for a deterministic, side-effect-free local objective.
    This permits sharing each shifted vector across output components. The
    legacy estimate remains component-wise. Read execution_counts for attempts.
    """
    with count_execution() as meter:
        values = _as_parameter_vector("params", params)
        plan = plan_gradient_transform_nesting(
            "hessian",
            gate=gate,
            observable=observable,
            backend=backend,
            adapter=adapter,
            n_params=values.size,
            shift_terms=shift_terms if rule is None else len(rule.terms),
            shots=shots,
            allow_hardware=allow_hardware,
        )
        label = ".".join(plan.transforms)
        if plan.fail_closed:
            result = _blocked_result(label, plan, params=values)
            return replace(result, execution_counts=meter.finish(result.supported))
        validate_reuse(assume_pure, backend, adapter, shots, allow_hardware)
        validate_execution_terms(shift_terms, rule, hessian=True)
        parameters = snapshot_parameters(parameters, width=values.size)
        vector_value = _as_vector_output("objective(params)", meter.base(objective, values.copy()))
        if assume_pure:
            hessian_tensor = shared_derivative(
                objective, values, vector_value, meter, parameters, rule, second=True
            )
        else:
            component_hessians: list[FloatArray] = []
            objective = meter.kernel(objective)
            for output_index in range(vector_value.size):
                objective.restart()

                def scalar_component(candidate: FloatArray, *, index: int = output_index) -> float:
                    candidate_value = _as_vector_output(
                        "objective(shifted_params)",
                        objective(candidate.copy()),
                        width=vector_value.size,
                    )
                    return float(candidate_value[index])

                component_hessians.append(
                    parameter_shift_hessian(
                        scalar_component,
                        values,
                        parameters=parameters,
                        rule=rule,
                    )
                )
            hessian_tensor = np.stack(component_hessians, axis=0).astype(np.float64, copy=True)
        result = _supported_result(
            label,
            plan,
            params=values,
            values=vector_value,
            hessian_tensor=hessian_tensor,
            parameter_shift_evaluations=vector_value.size
            * _hessian_evaluations(values.size, plan.support_plan.backend_plan.shift_terms),
        )
        return replace(
            result, execution_counts=meter.finish(result.supported), shared_probes=assume_pure
        )


def execute_phase_qnode_vector_jvp(
    objective: VectorObjective,
    params: ArrayLike,
    tangent: ArrayLike,
    *,
    gate: str = "ry",
    observable: str = "pauli_expectation",
    backend: str = "statevector",
    adapter: str = "native",
    shots: int | None = None,
    shift_terms: int = 1,
    allow_hardware: bool = False,
    assume_pure: bool = False,
    parameters: Sequence[Parameter] | None = None,
    rule: ParameterShiftRule | None = None,
) -> PhaseQNodeVectorTransformResult:
    """Execute a native vector-output JVP using the parameter-shift Jacobian.

    Set assume_pure only for a deterministic, side-effect-free local objective.
    This permits sharing each shifted vector across output components. The
    legacy estimate remains component-wise. Read execution_counts for attempts.
    """
    with count_execution() as meter:
        values = _as_parameter_vector("params", params)
        tangent_vector = _as_parameter_vector("tangent", tangent, width=values.size)
        plan = plan_gradient_transform_nesting(
            "jvp",
            gate=gate,
            observable=observable,
            backend=backend,
            adapter=adapter,
            n_params=values.size,
            shift_terms=shift_terms if rule is None else len(rule.terms),
            shots=shots,
            allow_hardware=allow_hardware,
        )
        label = ".".join(plan.transforms)
        if plan.fail_closed:
            result = _blocked_result(label, plan, params=values)
            return replace(result, execution_counts=meter.finish(result.supported))
        validate_reuse(assume_pure, backend, adapter, shots, allow_hardware)
        validate_execution_terms(shift_terms, rule)
        parameters = snapshot_parameters(parameters, width=values.size)
        vector_value, jacobian, evaluations = _evaluate_vector_jacobian(
            objective,
            values,
            parameters=parameters,
            rule=rule,
            meter=meter,
            assume_pure=assume_pure,
            shift_terms=plan.support_plan.backend_plan.shift_terms,
        )
        result = _supported_result(
            label,
            plan,
            params=values,
            values=vector_value,
            jacobian=jacobian,
            tangent=tangent_vector,
            jvp=checked_product(jacobian, tangent_vector)
            if assume_pure
            else jacobian @ tangent_vector,
            parameter_shift_evaluations=evaluations,
        )
        return replace(
            result, execution_counts=meter.finish(result.supported), shared_probes=assume_pure
        )


def execute_phase_qnode_vector_vjp(
    objective: VectorObjective,
    params: ArrayLike,
    cotangent: ArrayLike,
    *,
    gate: str = "ry",
    observable: str = "pauli_expectation",
    backend: str = "statevector",
    adapter: str = "native",
    shots: int | None = None,
    shift_terms: int = 1,
    allow_hardware: bool = False,
    assume_pure: bool = False,
    parameters: Sequence[Parameter] | None = None,
    rule: ParameterShiftRule | None = None,
) -> PhaseQNodeVectorTransformResult:
    """Execute a native vector-output VJP using the parameter-shift Jacobian.

    Set assume_pure only for a deterministic, side-effect-free local objective.
    This permits sharing each shifted vector across output components. The
    legacy estimate remains component-wise. Read execution_counts for attempts.
    """
    with count_execution() as meter:
        values = _as_parameter_vector("params", params)
        plan = plan_gradient_transform_nesting(
            "vjp",
            gate=gate,
            observable=observable,
            backend=backend,
            adapter=adapter,
            n_params=values.size,
            shift_terms=shift_terms if rule is None else len(rule.terms),
            shots=shots,
            allow_hardware=allow_hardware,
        )
        label = ".".join(plan.transforms)
        if plan.fail_closed:
            result = _blocked_result(label, plan, params=values)
            return replace(result, execution_counts=meter.finish(result.supported))
        validate_reuse(assume_pure, backend, adapter, shots, allow_hardware)
        validate_execution_terms(shift_terms, rule)
        parameters = snapshot_parameters(parameters, width=values.size)
        cotangent_vector = _as_parameter_vector("cotangent", cotangent)
        if not cotangent_vector.size:
            raise ValueError("cotangent must not be empty")
        base = _as_vector_output("objective(params)", meter.base(objective, values.copy()))
        if cotangent_vector.shape != base.shape:
            raise ValueError(
                f"cotangent must have shape {base.shape}, got {cotangent_vector.shape}"
            )
        vector_value, jacobian, evaluations = _evaluate_vector_jacobian(
            objective,
            values,
            parameters=parameters,
            rule=rule,
            meter=meter,
            assume_pure=assume_pure,
            shift_terms=plan.support_plan.backend_plan.shift_terms,
            checked_base=base,
        )
        result = _supported_result(
            label,
            plan,
            params=values,
            values=vector_value,
            jacobian=jacobian,
            cotangent=cotangent_vector,
            vjp=checked_product(jacobian.T, cotangent_vector)
            if assume_pure
            else jacobian.T @ cotangent_vector,
            parameter_shift_evaluations=evaluations,
        )
        return replace(
            result, execution_counts=meter.finish(result.supported), shared_probes=assume_pure
        )


def execute_phase_qnode_vmap_grad(
    objective: ScalarObjective,
    batched_params: ArrayLike,
    *,
    gate: str = "ry",
    observable: str = "pauli_expectation",
    backend: str = "statevector",
    adapter: str = "native",
    shots: int | None = None,
    shift_terms: int = 1,
    allow_hardware: bool = False,
    parameters: Sequence[Parameter] | None = None,
    rule: ParameterShiftRule | None = None,
) -> PhaseQNodeVectorTransformResult:
    """Execute native host-side manual vmap over scalar parameter-shift gradients."""
    with count_execution() as meter:
        batch = _as_parameter_matrix("batched_params", batched_params)
        plan = plan_gradient_transform_nesting(
            ("vmap", "grad"),
            gate=gate,
            observable=observable,
            backend=backend,
            adapter=adapter,
            n_params=batch.shape[1],
            shift_terms=shift_terms if rule is None else len(rule.terms),
            shots=shots,
            allow_hardware=allow_hardware,
        )
        label = ".".join(plan.transforms)
        if plan.fail_closed:
            result = _blocked_result(label, plan, batched_params=batch)
            return replace(result, execution_counts=meter.finish(result.supported))

        validate_execution_terms(shift_terms, rule)
        parameters = snapshot_parameters(parameters, width=batch.shape[1])
        values: list[float] = []
        gradients: list[FloatArray] = []
        evaluate = checked_scalar_objective(objective)
        for row in batch:
            row_params = row.astype(np.float64, copy=True)
            values.append(meter.base(evaluate, row_params.copy()))
            gradients.append(
                parameter_shift_gradient(
                    meter.kernel(evaluate),
                    row_params,
                    parameters=parameters,
                    rule=rule,
                )
            )

        batched_values = np.asarray(values, dtype=np.float64)
        batched_gradients = np.vstack(gradients).astype(np.float64, copy=True)
        result = _supported_result(
            label,
            plan,
            batched_params=batch,
            batched_values=batched_values,
            batched_gradients=batched_gradients,
            parameter_shift_evaluations=batch.shape[0]
            * 2
            * batch.shape[1]
            * plan.support_plan.backend_plan.shift_terms,
        )
        return replace(result, execution_counts=meter.finish(result.supported))


def run_phase_qnode_vector_transform_readiness_suite() -> (
    PhaseQNodeVectorTransformReadinessSuiteResult
):
    """Run vector QNode transform readiness evidence."""

    def scalar_objective(params: FloatArray) -> float:
        return float(np.cos(params[0]) + 0.25 * np.sin(params[1]))

    def vector_objective(params: FloatArray) -> FloatArray:
        return np.array(
            [
                np.cos(params[0]) + 0.1 * np.sin(params[1]),
                np.sin(params[0]) - 0.25 * np.cos(params[1]),
            ],
            dtype=np.float64,
        )

    params = np.array([0.2, -0.4], dtype=np.float64)
    batched_params = np.array(
        [[0.2, -0.4], [0.7, 0.1], [-0.3, 0.6]],
        dtype=np.float64,
    )
    records = (
        execute_phase_qnode_vector_jacobian("jacfwd", vector_objective, params),
        execute_phase_qnode_vector_jacobian("jacrev", vector_objective, params),
        execute_phase_qnode_vector_jvp(
            vector_objective,
            params,
            np.array([0.5, -1.25], dtype=np.float64),
        ),
        execute_phase_qnode_vector_vjp(
            vector_objective,
            params,
            np.array([2.0, -0.75], dtype=np.float64),
        ),
        execute_phase_qnode_vector_hessian(vector_objective, params),
        execute_phase_qnode_vmap_grad(scalar_objective, batched_params),
        execute_phase_qnode_vector_jacobian(
            "jacfwd",
            vector_objective,
            params,
            backend="hardware",
            shots=1024,
        ),
        execute_phase_qnode_vector_jacobian(
            "jacrev",
            vector_objective,
            params,
            adapter="jax",
        ),
        execute_phase_qnode_vmap_grad(
            scalar_objective,
            batched_params,
            backend="qasm_simulator",
            shots=256,
        ),
    )
    return PhaseQNodeVectorTransformReadinessSuiteResult(records=records)


def _supported_result(
    transform: str,
    plan: GradientTransformNestingPlan,
    *,
    params: FloatArray | None = None,
    values: FloatArray | None = None,
    jacobian: FloatArray | None = None,
    hessian_tensor: FloatArray | None = None,
    tangent: FloatArray | None = None,
    cotangent: FloatArray | None = None,
    jvp: FloatArray | None = None,
    vjp: FloatArray | None = None,
    batched_params: FloatArray | None = None,
    batched_values: FloatArray | None = None,
    batched_gradients: FloatArray | None = None,
    parameter_shift_evaluations: int,
) -> PhaseQNodeVectorTransformResult:
    return PhaseQNodeVectorTransformResult(
        transform=transform,
        plan=plan,
        supported=True,
        params=None if params is None else params.astype(np.float64, copy=True),
        values=None if values is None else values.astype(np.float64, copy=True),
        jacobian=None if jacobian is None else jacobian.astype(np.float64, copy=True),
        hessian_tensor=(
            None if hessian_tensor is None else hessian_tensor.astype(np.float64, copy=True)
        ),
        tangent=None if tangent is None else tangent.astype(np.float64, copy=True),
        cotangent=None if cotangent is None else cotangent.astype(np.float64, copy=True),
        jvp=None if jvp is None else jvp.astype(np.float64, copy=True),
        vjp=None if vjp is None else vjp.astype(np.float64, copy=True),
        batched_params=(
            None if batched_params is None else batched_params.astype(np.float64, copy=True)
        ),
        batched_values=(
            None if batched_values is None else batched_values.astype(np.float64, copy=True)
        ),
        batched_gradients=(
            None if batched_gradients is None else batched_gradients.astype(np.float64, copy=True)
        ),
        parameter_shift_evaluations=parameter_shift_evaluations,
        failure_reason="",
    )


def _blocked_result(
    transform: str,
    plan: GradientTransformNestingPlan,
    *,
    params: FloatArray | None = None,
    batched_params: FloatArray | None = None,
    reason: str | None = None,
) -> PhaseQNodeVectorTransformResult:
    return PhaseQNodeVectorTransformResult(
        transform=transform,
        plan=plan,
        supported=False,
        params=None if params is None else params.copy(),
        values=None,
        jacobian=None,
        hessian_tensor=None,
        tangent=None,
        cotangent=None,
        jvp=None,
        vjp=None,
        batched_params=None if batched_params is None else batched_params.copy(),
        batched_values=None,
        batched_gradients=None,
        parameter_shift_evaluations=0,
        failure_reason=reason if reason is not None else "; ".join(plan.blocked_reasons),
    )


def _as_parameter_vector(
    name: str,
    values: ArrayLike,
    *,
    width: int | None = None,
) -> FloatArray:
    return read_real_array(name, values, width=width)


def _as_parameter_matrix(name: str, values: ArrayLike) -> FloatArray:
    return read_real_array(name, values, kind="matrix")


def _as_vector_output(name: str, values: ArrayLike, *, width: int | None = None) -> FloatArray:
    return read_real_array(name, values, kind="output", width=width)


def _parameter_shift_evaluations(n_params: int, output_dim: int, shift_terms: int) -> int:
    return 2 * n_params * output_dim * shift_terms


def _hessian_evaluations(n_params: int, shift_terms: int) -> int:
    diagonal = 2 * n_params * shift_terms
    mixed_pairs = n_params * (n_params - 1) // 2
    mixed = 4 * mixed_pairs * shift_terms * shift_terms
    return diagonal + mixed


__all__ = [
    "PhaseQNodeVectorTransformReadinessSuiteResult",
    "PhaseQNodeVectorTransformResult",
    "execute_phase_qnode_vector_hessian",
    "execute_phase_qnode_vector_jvp",
    "execute_phase_qnode_vector_jacobian",
    "execute_phase_qnode_vector_vjp",
    "execute_phase_qnode_vmap_grad",
    "run_phase_qnode_vector_transform_readiness_suite",
]

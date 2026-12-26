# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Phase QNode real input contracts
"""The parameter boundary must preserve scalar kinds before dtype promotion."""

import math
from typing import Any, cast

import numpy as np
import pytest
from numpy.typing import NDArray

from scpn_quantum_control.phase import qnode_circuit as qc
from scpn_quantum_control.phase import qnode_transforms as scalar
from scpn_quantum_control.phase import qnode_vector_transforms as vector
from scpn_quantum_control.real_inputs import read_real_array


@pytest.mark.parametrize("density", [False, True])
@pytest.mark.parametrize("execute", [False, True])
@pytest.mark.parametrize(
    "values",
    [[True, 0.25], (0.25, False), [np.bool_(True), 0.25], [1, 0.25], [True, False]],
    ids=["leading", "trailing", "numpy", "numeric", "all_bool"],
)
def test_parameter_kinds(
    density: bool, execute: bool, values: list[object] | tuple[object, ...]
) -> None:
    """Reject booleans in mixed vectors while retaining integer and float inputs."""
    cls: Any = qc.PhaseQNodeDensityCircuit if density else qc.PhaseQNodeCircuit
    model = cls(1, (("ry", (0,), 0), ("ry", (0,), 1)), "Z")
    call: Any
    if density:
        call = (
            qc.execute_phase_qnode_density_matrix
            if execute
            else qc.phase_qnode_density_support_report
        )
    else:
        call = qc.execute_phase_qnode_circuit if execute else qc.phase_qnode_support_report
    if type(values[0]) is int:
        result = call(model, values)
        if execute:
            assert result.value == pytest.approx(math.cos(1.25), abs=1e-12)
        else:
            assert result.supported
    else:
        with pytest.raises(ValueError, match="finite real numeric values"):
            call(model, values)


@pytest.mark.parametrize(
    "name",
    [
        "phase_qnode_gradient_support_report",
        "plan_phase_qnode_parameter_shift_evaluations",
        "phase_qnode_metric_support_report",
        "phase_qnode_computational_basis_fisher_support_report",
        "parameter_shift_phase_qnode_gradient",
        "phase_qnode_quantum_fisher_information",
        "phase_qnode_computational_basis_fisher_information",
    ],
)
@pytest.mark.parametrize("mixed", [False, True])
def test_downstream_binding(name: str, mixed: bool) -> None:
    """Exercise the public consumer with valid and boolean-contaminated data."""
    model = qc.PhaseQNodeCircuit(1, (("ry", (0,), 0), ("rx", (0,), 1)), "Z")
    call = getattr(qc, name)
    if mixed:
        with pytest.raises(ValueError, match="finite real numeric values"):
            call(model, [True, 0.25])
    else:
        result = call(model, [1, 0.25])
        assert result is not None
        if name.endswith("support_report"):
            assert result.supported


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32])
def test_readonly_strided_angles(dtype: type[np.generic]) -> None:
    """Check derivatives against RY(a), RX(b) and a Z measurement."""
    angles: NDArray[Any] = np.array([1, 99, 2, 98], dtype=dtype)[::2]
    angles.flags.writeable = False
    admitted = read_real_array("angles", angles, width=2)
    assert not np.shares_memory(angles, admitted)
    assert admitted.dtype == np.float64 and admitted.flags.writeable
    admitted[0] = 7
    assert angles[0] == 1
    circuit = qc.PhaseQNodeCircuit(1, (("ry", (0,), 0), ("rx", (0,), 1)), "Z")
    assert qc.execute_phase_qnode_circuit(circuit, angles).value == pytest.approx(
        math.cos(1) * math.cos(2), abs=1e-12
    )
    result = qc.parameter_shift_phase_qnode_gradient(circuit, angles)
    np.testing.assert_allclose(
        result.gradient,
        [-math.sin(1) * math.cos(2), -math.cos(1) * math.sin(2)],
        atol=1e-12,
        rtol=0,
    )


@pytest.mark.parametrize(
    "bad", [True, np.bool_(True), np.array(True), "1", 1j, np.array(1, dtype=object), np.ma.masked]
)
def test_late_batch_element_refused_before_first_call(bad: Any) -> None:
    """An invalid leaf in a later row must prevent earlier execution."""
    calls: list[NDArray[np.float64]] = []

    def objective(x: NDArray[np.float64]) -> float:
        calls.append(x.copy())
        return float(np.cos(x[0]))

    with pytest.raises(ValueError, match=r"\[1\]\[1\]"):
        vector.execute_phase_qnode_vmap_grad(objective, [[1, 0], [1, bad]])
    assert not calls


@pytest.mark.parametrize(
    "values", [[1, np.array(True), 0], np.array([1, 2], dtype=object), [0.0, np.inf], [1, np.nan]]
)
def test_invalid_scalar_kinds(values: Any) -> None:
    """Object arrays and nonfinite data cannot become real parameters."""
    with pytest.raises(ValueError):
        read_real_array("params", values)


def test_existing_sparse_and_unused_slots_remain_accepted() -> None:
    """Sparse indices reserve holes and repeated gates reuse a slot."""
    circuit = qc.PhaseQNodeCircuit(1, (("ry", (0,), 2), ("ry", (0,), 2)), "Z")
    assert qc.execute_phase_qnode_circuit(circuit, [9, 8, 0.3]).value == pytest.approx(
        math.cos(0.6)
    )
    assert not qc.phase_qnode_support_report(circuit, [1, 2]).supported
    assert qc.phase_qnode_support_report(circuit, [9, 8, 0.3, 1]).supported
    density = qc.PhaseQNodeDensityCircuit(1, (("ry", (0,), 0),), "Z")
    assert qc.phase_qnode_density_support_report(density, [0, 1]).supported
    constant = qc.PhaseQNodeCircuit(1, (("x", (0,)),), "Z")
    assert qc.execute_phase_qnode_circuit(constant, []).value == pytest.approx(-1)
    assert qc.phase_qnode_support_report(constant, [0]).supported
    assert qc.execute_phase_qnode_circuit(circuit, [9, 8, 0.3, 1]).value == pytest.approx(
        math.cos(0.6)
    )
    assert qc.execute_phase_qnode_density_matrix(density, [0, 1]).value == pytest.approx(1)
    assert qc.execute_phase_qnode_circuit(constant, [0]).value == pytest.approx(-1)
    np.testing.assert_array_equal(read_real_array("x", np.array([True, 0.25])), [1, 0.25])


@pytest.mark.parametrize("method", ["grad", "value_and_grad", "hessian", "jvp", "vjp"])
def test_reject_first_invalid_objective_value(method: str) -> None:
    """A later boolean scalar must not become a shifted expectation."""
    calls: list[NDArray[np.float64]] = []

    def objective(x: NDArray[np.float64]) -> float:
        calls.append(x.copy())
        if len(calls) == 2:
            return True
        return float(np.cos(x[0]))

    with pytest.raises(ValueError, match="real-valued"):
        scalar.execute_phase_qnode_transform(
            cast(Any, method), objective, [0.2], tangent=[1], cotangent=1
        )
    assert len(calls) == 2


def test_exact_scalar_and_matrix_contracts() -> None:
    """Rank, representability and nonempty axes are independent requirements."""
    assert read_real_array("scalar", np.array(1), kind="scalar").item() == 1
    with pytest.raises(ValueError, match="scalar"):
        read_real_array("scalar", [1], kind="scalar")
    with pytest.raises(ValueError, match="two dimensions"):
        read_real_array("matrix", [[[1]]], kind="matrix")
    with pytest.raises(ValueError, match="nonnegative"):
        read_real_array("direction", [1], width=True)
    with pytest.raises(ValueError, match="unsupported"):
        read_real_array("invalid", [1], kind=cast(Any, "tensor"))
    with pytest.raises(ValueError, match="real-valued"):
        read_real_array("integer", [10**400])
    with pytest.raises(ValueError, match="real-valued"):
        read_real_array("time", np.array([1], dtype="timedelta64[D]"))
    with pytest.raises(ValueError, match="real-valued"):
        read_real_array("opaque", b"ab")


def test_ragged_batch_has_stable_diagnostic_before_execution() -> None:
    """Retain NumPy's diagnosis only as the chained cause."""

    def objective(x: NDArray[np.float64]) -> float:
        pytest.fail("a ragged batch must never reach the objective")

    with pytest.raises(ValueError) as caught:
        vector.execute_phase_qnode_vmap_grad(objective, [[1, 2], [3]])
    assert str(caught.value) == "batched_params must form a rectangular array of real numbers"
    assert isinstance(caught.value.__cause__, ValueError)


@pytest.mark.parametrize("bad", [True, "0.25", np.array([0.25])], ids=["bool", "text", "array"])
@pytest.mark.parametrize("at", [1, 2], ids=["initial", "shifted"])
def test_scalar_transform_rejects_coercible_results(bad: Any, at: int) -> None:
    """A scalar return contract cannot be satisfied by float conversion alone."""
    calls: list[NDArray[np.float64]] = []

    def objective(x: NDArray[np.float64]) -> Any:
        calls.append(x.copy())
        if len(calls) == at:
            return bad
        return float(np.cos(x[0]))

    with pytest.raises(ValueError, match="objective must (be real-valued|be a scalar)"):
        scalar.execute_phase_qnode_transform("value_and_grad", objective, [0.2])
    assert len(calls) == at

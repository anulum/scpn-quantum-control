# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — prevent new private copies of real array conversion
"""Keep the existing parameter-reader migration list shrinking."""

import ast
from pathlib import Path

import numpy as np
import pytest

from scpn_quantum_control.program_ad_rust_bridge import (
    value_and_grad_program_ad_effect_ir_with_rust,
)

_READER_NAMES = {
    "_as_real_numeric_array",
    "_as_real_vector",
    "_as_parameter_vector",
    "_as_parameter_matrix",
    "_as_finite_vector",
    "_as_vector_output",
    "_as_cotangent",
    "_as_scalar_output",
}

# Existing conversion sites awaiting owner-specific contract review.
_LEGACY = {
    "compiler/mlir_native_primitives.py:_as_finite_vector",
    "differentiable_parameter_contracts.py:_as_real_numeric_array",
    "hardware/pennylane_adapter.py:_as_finite_vector",
    "kuramoto_core.py:_as_real_numeric_array",
    "phase/adiabatic_preparation.py:_as_real_numeric_array",
    "phase/coupling_learning.py:_as_finite_vector",
    "phase/coupling_time_series_recovery.py:_as_finite_vector",
    "phase/differentiable_audit_contracts.py:_as_finite_vector",
    "phase/gradient_descent.py:_as_parameter_vector",
    "phase/gradient_tape.py:_as_parameter_vector",
    "phase/jax_gradients.py:_as_parameter_vector",
    "phase/lindblad.py:_as_real_numeric_array",
    "phase/natural_gradient.py:_as_parameter_vector",
    "phase/param_shift.py:_as_finite_vector",
    "phase/pennylane_bridge.py:_as_parameter_vector",
    "phase/provider_gradient.py:_as_finite_vector",
    "phase/qiskit_bridge_contracts.py:_as_finite_vector",
    "phase/qnn_finite_shot.py:_as_parameter_vector",
    "phase/qnn_training.py:_as_parameter_vector",
    "phase/qnode_provider_transforms.py:_as_cotangent",
    "phase/qnode_provider_transforms.py:_as_parameter_matrix",
    "phase/qnode_provider_transforms.py:_as_parameter_vector",
    "phase/qnode_tape.py:_as_finite_vector",
    "phase/qsvt_evolution.py:_as_real_numeric_array",
    "phase/tensorflow_gradients.py:_as_parameter_vector",
    "phase/torch_autograd_function.py:_as_parameter_vector",
    "phase/torch_gradients.py:_as_parameter_vector",
    "phase/xy_kuramoto.py:_as_real_numeric_array",
    "program_ad_adjoint.py:_as_real_numeric_array",
    "program_ad_elementwise_primitives.py:_as_real_numeric_array",
    "program_ad_reduction_primitives.py:_as_real_numeric_array",
    "program_ad_rust_bridge.py:_as_real_numeric_array",
    "qsnn/quantum_neuromorphic_bridge.py:_as_finite_vector",
    "whole_program_ad_result.py:_as_real_numeric_array",
}


def test_private_array_conversions_do_not_spread() -> None:
    """New adapters must delegate admission before dtype promotion."""
    package = Path(__file__).resolve().parents[1] / "src/scpn_quantum_control"
    found = set()
    for source in package.rglob("*.py"):
        text = source.read_text(encoding="utf-8")
        if "def _as_" not in text:
            continue
        for node in ast.walk(ast.parse(text)):
            if not isinstance(node, ast.FunctionDef) or node.name not in _READER_NAMES:
                continue
            for call in ast.walk(node):
                if (
                    isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Attribute)
                    and call.func.attr in {"array", "asarray", "astype"}
                ):
                    found.add(f"{source.relative_to(package).as_posix()}:{node.name}")
                    break
    assert found == _LEGACY


def test_the_rust_bridge_refuses_an_array_of_records() -> None:
    """A structured array has no real value, although its type is none of the refused kinds."""
    records = np.zeros(2, dtype=[("theta", np.float64), ("phi", np.float64)])
    with pytest.raises(ValueError, match="must contain real numeric scalars"):
        value_and_grad_program_ad_effect_ir_with_rust("{}", records)

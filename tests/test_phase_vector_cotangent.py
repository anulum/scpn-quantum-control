# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — vector cotangent admission before parameter shifts
"""Count actual objective calls through the public vector pullback."""

from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from scpn_quantum_control.phase.qnode_vector_transforms import (
    execute_phase_qnode_vector_jacobian,
    execute_phase_qnode_vector_vjp,
)


@pytest.mark.parametrize(
    ("direction", "budget"),
    [
        ([True, 2], 0),
        (np.array([False]), 0),
        ([], 0),
        ([[1, 2]], 0),
        ([1, np.inf], 0),
        (["1", 2], 0),
        ([1], 1),
    ],
)
def test_invalid_cotangent_call_budget(direction: Any, budget: int) -> None:
    """Only width validation may require one unshifted observation."""
    seen: list[NDArray[np.float64]] = []

    def objective(x: NDArray[np.float64]) -> NDArray[np.float64]:
        seen.append(x.copy())
        return np.cos(x)

    with pytest.raises(ValueError, match="cotangent"):
        execute_phase_qnode_vector_vjp(objective, [0.125, 0.5], direction)
    assert len(seen) == budget
    if seen:
        np.testing.assert_array_equal(seen[0], [0.125, 0.5])


def test_valid_vector_pullback_keeps_call_count_and_width_checks() -> None:
    """Preserve the original public evaluation schedule and analytic VJP."""
    seen: list[NDArray[np.float64]] = []

    def objective(x: NDArray[np.float64]) -> NDArray[np.float64]:
        seen.append(x.copy())
        return np.cos(x)

    point = [0.125, 0.5]
    result = execute_phase_qnode_vector_vjp(objective, point, [1, 2])
    assert result.vjp is not None
    np.testing.assert_allclose(result.vjp, -np.sin(point) * [1, 2], atol=1e-12, rtol=0)
    pullback_calls = len(seen)
    seen.clear()
    execute_phase_qnode_vector_jacobian("jacfwd", objective, point)
    assert len(seen) == pullback_calls

    def changing(x: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.cos(x) if np.array_equal(x, point) else np.cos(x[:1])

    with pytest.raises(ValueError, match="output shape"):
        execute_phase_qnode_vector_vjp(changing, point, [1, 2])

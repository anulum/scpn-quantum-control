# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — dense JAX scans against the reference and without JAX
"""Compare the dense JAX scans with the reference Hamiltonian and check them without JAX.

The numerical cases need an installed JAX; the hosted job of the JAX variational baselines runs
them. JAX computes in 32-bit precision unless its user asks for more, which sets their tolerance.
The cases without JAX run in a Python environment that does not have the package.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from _reduced_environment import python_without, repository_environment
from _script_process import run_script
from numpy.typing import NDArray

from scpn_quantum_control.analysis.entanglement_entropy import entanglement_at_coupling
from scpn_quantum_control.bridge.knm_hamiltonian import (
    OMEGA_N_16,
    build_knm_paper27,
    knm_to_dense_matrix,
)
from scpn_quantum_control.dense_budget import DenseAllocationError
from scpn_quantum_control.hardware.jax_accel import (
    eigensolve_batch_jax,
    entanglement_scan_jax,
    is_jax_available,
    is_jax_gpu_available,
    jax_device_name,
)

SINGLE_PRECISION = 1e-5
"""Admitted difference for energies of order ten in 32-bit arithmetic."""

COUPLINGS = np.array([0.1, 0.5, 1.0, 2.0])

WITHOUT_JAX = """
import json, sys
import numpy as np
from scpn_quantum_control.analysis.entanglement_entropy import entanglement_vs_coupling
from scpn_quantum_control.bridge.knm_hamiltonian import OMEGA_N_16, build_knm_paper27
from scpn_quantum_control.hardware import jax_accel

topology = build_knm_paper27(L=3)
topology /= topology.max()
couplings = np.array([0.1, 0.5, 1.0, 2.0])
refusals = []
for scan in (jax_accel.eigensolve_batch_jax, jax_accel.entanglement_scan_jax):
    try:
        scan(topology, OMEGA_N_16[:3], couplings)
    except RuntimeError as error:
        refusals.append(str(error))
print(json.dumps({
    "available": jax_accel.is_jax_available(),
    "gpu": jax_accel.is_jax_gpu_available(),
    "device": jax_accel.jax_device_name(),
    "refusals": refusals,
    "entropy": entanglement_vs_coupling(OMEGA_N_16[:3], topology, couplings).entropy.tolist(),
}))
"""


def _network(oscillators: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the scaled reference couplings and the frequencies of the first oscillators.

    Parameters
    ----------
    oscillators
        Number of oscillators.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64]]
        Coupling matrix with the largest entry one, and natural frequencies.

    """
    topology = build_knm_paper27(L=oscillators)
    return topology / topology.max(), np.asarray(OMEGA_N_16[:oscillators], np.float64)


def test_detection_reports_the_installed_runtime() -> None:
    """Availability, accelerator and device name are those that JAX itself reports."""
    jax = pytest.importorskip("jax")
    devices = jax.devices()
    assert is_jax_available() is True
    assert is_jax_gpu_available() is any(device.platform == "gpu" for device in devices)
    assert jax_device_name() == str(devices[0])


@pytest.mark.parametrize("oscillators", [2, 3, 4])
def test_batched_eigenvalues_are_those_of_the_reference_hamiltonian(oscillators: int) -> None:
    """Every coupling gives the spectrum of the reference matrix, its gap and its lowest energy.

    Parameters
    ----------
    oscillators
        Number of oscillators.

    """
    pytest.importorskip("jax")
    topology, omega = _network(oscillators)
    result = eigensolve_batch_jax(topology, omega, COUPLINGS)
    expected = np.array(
        [np.linalg.eigvalsh(knm_to_dense_matrix(k * topology, omega)) for k in COUPLINGS]
    )
    assert set(result) == {"k_values", "eigenvalues", "spectral_gaps", "ground_energies"}
    np.testing.assert_array_equal(result["k_values"], COUPLINGS)
    np.testing.assert_allclose(result["eigenvalues"], expected, rtol=0, atol=SINGLE_PRECISION)
    np.testing.assert_allclose(
        result["spectral_gaps"], expected[:, 1] - expected[:, 0], rtol=0, atol=SINGLE_PRECISION
    )
    np.testing.assert_allclose(
        result["ground_energies"], expected[:, 0], rtol=0, atol=SINGLE_PRECISION
    )
    np.testing.assert_allclose(result["eigenvalues"].sum(axis=1), 0.0, atol=SINGLE_PRECISION)


@pytest.mark.parametrize("oscillators", [2, 3, 4])
def test_entanglement_scan_agrees_with_the_direct_calculation(oscillators: int) -> None:
    """Entropy, Schmidt gap and spectral gap equal those of the calculation without JAX.

    Parameters
    ----------
    oscillators
        Number of oscillators.

    """
    pytest.importorskip("jax")
    topology, omega = _network(oscillators)
    result = entanglement_scan_jax(topology, omega, COUPLINGS)
    direct = [entanglement_at_coupling(omega, topology, float(k)) for k in COUPLINGS]
    assert set(result) == {"k_values", "entropy", "schmidt_gap", "spectral_gap"}
    np.testing.assert_array_equal(result["k_values"], COUPLINGS)
    for name in ("entropy", "schmidt_gap", "spectral_gap"):
        expected = [getattr(point, name) for point in direct]
        np.testing.assert_allclose(
            result[name], expected, rtol=0, atol=SINGLE_PRECISION, err_msg=name
        )


@pytest.mark.parametrize(
    ("scan", "label"),
    [
        (eigensolve_batch_jax, "JAX eigensolve dense batch"),
        (entanglement_scan_jax, "JAX entanglement dense batch"),
    ],
)
@pytest.mark.parametrize(("oscillators", "budget"), [(4, 1e-12), (40, None)])
def test_a_batch_above_the_budget_is_refused(
    scan: Callable[..., dict[str, Any]], label: str, oscillators: int, budget: float | None
) -> None:
    """The refusal comes before any matrix; one of forty oscillators would fit in no memory.

    Parameters
    ----------
    scan
        Public batched calculation.
    label
        Name of the batch in the refusal.
    oscillators
        Number of oscillators.
    budget
        Budget of the caller in GiB, or the default one.

    """
    pytest.importorskip("jax")
    with pytest.raises(DenseAllocationError, match=label):
        scan(np.eye(oscillators), np.ones(oscillators), COUPLINGS, max_dense_gib=budget)


@pytest.mark.parametrize("installed", [False, True], ids=["not installed", "switched off"])
def test_without_jax_the_scans_refuse_and_the_analysis_goes_on(
    installed: bool, tmp_path: Path
) -> None:
    """Without the package or with ``SCPN_JAX_DISABLE=1`` nothing pretends to be JAX.

    Parameters
    ----------
    installed
        Whether the process uses the environment of the tests or one without JAX.
    tmp_path
        Folder of the program and its environment.

    """
    program = tmp_path / "without_jax.py"
    program.write_text(WITHOUT_JAX, encoding="utf-8")
    environment = repository_environment()
    environment.pop("SCPN_JAX_DISABLE", None)
    if installed:
        environment["SCPN_JAX_DISABLE"] = "1"
        python = Path(sys.executable)
    else:
        python = python_without(tmp_path / "environment", "jax", "jaxlib")
    done = run_script(program, env=environment, python=python)
    assert done.returncode == 0, done.stderr
    seen = json.loads(done.stdout)
    topology, omega = _network(3)
    expected = [entanglement_at_coupling(omega, topology, float(k)).entropy for k in COUPLINGS]
    assert max(expected) > 0.9
    np.testing.assert_allclose(seen.pop("entropy"), expected, rtol=0, atol=1e-12)
    assert seen == {
        "available": False,
        "gpu": False,
        "device": "unavailable",
        "refusals": ["JAX not available"] * 2,
    }

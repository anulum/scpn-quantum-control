# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Tests of the FRC calibration with the SCPN-FUSION-CORE solver
"""Solve real FRC equilibria with ``scpn-fusion`` and calibrate the scheduler surrogate.

``SCPN_FUSION_SOURCE`` names the folder that holds the ``scpn_fusion`` package. The tests
hand it to the public functions as ``repo_src``, so the package need not be installed in the
environment of the tests, and one of them shows the refusal without it.
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Iterator
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from scpn_quantum_control.bridge.fusion_core_frc import (
    FusionCoreFRCCalibration,
    calibrate_frc_surrogate_from_equilibrium,
    calibrate_frc_surrogate_from_inputs,
)

_INPUTS: dict[str, Any] = {
    "n0": 4.1390292564722964e21,
    "T_i_eV": 10000.0,
    "T_e_eV": 5000.0,
    "R_s": 0.2,
    "B_ext": 5.0,
    "delta": 0.02,
}
#: Record that releases 1.3.0, 1.4.0 and 1.4.1 issued for these inputs on 257 grid points.
_ISSUED: dict[str, Any] = {
    "reference_field_T": 5.0,
    "reference_s_parameter": 21.077499295267437,
    "plasma_mass_density_kg_per_m3": 1.3836972458916057e-05,
    "mass_amu": 2.014,
    "elongation": 5.0,
    "ion_density_peak_m3": 4.137447659812923e21,
    "null_radius_m": 0.19999913749657666,
    "separatrix_radius_m": 0.2,
}


def _forget_solver() -> dict[str, ModuleType]:
    """Remove the loaded modules of the solver from the interpreter and return them."""
    names = [name for name in sys.modules if name.partition(".")[0] == "scpn_fusion"]
    return {name: sys.modules.pop(name) for name in names}


@pytest.fixture
def without_loaded_solver() -> Iterator[None]:
    """Let the test import the solver anew, and restore the modules loaded before it."""
    loaded = _forget_solver()
    yield
    _forget_solver()
    sys.modules.update(loaded)


@pytest.fixture
def source() -> str:
    """Return the folder of the real solver package."""
    folder = os.environ.get("SCPN_FUSION_SOURCE")
    if folder is None:
        pytest.skip("SCPN_FUSION_SOURCE names no folder with the scpn-fusion package")
    return folder


def _calibration(source: str, **changes: Any) -> FusionCoreFRCCalibration:
    """Solve the reference inputs with the given changes and return the record."""
    return calibrate_frc_surrogate_from_inputs(**{**_INPUTS, **changes}, repo_src=source)[1]


def test_solver_gives_the_record_of_the_earlier_releases(source: str) -> None:
    """The surrogate carries the solved values, and the record names grid and radius."""
    surrogate, calibration = calibrate_frc_surrogate_from_inputs(
        **_INPUTS, n_grid_points=257, repo_src=source
    )
    record = json.loads(calibration.to_json())
    assert {name: record[name] for name in _ISSUED} == pytest.approx(_ISSUED, rel=1e-9)
    assert record["source"] == "scpn-fusion-core"
    assert record["metadata"] == {"n_grid_points": 257, "solver_separatrix_radius_m": 0.2}
    assert surrogate.reference_s_parameter == calibration.reference_s_parameter
    assert surrogate.s_parameter(5.0) == pytest.approx(_ISSUED["reference_s_parameter"])


@pytest.mark.parametrize("points", [80, None])
def test_grid_and_inputs_reach_the_solver(source: str, points: int | None) -> None:
    """A default grid spans 1.5 radii; a supplied one is used as it is."""
    end = (1.5 if points else 2.0) * _INPUTS["R_s"]
    grid = np.linspace(0.0, end, points or 65, dtype=np.float64)
    choice: dict[str, Any] = {"n_grid_points": points} if points else {"rho_grid": grid}
    calibration = _calibration(source, **choice)
    solver = import_module("scpn_fusion.core.frc_rigid_rotor")
    equilibrium = solver.solve_frc_equilibrium(
        solver.RigidRotorFRCInputs(theta_dot=0.0, **_INPUTS), grid
    )
    direct = calibrate_frc_surrogate_from_equilibrium(equilibrium, reference_field_T=5.0)[1]
    assert calibration.metadata["n_grid_points"] == grid.size
    assert {**calibration.to_dict(), "metadata": {}} == direct.to_dict()


def test_rotation_reaches_the_solver(source: str) -> None:
    """The centrifugal term raises the density peak, equally in both directions."""
    resting, rotating, reversed_ = (
        _calibration(source, theta_dot=rate) for rate in (0.0, 1.0e6, -1.0e6)
    )
    assert rotating.ion_density_peak_m3 > 1.02 * resting.ion_density_peak_m3
    assert rotating.reference_s_parameter == resting.reference_s_parameter
    assert reversed_ == rotating


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"n_grid_points": 3}, "n_grid_points"),
        ({"n_grid_points": 64.0}, "n_grid_points"),
        ({"R_s": 0.0}, "separatrix_radius_m"),
    ],
)
def test_unusable_grid_is_refused(source: str, changes: dict[str, Any], message: str) -> None:
    """A default grid needs four points and a positive radius."""
    with pytest.raises(ValueError, match=message):
        _calibration(source, **changes)


@pytest.mark.usefixtures("without_loaded_solver")
def test_source_folder_is_on_the_path_only_during_the_import(source: str) -> None:
    """The solver is imported from the named folder, and the path stays as it was."""
    before = list(sys.path)
    _calibration(source)
    loaded = sys.modules["scpn_fusion"].__file__
    assert loaded is not None and os.path.realpath(loaded).startswith(os.path.realpath(source))
    assert sys.path == before


@pytest.mark.usefixtures("without_loaded_solver")
@pytest.mark.parametrize("named", [True, False])
def test_solver_on_the_path_is_imported_and_the_path_stays(source: str, named: bool) -> None:
    """A folder that the caller has on the path already is used from there and left there."""
    folder = os.path.realpath(source)
    sys.path.insert(0, folder)
    try:
        before = list(sys.path)
        calibration = calibrate_frc_surrogate_from_inputs(
            **_INPUTS, repo_src=source if named else None
        )[1]
        assert sys.path == before
    finally:
        sys.path.remove(folder)
    loaded = sys.modules["scpn_fusion"].__file__
    assert loaded is not None and os.path.realpath(loaded).startswith(folder)
    assert calibration == _calibration(source)


@pytest.mark.usefixtures("without_loaded_solver")
def test_missing_solver_is_reported_with_its_package(tmp_path: Path) -> None:
    """A folder whose package lacks the solver names what to install."""
    package = tmp_path / "scpn_fusion"
    package.mkdir()
    (package / "__init__.py").touch()
    before = list(sys.path)
    with pytest.raises(ImportError, match="Install the scpn-fusion package"):
        calibrate_frc_surrogate_from_inputs(**_INPUTS, repo_src=str(tmp_path))
    assert sys.path == before

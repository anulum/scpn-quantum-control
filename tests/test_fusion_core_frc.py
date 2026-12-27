# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Tests for the fusion-core FRC calibration bridge
"""Tests for bridge/fusion_core_frc.py.

The calibration reads any object that satisfies :class:`FRCEquilibriumLike`, so these
tests supply the values of an equilibrium themselves. ``test_fusion_core_frc_solver.py``
runs the SCPN-FUSION-CORE solver.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields, replace
from typing import Any

import numpy as np
import pytest

from scpn_quantum_control.bridge.fusion_core_frc import (
    FusionCoreFRCCalibration,
    calibrate_frc_surrogate_from_equilibrium,
    calibrate_frc_surrogate_from_inputs,
)
from scpn_quantum_control.control.qaoa_pulsed_cost import FRCPlasmaSurrogate

_B_EXT = 4.0
_S_PARAM = 2.6
_DENSITY_PEAK = 3.0e21
_R_NULL = 0.18
_R_S = 0.25
_DEUTERIUM_MASS_AMU = 2.014
_ATOMIC_MASS_KG = 1.66053906660e-27  # CODATA 2018


@dataclass(frozen=True)
class _SuppliedEquilibrium:
    """Equilibrium values that a caller supplies through :class:`FRCEquilibriumLike`."""

    s_parameter: float = _S_PARAM
    density_peak_m3: float = _DENSITY_PEAK
    converged: bool = True
    R_null: float = _R_NULL
    target_separatrix_radius_m: float = _R_S


def _expected_mass_density(density_peak: float, mass_amu: float) -> float:
    return density_peak * mass_amu * _ATOMIC_MASS_KG


# ---------------------------------------------------------------------------
# calibrate_frc_surrogate_from_equilibrium — derived quantities
# ---------------------------------------------------------------------------


class TestCalibrateFromEquilibrium:
    """Verify calibration from a supplied equilibrium contract."""

    def test_returns_surrogate_and_calibration(self) -> None:
        """Return both the scheduler surrogate and provenance record."""
        surrogate, calibration = calibrate_frc_surrogate_from_equilibrium(
            _SuppliedEquilibrium(), reference_field_T=_B_EXT
        )
        assert isinstance(surrogate, FRCPlasmaSurrogate)
        assert isinstance(calibration, FusionCoreFRCCalibration)

    def test_field_and_s_parameter_are_taken_from_equilibrium(self) -> None:
        """Derive the reference field and separation parameter exactly."""
        surrogate, _ = calibrate_frc_surrogate_from_equilibrium(
            _SuppliedEquilibrium(), reference_field_T=_B_EXT
        )
        assert surrogate.reference_field_T == pytest.approx(_B_EXT)
        assert surrogate.reference_s_parameter == pytest.approx(_S_PARAM)

    def test_mass_density_is_number_density_times_ion_mass(self) -> None:
        """Convert peak number density with the configured ion mass."""
        surrogate, _ = calibrate_frc_surrogate_from_equilibrium(
            _SuppliedEquilibrium(), reference_field_T=_B_EXT, mass_amu=_DEUTERIUM_MASS_AMU
        )
        assert surrogate.plasma_mass_density_kg_per_m3 == pytest.approx(
            _expected_mass_density(_DENSITY_PEAK, _DEUTERIUM_MASS_AMU)
        )

    def test_surrogate_is_self_consistent_at_reference_field(self) -> None:
        """Reproduce the equilibrium separation at the reference field."""
        # By construction s(reference_field_T) must reproduce the fusion-core s parameter.
        surrogate, _ = calibrate_frc_surrogate_from_equilibrium(
            _SuppliedEquilibrium(), reference_field_T=_B_EXT
        )
        assert surrogate.s_parameter(_B_EXT) == pytest.approx(_S_PARAM)

    def test_non_derived_fields_come_from_base_surrogate(self) -> None:
        """Retain every surrogate field not determined by equilibrium."""
        base = FRCPlasmaSurrogate(
            atwood_number=0.5, perturbation_wavelength_m=0.02, elongation=7.0
        )
        surrogate, _ = calibrate_frc_surrogate_from_equilibrium(
            _SuppliedEquilibrium(), reference_field_T=_B_EXT, base_surrogate=base
        )
        assert surrogate.atwood_number == pytest.approx(0.5)
        assert surrogate.perturbation_wavelength_m == pytest.approx(0.02)
        assert surrogate.s_compression_exponent == pytest.approx(base.s_compression_exponent)

    def test_elongation_defaults_to_base_when_not_supplied(self) -> None:
        """Retain base elongation when no override is supplied."""
        base = FRCPlasmaSurrogate(elongation=6.5)
        surrogate, calibration = calibrate_frc_surrogate_from_equilibrium(
            _SuppliedEquilibrium(), reference_field_T=_B_EXT, base_surrogate=base
        )
        assert surrogate.elongation == pytest.approx(6.5)
        assert "elongation" not in calibration.fusion_core_derived_fields

    def test_supplied_elongation_overrides_and_is_recorded(self) -> None:
        """Apply and record an explicit elongation override."""
        surrogate, calibration = calibrate_frc_surrogate_from_equilibrium(
            _SuppliedEquilibrium(), reference_field_T=_B_EXT, elongation=9.0
        )
        assert surrogate.elongation == pytest.approx(9.0)
        assert "elongation" in calibration.fusion_core_derived_fields


# ---------------------------------------------------------------------------
# calibrate_frc_surrogate_from_equilibrium — fail-closed and validation
# ---------------------------------------------------------------------------


class TestCalibrateFromEquilibriumGuards:
    """Verify fail-closed equilibrium and scalar validation."""

    def test_unconverged_equilibrium_is_rejected(self) -> None:
        """Reject unconverged equilibrium evidence by default."""
        with pytest.raises(ValueError, match="did not converge"):
            calibrate_frc_surrogate_from_equilibrium(
                _SuppliedEquilibrium(converged=False), reference_field_T=_B_EXT
            )

    def test_unconverged_allowed_when_not_required(self) -> None:
        """Permit explicitly diagnostic use of unconverged evidence."""
        surrogate, _ = calibrate_frc_surrogate_from_equilibrium(
            _SuppliedEquilibrium(converged=False),
            reference_field_T=_B_EXT,
            require_converged=False,
        )
        assert surrogate.reference_field_T == pytest.approx(_B_EXT)

    @pytest.mark.parametrize("bad_field", [0.0, -1.0, float("nan"), float("inf")])
    def test_non_positive_reference_field_rejected(self, bad_field: float) -> None:
        """Reject non-positive and non-finite reference fields."""
        with pytest.raises(ValueError, match="reference_field_T"):
            calibrate_frc_surrogate_from_equilibrium(
                _SuppliedEquilibrium(), reference_field_T=bad_field
            )

    def test_non_positive_s_parameter_rejected(self) -> None:
        """Reject a non-positive equilibrium separation parameter."""
        with pytest.raises(ValueError, match="s_parameter"):
            calibrate_frc_surrogate_from_equilibrium(
                _SuppliedEquilibrium(s_parameter=0.0), reference_field_T=_B_EXT
            )

    def test_non_positive_density_rejected(self) -> None:
        """Reject a non-positive equilibrium peak density."""
        with pytest.raises(ValueError, match="density_peak_m3"):
            calibrate_frc_surrogate_from_equilibrium(
                _SuppliedEquilibrium(density_peak_m3=-1.0), reference_field_T=_B_EXT
            )

    def test_non_positive_mass_rejected(self) -> None:
        """Reject a non-positive configured ion mass."""
        with pytest.raises(ValueError, match="mass_amu"):
            calibrate_frc_surrogate_from_equilibrium(
                _SuppliedEquilibrium(), reference_field_T=_B_EXT, mass_amu=0.0
            )


# ---------------------------------------------------------------------------
# FusionCoreFRCCalibration — provenance artifact
# ---------------------------------------------------------------------------


class TestCalibrationArtifact:
    """Verify immutable calibration provenance and serialization."""

    def _make(self) -> FusionCoreFRCCalibration:
        _, calibration = calibrate_frc_surrogate_from_equilibrium(
            _SuppliedEquilibrium(), reference_field_T=_B_EXT, elongation=5.0
        )
        return calibration

    def test_records_source_and_derived_fields(self) -> None:
        """Record the source and every fusion-derived surrogate field."""
        calibration = self._make()
        assert calibration.source == "scpn-fusion-core"
        assert "reference_field_T" in calibration.fusion_core_derived_fields
        assert "plasma_mass_density_kg_per_m3" in calibration.fusion_core_derived_fields

    def test_dict_round_trip(self) -> None:
        """Round-trip calibration provenance through primitive fields."""
        calibration = self._make()
        restored = FusionCoreFRCCalibration.from_dict(calibration.to_dict())
        assert restored == calibration

    def test_json_round_trip(self) -> None:
        """Round-trip calibration provenance through canonical JSON."""
        calibration = self._make()
        restored = FusionCoreFRCCalibration.from_json(calibration.to_json())
        assert restored == calibration

    def test_metadata_is_copied_not_aliased(self) -> None:
        """Copy caller-owned metadata before retaining provenance."""
        meta: dict[str, Any] = {"run": "abc"}
        calibration = FusionCoreFRCCalibration(
            reference_field_T=_B_EXT,
            reference_s_parameter=_S_PARAM,
            plasma_mass_density_kg_per_m3=1.0,
            mass_amu=2.014,
            elongation=5.0,
            ion_density_peak_m3=_DENSITY_PEAK,
            null_radius_m=_R_NULL,
            separatrix_radius_m=_R_S,
            fusion_core_derived_fields=("reference_field_T",),
            metadata=meta,
        )
        meta["run"] = "mutated"
        assert calibration.metadata["run"] == "abc"

    def test_invalid_calibration_field_rejected(self) -> None:
        """Reject invalid derived scalar evidence in the record."""
        with pytest.raises(ValueError, match="reference_s_parameter"):
            FusionCoreFRCCalibration(
                reference_field_T=_B_EXT,
                reference_s_parameter=-1.0,
                plasma_mass_density_kg_per_m3=1.0,
                mass_amu=2.014,
                elongation=5.0,
                ion_density_peak_m3=_DENSITY_PEAK,
                null_radius_m=_R_NULL,
                separatrix_radius_m=_R_S,
                fusion_core_derived_fields=(),
            )

    def test_empty_source_rejected(self) -> None:
        """Reject an empty calibration provenance source."""
        with pytest.raises(ValueError, match="source"):
            FusionCoreFRCCalibration(
                reference_field_T=_B_EXT,
                reference_s_parameter=_S_PARAM,
                plasma_mass_density_kg_per_m3=1.0,
                mass_amu=2.014,
                elongation=5.0,
                ion_density_peak_m3=_DENSITY_PEAK,
                null_radius_m=_R_NULL,
                separatrix_radius_m=_R_S,
                fusion_core_derived_fields=(),
                source="   ",
            )


# ---------------------------------------------------------------------------
# Input domain and issued records, with values of a real SCPN-FUSION-CORE solve
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _RecordedEquilibrium:
    """Equilibrium values that the SCPN-FUSION-CORE 4.1.0 rigid-rotor solver returned.

    The inputs were ``n0=4.1390292564722964e21``, ``T_i_eV=10000``, ``T_e_eV=5000``,
    ``R_s=0.2``, ``B_ext=5``, ``delta=0.02`` and no rotation on 257 grid points.
    """

    s_parameter: float = 21.077499295267437
    density_peak_m3: float = 4.137447659812923e21
    converged: bool = True
    R_null: float = 0.19999913749657666
    target_separatrix_radius_m: float = 0.2


_SOLVER_INPUTS = {
    "n0": 4.1390292564722964e21,
    "T_i_eV": 10000.0,
    "T_e_eV": 5000.0,
    "R_s": 0.2,
    "delta": 0.02,
}

# The two records that both public calibration functions issued for that equilibrium
# in releases 1.3.0, 1.4.0 and 1.4.1.
_ISSUED_RECORD = """{
  "elongation": 5.0,
  "fusion_core_derived_fields": [
    "reference_field_T",
    "reference_s_parameter",
    "plasma_mass_density_kg_per_m3"
  ],
  "ion_density_peak_m3": 4.137447659812923e+21,
  "mass_amu": 2.014,
  "metadata": {},
  "null_radius_m": 0.19999913749657666,
  "plasma_mass_density_kg_per_m3": 1.3836972458916057e-05,
  "reference_field_T": 5.0,
  "reference_s_parameter": 21.077499295267437,
  "separatrix_radius_m": 0.2,
  "source": "scpn-fusion-core"
}"""
_ISSUED_RECORD_WITH_GRID = _ISSUED_RECORD.replace(
    '"metadata": {}',
    '"metadata": {\n    "n_grid_points": 257,\n    "solver_separatrix_radius_m": 0.2\n  }',
)
_POSITIVE_RECORD_FIELDS = (
    "reference_field_T",
    "reference_s_parameter",
    "plasma_mass_density_kg_per_m3",
    "mass_amu",
    "elongation",
    "ion_density_peak_m3",
    "separatrix_radius_m",
)
_NO_FINITE_REAL_NUMBER = [
    pytest.param(True, id="true"),
    pytest.param(np.True_, id="numpy-true"),
    pytest.param("5.0", id="text"),
    pytest.param(np.array([5.0]), id="array-of-one"),
    pytest.param(5.0 + 0.0j, id="complex"),
    pytest.param(float("nan"), id="nan"),
    pytest.param(float("inf"), id="infinity"),
    pytest.param(10**400, id="integer-beyond-double"),
]


def _restored_surrogate(name: str, value: object) -> FRCPlasmaSurrogate:
    """Restore a surrogate from stored state, which bypasses its constructor.

    Unpickling and copying a frozen dataclass work in the same way, so an instance
    that an earlier release accepted can still reach the calibration.
    """
    restored = object.__new__(FRCPlasmaSurrogate)
    vars(restored).update({**asdict(FRCPlasmaSurrogate()), name: value})
    return restored


class TestCalibrationInputDomain:
    """Verify that both calibration paths refuse values that are no finite real numbers."""

    @pytest.mark.parametrize("value", _NO_FINITE_REAL_NUMBER)
    @pytest.mark.parametrize("name", ["reference_field_T", "elongation", "mass_amu"])
    def test_equilibrium_path_refuses_an_argument(self, name: str, value: Any) -> None:
        """Name the argument instead of reading a Boolean or text as a number."""
        arguments = {"reference_field_T": 5.0, name: value}
        with pytest.raises(ValueError, match=name):
            calibrate_frc_surrogate_from_equilibrium(_RecordedEquilibrium(), **arguments)

    @pytest.mark.parametrize("value", _NO_FINITE_REAL_NUMBER)
    @pytest.mark.parametrize(
        "name", ["s_parameter", "density_peak_m3", "target_separatrix_radius_m"]
    )
    def test_equilibrium_path_refuses_a_solver_value(self, name: str, value: Any) -> None:
        """Name the equilibrium value that is no finite real number."""
        equilibrium = replace(_RecordedEquilibrium(), **{name: value})
        with pytest.raises(ValueError, match=f"equilibrium.{name}"):
            calibrate_frc_surrogate_from_equilibrium(equilibrium, reference_field_T=5.0)

    @pytest.mark.parametrize("value", _NO_FINITE_REAL_NUMBER)
    @pytest.mark.parametrize("name", [item.name for item in fields(FRCPlasmaSurrogate)])
    def test_equilibrium_path_refuses_a_restored_base(self, name: str, value: Any) -> None:
        """Check all ten base fields, also those that the equilibrium replaces."""
        with pytest.raises(ValueError, match=name):
            calibrate_frc_surrogate_from_equilibrium(
                _RecordedEquilibrium(),
                reference_field_T=5.0,
                base_surrogate=_restored_surrogate(name, value),
            )

    @pytest.mark.parametrize("value", _NO_FINITE_REAL_NUMBER)
    @pytest.mark.parametrize("name", ["reference_field_T", "elongation", "mass_amu"])
    def test_solver_path_refuses_an_argument_before_solving(self, name: str, value: Any) -> None:
        """Refuse the argument without the optional solver being installed or run."""
        arguments: dict[str, Any] = {**_SOLVER_INPUTS, "B_ext": 5.0}
        arguments["B_ext" if name == "reference_field_T" else name] = value
        with pytest.raises(ValueError, match=name):
            calibrate_frc_surrogate_from_inputs(**arguments)

    @pytest.mark.parametrize("value", _NO_FINITE_REAL_NUMBER)
    @pytest.mark.parametrize("name", [item.name for item in fields(FRCPlasmaSurrogate)])
    def test_solver_path_refuses_a_restored_base_before_solving(
        self, name: str, value: Any
    ) -> None:
        """Apply the check of the ten base fields before the equilibrium is solved."""
        arguments: dict[str, Any] = {**_SOLVER_INPUTS, "B_ext": 5.0}
        with pytest.raises(ValueError, match=name):
            calibrate_frc_surrogate_from_inputs(
                **arguments, base_surrogate=_restored_surrogate(name, value)
            )

    def test_calibration_keeps_an_unusual_finite_exponent(self) -> None:
        """Carry an inherited finite exponent into the model with an unchanged record."""
        base = FRCPlasmaSurrogate(s_compression_exponent=-0.25)
        surrogate, calibration = calibrate_frc_surrogate_from_equilibrium(
            _RecordedEquilibrium(), reference_field_T=5.0, base_surrogate=base
        )
        assert surrogate == replace(
            base,
            reference_field_T=5.0,
            reference_s_parameter=21.077499295267437,
            plasma_mass_density_kg_per_m3=1.3836972458916057e-05,
        )
        assert calibration.to_json() == _ISSUED_RECORD


class TestIssuedRecords:
    """Verify that records of earlier releases load and keep their bytes."""

    @pytest.mark.parametrize("payload", [_ISSUED_RECORD, _ISSUED_RECORD_WITH_GRID])
    def test_issued_record_loads_with_identical_bytes(self, payload: str) -> None:
        """Load a real issued record and write the same text again."""
        assert FusionCoreFRCCalibration.from_json(payload).to_json() == payload

    def test_record_with_integers_loads(self) -> None:
        """Read a JSON integer as the number it is."""
        payload = json.loads(_ISSUED_RECORD)
        payload["reference_field_T"] = 5
        assert FusionCoreFRCCalibration.from_dict(payload).to_json() == _ISSUED_RECORD

    def test_record_with_an_undefined_null_radius_loads(self) -> None:
        """Load a null radius of NaN, which earlier releases write and read as well."""
        payload = json.loads(_ISSUED_RECORD)
        payload["null_radius_m"] = float("nan")
        assert np.isnan(FusionCoreFRCCalibration.from_dict(payload).null_radius_m)

    @pytest.mark.parametrize("value", [True, "5.0", None, [5.0]])
    @pytest.mark.parametrize("name", _POSITIVE_RECORD_FIELDS)
    def test_record_with_a_value_of_another_type_is_refused(self, name: str, value: Any) -> None:
        """Refuse a Boolean, text, null or list where the record holds a number."""
        payload = json.loads(_ISSUED_RECORD)
        payload[name] = value
        with pytest.raises(ValueError, match=name):
            FusionCoreFRCCalibration.from_json(json.dumps(payload))


# ---------------------------------------------------------------------------
# package export surface
# ---------------------------------------------------------------------------


def test_symbols_exported_from_bridge_package() -> None:
    """Keep bridge-package exports identical to implementation symbols."""
    from scpn_quantum_control import bridge

    assert (
        bridge.calibrate_frc_surrogate_from_equilibrium is calibrate_frc_surrogate_from_equilibrium
    )
    assert bridge.FusionCoreFRCCalibration is FusionCoreFRCCalibration

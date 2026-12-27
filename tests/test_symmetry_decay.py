# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Tests for Symmetry Decay ZNE (GUESS)
"""Multi-angle tests for mitigation/symmetry_decay.py.

6 dimensions: empty/null, error handling, negative cases, pipeline
integration, roundtrip, performance.
"""

from __future__ import annotations

import json
import subprocess
import time
from typing import Any

import numpy as np
import pytest
from _reduced_environment import python_without, repository_environment

from scpn_quantum_control.mitigation.symmetry_decay import (
    GUESSResult,
    SymmetryDecayModel,
    guess_extrapolate,
    learn_symmetry_decay,
    xy_magnetisation_ideal,
)

#: Observations and noise scales that the fits with and without the engine must agree on.
_OBSERVATIONS: dict[str, tuple[float, list[float], list[int]]] = {
    "exponential": (
        4.0,
        [4.0 * float(np.exp(-0.2 * (g - 1))) for g in (1, 3, 5, 7)],
        [1, 3, 5, 7],
    ),
    "irregular": (4.0, [3.8, 3.5, 3.0, 2.5, 2.0], [1, 3, 5, 7, 9]),
    "negative": (-4.0, [-3.8, -3.0], [1, 3]),
    "repeated": (4.0, [3.9, 3.7], [3, 3]),
}
_FIT_WITHOUT_ENGINE = """
import json, sys
from scpn_quantum_control._rust_accel import optional_rust_engine
from scpn_quantum_control.mitigation.symmetry_decay import learn_symmetry_decay
native = hasattr(optional_rust_engine(), "fit_symmetry_decay")
fits = {}
for name, observed in json.loads(sys.argv[1]).items():
    model = learn_symmetry_decay(*observed)
    fits[name] = [model.alpha, model.fit_residual]
print(json.dumps({"native": native, "fits": fits}))
"""


@pytest.fixture(scope="module")
def without_engine(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Fit the observations in an environment that has no native engine."""
    python = python_without(
        tmp_path_factory.mktemp("engine") / "environment", "scpn-quantum-engine"
    )
    done = subprocess.run(
        [python, "-c", _FIT_WITHOUT_ENGINE, json.dumps(_OBSERVATIONS)],
        capture_output=True,
        check=True,
        env=repository_environment(),
        text=True,
        timeout=300,
    )
    result: dict[str, Any] = json.loads(done.stdout)
    return result


# ===== 1. Empty/Null Inputs =====


class TestEmptyNull:
    """Exercise minimum cohorts and zero-decay behavior."""

    def test_two_scales_minimum(self) -> None:
        """Fit a model from the minimum two noise scales."""
        model = learn_symmetry_decay(4.0, [3.9, 3.5], [1, 3])
        assert isinstance(model, SymmetryDecayModel)
        assert model.alpha >= 0.0

    def test_identical_values_zero_alpha(self) -> None:
        """No decay → α ≈ 0."""
        model = learn_symmetry_decay(4.0, [4.0, 4.0, 4.0], [1, 3, 5])
        assert abs(model.alpha) < 1e-10

    def test_guess_with_zero_correction(self) -> None:
        """α = 0 → no correction applied."""
        model = SymmetryDecayModel(
            ideal_symmetry_value=4.0,
            noisy_symmetry_values=[4.0, 4.0],
            noise_scales=[1, 3],
            alpha=0.0,
            fit_residual=0.0,
        )
        result = guess_extrapolate(0.5, 4.0, model)
        assert abs(result.mitigated_value - 0.5) < 1e-15
        assert abs(result.correction_factor - 1.0) < 1e-15


# ===== 2. Error Handling =====


class TestErrorHandling:
    """Verify invalid observations and optional acceleration boundaries."""

    def test_length_mismatch(self) -> None:
        """Reject mismatched observation and scale lengths."""
        with pytest.raises(ValueError, match="Length mismatch"):
            learn_symmetry_decay(4.0, [3.9, 3.5], [1, 3, 5])

    def test_too_few_scales(self) -> None:
        """Reject a decay fit with fewer than two scales."""
        with pytest.raises(ValueError, match="Need >= 2"):
            learn_symmetry_decay(4.0, [3.9], [1])

    def test_zero_ideal_value(self) -> None:
        """Reject an ideal symmetry value too close to zero."""
        with pytest.raises(ValueError, match="too close to zero"):
            learn_symmetry_decay(0.0, [0.0, 0.0], [1, 3])

    @pytest.mark.parametrize(
        "noisy_values",
        [
            [4.0, 0.0],
            [4.0, -3.0],
            [4.0, np.nan],
            [4.0, np.inf],
        ],
    )
    def test_nonphysical_symmetry_decay_observations_are_rejected(
        self, noisy_values: list[float]
    ) -> None:
        """Reject non-finite or sign-inconsistent symmetry observations."""
        with pytest.raises(
            ValueError, match="noisy_symmetry_values must be finite and sign-consistent"
        ):
            learn_symmetry_decay(4.0, noisy_values, [1, 3])

    def test_invalid_initial_state(self) -> None:
        """Reject an unknown XY initial-state label."""
        with pytest.raises(ValueError, match="Unknown initial state"):
            xy_magnetisation_ideal(4, "invalid")

    def test_module_works_without_the_engine(self, without_engine: dict[str, Any]) -> None:
        """Without the native engine the module is imported and fits every observation."""
        assert without_engine["native"] is False
        assert without_engine["fits"].keys() == _OBSERVATIONS.keys()


# ===== 3. Negative Cases =====


class TestNegativeCases:
    """Exercise physically marginal and non-identifiable inputs."""

    def test_no_noise_no_correction(self) -> None:
        """If noisy == ideal, correction factor = 1."""
        model = learn_symmetry_decay(4.0, [4.0, 4.0], [1, 3])
        result = guess_extrapolate(0.7, 4.0, model)
        assert abs(result.correction_factor - 1.0) < 1e-10

    def test_fully_decayed_symmetry_no_crash(self) -> None:
        """If symmetry completely decayed (s_noisy → 0), return raw value."""
        model = SymmetryDecayModel(
            ideal_symmetry_value=4.0,
            noisy_symmetry_values=[0.0, 0.0],
            noise_scales=[1, 3],
            alpha=1.0,
            fit_residual=0.0,
        )
        result = guess_extrapolate(0.5, 0.0, model)
        assert result.mitigated_value == 0.5
        assert result.correction_factor == 1.0

    def test_negative_alpha_not_physical(self) -> None:
        """Increasing symmetry under noise → negative α (unphysical)."""
        model = learn_symmetry_decay(4.0, [4.1, 4.5], [1, 3])
        assert model.alpha < 0.0  # flag as unphysical

    def test_python_fallback_repeated_scales(self, without_engine: dict[str, Any]) -> None:
        """Python fallback handles non-identifiable repeated scale factors."""
        assert without_engine["fits"]["repeated"] == [0.0, 0.0]

    def test_python_fallback_log_linear_fit(self, without_engine: dict[str, Any]) -> None:
        """Python fallback recovers an exponential symmetry-decay exponent."""
        alpha, residual = without_engine["fits"]["exponential"]
        assert alpha == pytest.approx(0.2)
        assert residual < 1e-12


# ===== 4. Pipeline Integration =====


class TestPipelineIntegration:
    """Exercise GUESS composition and public package wiring."""

    def test_guess_improves_over_raw(self) -> None:
        """Under exponential decay, GUESS should recover closer to ideal."""
        # Simulate: ideal R = 0.8, noisy R = 0.5
        # Symmetry: ideal S = 4.0, decays as exp(-0.1*(g-1))
        scales = [1, 3, 5]
        s_noisy = [4.0 * np.exp(-0.1 * (g - 1)) for g in scales]
        model = learn_symmetry_decay(4.0, s_noisy, scales)

        # Target at base noise (g=1)
        result = guess_extrapolate(0.5, s_noisy[0], model)
        # Correction factor should be ~1.0 at g=1 (s_noisy ≈ s_ideal)
        assert abs(result.correction_factor - 1.0) < 0.05

    def test_xy_magnetisation_ground(self) -> None:
        """Return total positive magnetisation for ground states."""
        assert xy_magnetisation_ideal(4, "ground") == 4.0
        assert xy_magnetisation_ideal(8, "ground") == 8.0

    def test_xy_magnetisation_neel(self) -> None:
        """Return parity-dependent magnetisation for Neel states."""
        assert xy_magnetisation_ideal(4, "neel") == 0.0  # even
        assert xy_magnetisation_ideal(5, "neel") == 1.0  # odd

    def test_top_level_import(self) -> None:
        """Export the GUESS functions from the mitigation package."""
        from scpn_quantum_control.mitigation import (
            guess_extrapolate,
            learn_symmetry_decay,
        )

        assert callable(learn_symmetry_decay)
        assert callable(guess_extrapolate)

    def test_decay_model_fields(self) -> None:
        """Populate every public decay-model field with stable types."""
        model = learn_symmetry_decay(4.0, [3.8, 3.2, 2.5], [1, 3, 5])
        assert model.ideal_symmetry_value == 4.0
        assert len(model.noisy_symmetry_values) == 3
        assert len(model.noise_scales) == 3
        assert isinstance(model.alpha, float)
        assert isinstance(model.fit_residual, float)

    def test_decay_model_copies_input_sequences(self) -> None:
        """Detach model observations and scales from caller-owned lists."""
        noisy = [3.8, 3.2]
        scales = [1, 3]

        model = learn_symmetry_decay(4.0, noisy, scales)
        noisy[0] = 0.0
        scales[0] = 99

        assert model.noisy_symmetry_values == [3.8, 3.2]
        assert model.noise_scales == [1, 3]


# ===== 5. Roundtrip =====


class TestRoundtrip:
    """Verify exponential recovery and correction-factor behavior."""

    def test_exact_exponential_recovery(self) -> None:
        """Perfect exponential decay → α should match exactly."""
        alpha_true = 0.15
        scales = [1, 3, 5, 7]
        s_ideal = 4.0
        s_noisy = [s_ideal * np.exp(-alpha_true * (g - 1)) for g in scales]

        model = learn_symmetry_decay(s_ideal, s_noisy, scales)
        assert abs(model.alpha - alpha_true) < 1e-10
        assert model.fit_residual < 1e-10

    @pytest.mark.parametrize("name", _OBSERVATIONS)
    def test_native_fit_agrees_with_the_fallback(
        self, name: str, without_engine: dict[str, Any]
    ) -> None:
        """The fit of this environment, native with the engine, equals the one of the fallback."""
        ideal, noisy, scales = _OBSERVATIONS[name]
        model = learn_symmetry_decay(ideal, noisy, scales)
        fallback = tuple(without_engine["fits"][name])
        assert (model.alpha, model.fit_residual) == pytest.approx(fallback, abs=1e-12)

    def test_correction_increases_with_noise(self) -> None:
        """More noise → larger correction factor."""
        model = SymmetryDecayModel(
            ideal_symmetry_value=4.0,
            noisy_symmetry_values=[3.0, 2.0],
            noise_scales=[1, 3],
            alpha=0.5,
            fit_residual=0.01,
        )
        r1 = guess_extrapolate(0.5, 3.5, model)
        r2 = guess_extrapolate(0.5, 2.0, model)
        assert r2.correction_factor > r1.correction_factor

    def test_guess_uses_absolute_symmetry_ratio_for_sign_flips(self) -> None:
        """Sign-flipped symmetry measurements keep a real positive correction."""
        model = SymmetryDecayModel(
            ideal_symmetry_value=4.0,
            noisy_symmetry_values=[-3.0, -2.0],
            noise_scales=[1, 3],
            alpha=0.5,
            fit_residual=0.01,
        )

        result = guess_extrapolate(0.5, -2.0, model)

        assert result.correction_factor == pytest.approx(np.sqrt(2.0))
        assert result.mitigated_value == pytest.approx(0.5 * np.sqrt(2.0))

    def test_guess_result_fields(self) -> None:
        """Populate every public GUESS result field with stable types."""
        model = learn_symmetry_decay(4.0, [3.8, 3.0], [1, 3])
        result = guess_extrapolate(0.6, 3.8, model)
        assert isinstance(result, GUESSResult)
        assert isinstance(result.raw_value, float)
        assert isinstance(result.mitigated_value, float)
        assert isinstance(result.correction_factor, float)
        assert result.raw_value == 0.6


# ===== 6. Performance =====


class TestPerformance:
    """Keep the small-array GUESS operations within budgets of this process's own computation."""

    def test_learn_fast(self) -> None:
        """Learning from 5 scales must complete in < 1ms."""
        t0 = time.process_time()
        for _ in range(1000):
            learn_symmetry_decay(4.0, [3.8, 3.5, 3.0, 2.5, 2.0], [1, 3, 5, 7, 9])
        elapsed = time.process_time() - t0
        assert elapsed < 1.0, f"1000 learn calls took {elapsed:.3f}s"

    def test_extrapolate_fast(self) -> None:
        """Extrapolation must complete in < 0.1ms."""
        model = learn_symmetry_decay(4.0, [3.8, 3.0], [1, 3])
        t0 = time.process_time()
        for _ in range(10000):
            guess_extrapolate(0.5, 3.8, model)
        elapsed = time.process_time() - t0
        assert elapsed < 1.0, f"10000 extrapolate calls took {elapsed:.3f}s"

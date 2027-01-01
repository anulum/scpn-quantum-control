# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# oscillatools — refusals of the Rust functions for a decaying coupling
"""Call the Rust functions directly with arguments that the Python functions never pass on."""

from __future__ import annotations

import numpy as np
import pytest

engine = pytest.importorskip("scpn_quantum_engine")

ORDER = 40


def test_the_engine_checks_its_own_arguments() -> None:
    """A direct caller of the Rust functions meets the same refusals."""
    phases, omega = np.linspace(-1.0, 1.0, ORDER), np.zeros(ORDER)
    none, no_weight = np.zeros(0, dtype=np.int64), np.zeros(0)
    fine = (1.0, 0.1, none, none, no_weight)
    one, two = np.array([1]), np.array([2])
    for entries, told in (
        ((np.inf, 0.1, none, none, no_weight), "strength must be finite"),
        ((1.0, -0.1, none, none, no_weight), "not negative"),
        ((1.0, 0.1, one, none, np.ones(1)), "equal length"),
        ((1.0, 0.1, one, two, np.array([np.nan])), "finite values"),
        ((1.0, 0.1, one, one, np.ones(1)), "on its diagonal"),
        ((1.0, 0.1, one, np.array([ORDER]), np.ones(1)), "outside the matrix"),
        ((1.0, 0.1, np.array([-1]), one, np.ones(1)), "outside the matrix"),
        ((1.0, 0.1, np.array([1, 1]), np.array([2, 2]), np.ones(2)), "repeated"),
    ):
        with pytest.raises(ValueError, match=told):
            engine.decaying_kuramoto_force(phases, entries)
    with pytest.raises(ValueError, match="at least one oscillator"):
        engine.decaying_kuramoto_force(no_weight, fine)
    with pytest.raises(ValueError, match="omega must have shape"):
        engine.decaying_kuramoto_rk4(phases, omega[:-1], fine, 0.1, 4, 1)
    for dt, steps, every in ((np.nan, 4, 1), (0.1, 4, 0), (0.1, 4, 3)):
        with pytest.raises(ValueError, match="multiple of a positive record_every"):
            engine.decaying_kuramoto_rk4(phases, omega, fine, dt, steps, every)
    for t_end, control in ((-1.0, (1e-8, 1e-8, 9)), (1.0, (-1.0, 1e-8, 9)), (1.0, (0.1, 0.0, 9))):
        with pytest.raises(ValueError, match="t_end must be finite"):
            engine.decaying_kuramoto_dopri(phases, omega, fine, t_end, control)

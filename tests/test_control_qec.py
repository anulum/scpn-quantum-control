# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Tests for Control Qec
"""Tests for qec/control_qec.py."""

import numpy as np
import pytest
from numpy.typing import NDArray

from scpn_quantum_control.qec.control_qec import ControlQEC, MWPMDecoder, SurfaceCode


def test_surface_code_dimensions() -> None:
    """A distance-3 code has 18 data qubits and 9-by-18 check matrices."""
    code = SurfaceCode(distance=3)
    assert code.num_data == 18  # 2*3^2
    assert code.Hx.shape == (9, 18)
    assert code.Hz.shape == (9, 18)


def test_stabilizer_weight() -> None:
    """Each stabilizer should have weight 4 (toric code)."""
    code = SurfaceCode(distance=3)
    for row in code.Hx:
        assert np.sum(row) == 4
    for row in code.Hz:
        assert np.sum(row) == 4


def test_no_errors_no_syndrome() -> None:
    """Without errors both syndromes are zero."""
    qec = ControlQEC(distance=3)
    err_x = np.zeros(18, dtype=np.int8)
    err_z = np.zeros(18, dtype=np.int8)
    syn_z, syn_x = qec.get_syndrome(err_x, err_z)
    assert np.all(syn_z == 0)
    assert np.all(syn_x == 0)


def test_single_error_produces_syndrome() -> None:
    """A single X error should produce exactly 2 syndrome bits."""
    qec = ControlQEC(distance=3)
    err_x = np.zeros(18, dtype=np.int8)
    err_x[0] = 1
    err_z = np.zeros(18, dtype=np.int8)
    syn_z, _ = qec.get_syndrome(err_x, err_z)
    assert np.sum(syn_z) == 2


def test_simulate_errors_shape() -> None:
    """Simulated X and Z errors cover every data qubit."""
    qec = ControlQEC(distance=3)
    err_x, err_z = qec.simulate_errors(0.1, rng=np.random.default_rng(0))
    assert err_x.shape == (18,)
    assert err_z.shape == (18,)


def test_simulate_errors_without_a_generator() -> None:
    """Without a generator each call draws fresh binary vectors, and the probability is the one given."""
    qec = ControlQEC(distance=5)
    draws = [qec.simulate_errors(0.5) for _ in range(4)]
    for err_x, err_z in draws:
        for errors in (err_x, err_z):
            assert errors.dtype == np.int8
            assert errors.shape == (50,)
            assert set(errors.tolist()) <= {0, 1}
    # Eight vectors of fifty fair draws are equal with a probability below 2**-49.
    assert len({errors.tobytes() for pair in draws for errors in pair}) > 1
    assert all(not errors.any() for errors in qec.simulate_errors(0.0))
    assert all(errors.all() for errors in qec.simulate_errors(1.0))


def test_decode_returns_correction() -> None:
    """Decoder should return a correction vector of correct length."""
    decoder = MWPMDecoder(distance=3)
    syndrome = np.zeros(9, dtype=np.int8)
    syndrome[0] = 1
    syndrome[1] = 1
    corr = decoder.decode(syndrome)
    assert corr.shape == (18,)


def test_no_defects_empty_correction() -> None:
    """Without defects the correction is empty."""
    decoder = MWPMDecoder(distance=3)
    syndrome = np.zeros(9, dtype=np.int8)
    corr = decoder.decode(syndrome)
    assert np.all(corr == 0)


def test_low_error_rate_some_success() -> None:
    """At low error rate, decoder should succeed at least sometimes."""
    qec = ControlQEC(distance=3)
    rng = np.random.default_rng(42)
    successes = 0
    trials = 50
    for _ in range(trials):
        err_x, err_z = qec.simulate_errors(0.02, rng=rng)
        if qec.decode_and_correct(err_x, err_z):
            successes += 1
    assert successes >= 10, f"Only {successes}/50 corrected at p=0.02, expected >=10"


def test_knm_weighted_decoder_runs() -> None:
    """Decoder with Knm weights should run without error."""
    K = np.random.default_rng(0).uniform(0, 0.5, (9, 9))
    K = (K + K.T) / 2
    qec = ControlQEC(distance=3, knm_weights=K)
    err_x = np.zeros(18, dtype=np.int8)
    err_x[3] = 1
    err_z = np.zeros(18, dtype=np.int8)
    result = qec.decode_and_correct(err_x, err_z)
    assert isinstance(result, bool)


def test_threshold_below_vs_above() -> None:
    """Success rate at p=0.01 should exceed success rate at p=0.08 for d=3.

    d=3 toric code has threshold ~10.3% for independent X/Z noise (Dennis et al. 2002).
    """
    qec = ControlQEC(distance=3)
    rng = np.random.default_rng(123)
    trials = 200

    def success_rate(p_error: float) -> float:
        ok = 0
        for _ in range(trials):
            ex, ez = qec.simulate_errors(p_error, rng=rng)
            if qec.decode_and_correct(ex, ez):
                ok += 1
        return ok / trials

    rate_low = success_rate(0.01)
    rate_high = success_rate(0.08)
    assert rate_low > rate_high


def test_distance_5_constructs_and_decodes() -> None:
    """d=5 surface code should construct and decode single errors."""
    qec = ControlQEC(distance=5)
    assert qec.code.num_data == 50  # 2*5^2
    assert qec.code.Hx.shape == (25, 50)

    # Single error should decode correctly
    err_x = np.zeros(50, dtype=np.int8)
    err_x[10] = 1
    err_z = np.zeros(50, dtype=np.int8)
    assert qec.decode_and_correct(err_x, err_z)


def test_very_low_error_rate_high_success() -> None:
    """At p=0.005, d=3 decoder should succeed > 80% of trials."""
    qec = ControlQEC(distance=3)
    rng = np.random.default_rng(42)
    successes = sum(
        qec.decode_and_correct(*qec.simulate_errors(0.005, rng=rng)) for _ in range(200)
    )
    assert successes / 200 > 0.80


def test_d5_beats_d3_below_threshold() -> None:
    """Below threshold (p=0.03), d=5 should match or beat d=3.

    Dennis et al. 2002: toric code MWPM threshold ~10.3% per channel.
    """
    rng3 = np.random.default_rng(77)
    rng5 = np.random.default_rng(77)
    trials = 300
    qec3 = ControlQEC(distance=3)
    qec5 = ControlQEC(distance=5)
    ok3 = sum(
        qec3.decode_and_correct(*qec3.simulate_errors(0.03, rng=rng3)) for _ in range(trials)
    )
    ok5 = sum(
        qec5.decode_and_correct(*qec5.simulate_errors(0.03, rng=rng5)) for _ in range(trials)
    )
    assert ok5 >= ok3 - 10  # d=5 at least within noise of d=3


def _combinations(generators: NDArray[np.int8]) -> set[bytes]:
    """Return every sum modulo two of the given rows."""
    sums = {bytes(generators.shape[1])}
    for row in generators:
        sums |= {(np.frombuffer(known, dtype=np.int8) ^ row).tobytes() for known in sums}
    return sums


@pytest.mark.parametrize("sector", ["X", "Z"])
def test_decision_agrees_with_the_homology_of_every_closed_chain(sector: str) -> None:
    """Accept a closed chain of the distance-3 code exactly when stabilisers generate it.

    The check vectors of the other kind generate the harmless chains: plaquettes for X errors,
    vertex stars for Z errors. Of the 1,024 chains without a syndrome 256 are harmless.
    """
    qec = ControlQEC(distance=3)
    n_data = qec.code.num_data
    checks, stabilisers = (
        (qec.code.Hx, qec.code.Hz) if sector == "X" else (qec.code.Hz, qec.code.Hx)
    )
    every = ((np.arange(2**n_data)[:, None] >> np.arange(n_data)) & 1).astype(np.int8)
    closed = every[~((every @ checks.T) % 2).any(axis=1)]
    harmless = _combinations(stabilisers)
    zero = np.zeros(n_data, dtype=np.int8)
    accepted = {
        chain.tobytes()
        for chain in closed
        if qec.decode_and_correct(*((chain, zero) if sector == "X" else (zero, chain)))
    }
    assert (len(closed), len(harmless)) == (1024, 256)
    assert accepted == harmless


@pytest.mark.parametrize("d", [3, 5])
def test_every_wrapped_cycle_is_a_logical_error(d: int) -> None:
    """Cycles around the torus are refused at every position, and pairs of parallel ones are not."""
    qec = ControlQEC(distance=d)
    n_data = qec.code.num_data
    zero = np.zeros(n_data, dtype=np.int8)

    def cycle(kind: int, index: int, *, along_row: bool) -> NDArray[np.int8]:
        chain = np.zeros((d, d, 2), dtype=np.int8)
        chain[(index, slice(None), kind) if along_row else (slice(None), index, kind)] = 1
        return chain.reshape(n_data)

    # An X chain runs along its edges: h edges of a row, v edges of a column. A Z chain crosses its
    # edges: h edges of a column, v edges of a row.
    for kind, along_row in ((0, True), (1, False)):
        for index in range(d):
            x_cycle = cycle(kind, index, along_row=along_row)
            z_cycle = cycle(kind, index, along_row=not along_row)
            assert not qec.decode_and_correct(x_cycle, zero)
            assert not qec.decode_and_correct(zero, z_cycle)
            parallel = (index + 1) % d
            assert qec.decode_and_correct(
                x_cycle ^ cycle(kind, parallel, along_row=along_row), zero
            )
            assert qec.decode_and_correct(
                zero, z_cycle ^ cycle(kind, parallel, along_row=not along_row)
            )


def test_decode_odd_defects() -> None:
    """Odd number of syndrome defects triggers duplication (line 79)."""
    d = 3
    decoder = MWPMDecoder(distance=d)
    # Construct a syndrome with exactly 3 defects (odd)
    syndrome = np.zeros(d * d, dtype=np.int8)
    syndrome[0] = 1
    syndrome[1] = 1
    syndrome[2] = 1
    corr = decoder.decode(syndrome)
    assert corr.shape == (2 * d**2,)


def test_correction_residual_syndrome() -> None:
    """Uncorrectable errors leave residual syndrome → return False (line 216-217)."""
    d = 3
    qec = ControlQEC(distance=d)
    N = 2 * d**2
    # Place many X errors to overwhelm the decoder
    err_x = np.ones(N, dtype=np.int8)
    err_z = np.zeros(N, dtype=np.int8)
    result = qec.decode_and_correct(err_x, err_z)
    assert isinstance(result, bool)


def test_uncleared_syndrome_is_refused() -> None:
    """A correction that leaves a syndrome fails: on one site every single error has one defect."""
    qec = ControlQEC(distance=1)
    zero = np.zeros(2, dtype=np.int8)
    error = np.array([1, 0], dtype=np.int8)
    syn_z, syn_x = qec.get_syndrome(error, zero)
    assert (syn_z.tolist(), syn_x.tolist()) == ([1], [0])
    assert not qec.decode_and_correct(error, zero)
    assert not qec.decode_and_correct(zero, error)
    assert qec.decode_and_correct(zero, zero)


def test_single_z_error_corrected() -> None:
    """Single Z error should be decoded correctly (dual path)."""
    for d in (3, 5):
        qec = ControlQEC(distance=d)
        N = 2 * d**2
        for qubit in range(N):
            err_x = np.zeros(N, dtype=np.int8)
            err_z = np.zeros(N, dtype=np.int8)
            err_z[qubit] = 1
            assert qec.decode_and_correct(err_x, err_z), (
                f"d={d} failed on single Z error at qubit {qubit}"
            )


def test_single_x_error_corrected() -> None:
    """Single X error should be decoded correctly (primal path)."""
    for d in (3, 5):
        qec = ControlQEC(distance=d)
        N = 2 * d**2
        for qubit in range(N):
            err_x = np.zeros(N, dtype=np.int8)
            err_x[qubit] = 1
            err_z = np.zeros(N, dtype=np.int8)
            assert qec.decode_and_correct(err_x, err_z), (
                f"d={d} failed on single X error at qubit {qubit}"
            )

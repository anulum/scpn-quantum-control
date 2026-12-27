# Open-System Hardware Circuits

Hardware-executable methods for simulating open quantum systems on NISQ
devices. Two complementary approaches:

1. **Single-ancilla Lindblad circuit** (`phase/ancilla_lindblad.py`) —
   deterministic circuit with mid-circuit measurement and reset
2. **Monte Carlo Wave Function** (`phase/tensor_jump.py`) — stochastic
   trajectory sampling, scales better than full density matrix

---

## Part 1: Single-Ancilla Lindblad Circuit

`scpn_quantum_control.phase.ancilla_lindblad`

### Theory

Full Lindblad evolution requires the density matrix ($4^n$ elements) —
impossible on quantum hardware. The single-ancilla method avoids this by
simulating dissipation through repeated system-environment interactions:

1. **Coherent step:** first-order product formula of
   [`compile_xy_trotter`](xy_compiler.md) on the system qubits
2. **Dissipation step:** for each system qubit an $R_y(\theta)$ on the ancilla,
   controlled by the state $|0\rangle$ of the system qubit, with
   $\theta = 2\arcsin\sqrt{p}$ and $p = 1 - e^{-\gamma\,dt}$, then a CNOT from the
   ancilla back to the system qubit
3. **Reset** of the ancilla after each interaction

Tracing out the ancilla leaves the amplitude-damping channel with the Kraus operators
$\mathrm{diag}(\sqrt{1-p}, 1)$ and $\sqrt{p}\,|1\rangle\langle 0|$ on each qubit. It is
exact for one step $dt = t / n_\text{steps}$. The jump has the direction of
[`LindbladKuramotoSolver`](lindblad.md) and of the trajectories below, so with
`gamma_amp = gamma` all three follow the same master equation. The splitting between
the coherent and the dissipative part gives an error that falls as $1/n_\text{steps}$.

The CNOT is what makes the interaction damping. Without it the ancilla would only record
the state of the qubit, which is dephasing.

**Limitation:** This implements amplitude damping only. Pure dephasing
requires a different ancilla protocol (not implemented).

### API Reference

#### `build_ancilla_lindblad_circuit`

```python
from scpn_quantum_control.phase.ancilla_lindblad import build_ancilla_lindblad_circuit

qc = build_ancilla_lindblad_circuit(
    K: np.ndarray,              # float64 (n, n) coupling matrix
    omega: np.ndarray,          # float64 (n,) natural frequencies
    t: float = 0.1,             # evolution time
    trotter_reps: int = 5,      # Trotter steps per coherent block
    gamma: float = 0.05,        # amplitude damping rate
    n_dissipation_steps: int = 3,  # ancilla reset cycles
) -> QuantumCircuit
```

**Returns:** Qiskit `QuantumCircuit` with $n+1$ qubits ($n$ system + 1 ancilla).

#### `ancilla_circuit_stats`

```python
from scpn_quantum_control.phase.ancilla_lindblad import AncillaCircuitStats, ancilla_circuit_stats

stats = ancilla_circuit_stats(K, omega, t=0.1, trotter_reps=5,
                               gamma=0.05, n_dissipation_steps=3)
```

**Returns:**

```python
{
    "n_qubits": int,          # total qubits (system + ancilla)
    "n_system": int,           # system qubits
    "n_ancilla": int,          # always 1
    "n_cx_gates": int,         # CNOTs; a controlled rotation is not counted as CNOTs
    "n_resets": int,           # ancilla reset count
    "total_gates": int,        # all instructions before the final measurement
    "n_dissipation_steps": int,
    "gamma": float,
}
```

The stats payload is typed as `AncillaCircuitStats` and uses integer counts
plus the validated real-valued damping rate.

### Tutorial

```python
import numpy as np
from scpn_quantum_control.phase.ancilla_lindblad import (
    build_ancilla_lindblad_circuit, ancilla_circuit_stats
)

n = 4
K = 0.45 * np.exp(-0.3 * np.abs(np.subtract.outer(range(n), range(n))))
np.fill_diagonal(K, 0.0)
omega = np.linspace(0.8, 1.2, n)

# Build circuit
qc = build_ancilla_lindblad_circuit(K, omega, t=0.5, gamma=0.05,
                                     n_dissipation_steps=5)
print(f"Qubits: {qc.num_qubits} ({n} system + 1 ancilla)")
print(f"Depth: {qc.depth()}, Gates: {qc.size()}")

# Check resource costs before submitting
stats = ancilla_circuit_stats(K, omega, t=0.5, gamma=0.05,
                               n_dissipation_steps=5)
print(f"CX gates: {stats['n_cx_gates']}")
print(f"Resets: {stats['n_resets']}")
```

### Comparison

| Feature | This module | Cattaneo et al. (2024) | Hu et al. (2023) |
|---------|-------------|------------------------|-------------------|
| Ancilla count | 1 | 1 | 1 |
| Reset protocol | Mid-circuit reset | Mid-circuit reset | Post-selection |
| Hamiltonian | Kuramoto-XY | Generic | Heisenberg |
| Hardware tested | No, simulation only | IBM | Simulation only |

---

## Part 2: Monte Carlo Wave Function (MCWF)

`scpn_quantum_control.phase.tensor_jump`

### Theory

The MCWF method (also called Quantum Jump method) replaces the density
matrix with an ensemble of stochastic pure-state trajectories. Each
trajectory evolves under the effective non-Hermitian Hamiltonian:

$$H_\text{eff} = H - \frac{i}{2}\sum_k L_k^\dagger L_k$$

At each time step $dt$:

1. Evolve: $|\psi(t+dt)\rangle = e^{-iH_\text{eff}\,dt}|\psi(t)\rangle$
2. Compute jump probability: $dp = 1 - \langle\psi|\psi\rangle$
3. With probability $dp$, apply a quantum jump: $|\psi\rangle \to L_k|\psi\rangle / \|L_k|\psi\rangle\|$
4. Otherwise, renormalise: $|\psi\rangle \to |\psi\rangle / \|\psi\|$

Averaging linear trajectory observables recovers the corresponding Lindblad
expectation in the converged sampling and time-step limit. The stored
`R_mean` averages individual magnitudes; it is a different estimand from the
magnitude evaluated on an averaged density matrix.

**Advantage over Lindblad:** Memory scales as $O(2^n)$ (state vector)
instead of $O(4^n)$ (density matrix). Each trajectory is independent →
trivially parallelisable.

**Disadvantage:** Finite-sample uncertainty and finite jump-step error are
separate. Required trajectory counts depend on the observable, rates, horizon
and precision; a smooth plotted curve is not a calibrated uncertainty bound.

### API Reference

#### `mcwf_trajectory`

```python
from scpn_quantum_control.phase.tensor_jump import mcwf_trajectory

result = mcwf_trajectory(
    K: np.ndarray,              # (n, n) coupling matrix
    omega: np.ndarray,          # (n,) frequencies
    gamma_amp: float = 0.05,    # amplitude damping rate
    gamma_deph: float = 0.0,    # dephasing rate
    t_max: float = 1.0,         # total time
    dt: float = 0.05,           # time step
    seed: int | None = None,    # RNG seed
) -> dict
```

**Returns:**

```python
{
    "times": np.ndarray,      # n_steps + 1 samples, or one at zero horizon
    "R": np.ndarray,          # order parameter at each step
    "psi_final": np.ndarray,  # final state vector, shape (2^n,)
    "n_jumps": int,            # total quantum jumps in this trajectory
}
```

#### `mcwf_ensemble`

```python
from scpn_quantum_control.phase.tensor_jump import mcwf_ensemble

result = mcwf_ensemble(
    K: np.ndarray,
    omega: np.ndarray,
    gamma_amp: float = 0.05,
    gamma_deph: float = 0.0,
    t_max: float = 1.0,
    dt: float = 0.05,
    n_trajectories: int = 50,
    seed: int | None = None,
) -> dict
```

**Returns:**

```python
{
    "times": np.ndarray,           # n_steps + 1 samples, or one at zero horizon
    "R_mean": np.ndarray,          # ensemble-averaged R(t)
    "R_std": np.ndarray,           # population standard deviation, not standard error
    "R_trajectories": np.ndarray,  # shape (n_trajectories, n_time_samples)
    "total_jumps": int,             # total jumps across all trajectories
    "n_trajectories": int,          # original requested positive count
}
```

### Seeded Objective Evidence

`run_open_system_objective_suite()` uses the production `mcwf_ensemble`
trajectory-batch path for bounded objective rows:

```python
from scpn_quantum_control.phase import run_open_system_objective_suite


suite = run_open_system_objective_suite(backends=("mcwf_ensemble",))
record = suite.records[0]
print(record.gradient)
print(record.reproducibility_certificate.same_seed_max_abs_diff)
```

The MCWF row records the trajectory-batch shape, seed, final ensemble mean,
standard deviation, total jumps, and same-seed replay difference. The gradient
is a central finite difference over coupling and damping scales with the same
seed replayed for each shifted evaluation. That makes the row deterministic and
reviewable; it does not claim an unbiased stochastic-gradient estimator,
hardware gradient, provider execution, or isolated performance evidence.

### Rust Acceleration

The current MCWF order-parameter accumulation is implemented in Python in
Kronecker qubit order. A Rust engine installation does not make this loop a
native execution route. The separate `LindbladSyncEngine` can use compiled
excitation-transfer operator construction; it has different jump operators
from the amplitude/dephasing solver. Neither path establishes hardware noise
fidelity.

### Tutorial

```python
import numpy as np
from scpn_quantum_control.phase.tensor_jump import mcwf_ensemble
from scpn_quantum_control.phase.lindblad import LindbladKuramotoSolver

n = 4
K = 0.45 * np.exp(-0.3 * np.abs(np.subtract.outer(range(n), range(n))))
np.fill_diagonal(K, 0.0)
omega = np.linspace(0.8, 1.2, n)

# MCWF ensemble
mcwf = mcwf_ensemble(K, omega, gamma_amp=0.1, t_max=1.0, dt=0.05,
                      n_trajectories=100, seed=42)
print(f"MCWF R(T) = {mcwf['R_mean'][-1]:.3f} ± {mcwf['R_std'][-1]:.3f}")
print(f"Total jumps: {mcwf['total_jumps']}")

# Compare with exact Lindblad
solver = LindbladKuramotoSolver(n, K, omega, gamma_amp=0.1)
lindblad = solver.run(t_max=1.0, dt=0.05)
print(f"Lindblad R(T) = {lindblad['R'][-1]:.3f}")

# These R values are different nonlinear estimands; do not test them for equality.
```

For a deterministic unitary reference, pass the same explicit density matrix
to `LindbladKuramotoSolver.run(initial_density_matrix=...)` and set `atol` and
`rtol`. Its `dt` controls output spacing rather than the adaptive integration
error. See the [analytic reference](lindblad.md#analytic-single-qubit-reference)
for Hamiltonian sign, basis ordering and physical-input admission. This local
reference check does not establish stochastic-channel or hardware agreement.
For source-bound rates, ordered child seeds, sample variance and standard
error, use the separate [MCWF sampling companion](open_system_mcwf_product.md#source-bound-sampling-evidence).
Its interval and time-error fields stay unknown rather than borrowing a
confidence claim from same-seed reproducibility.

### Scaling Comparison: Lindblad vs MCWF

| $n$ | Lindblad memory | MCWF memory (1 traj) | MCWF advantage |
|:---:|:---------------:|:--------------------:|:--------------:|
| 8 | 1 MB | 4 KB | 256× |
| 10 | 16 MB | 16 KB | 1,024× |
| 12 | 256 MB | 64 KB | 4,096× |
| 14 | 4 GB | 256 KB | 16,384× |

---

## Choosing Between Methods

| Criterion | Lindblad | MCWF | Ancilla circuit |
|-----------|----------|------|-----------------|
| Error components | Adaptive integration tolerance | Sampling and jump-step error | Splitting and product-formula error, shot noise |
| Memory | $O(4^n)$ | $O(2^n)$ | $O(n)$ qubits |
| Capacity | Admit the full density workspace/history | Admit state and complete sample histories | Target-specific admission |
| Hardware-executable | No | No | On targets with mid-circuit reset |
| Parallelisable | No | Yes (per trajectory) | Yes (shots) |

---

## References

1. Dalibard, J., Castin, Y. & Mølmer, K. "Wave-function approach to
   dissipative processes in quantum optics." *PRL* **68**, 580 (1992).
2. Causer, L. *et al.* "Tensor jump method." *Nature Comms* (2025).
3. Cattaneo, M. *et al.* "Quantum collision models." *PRR* **6**, 043321 (2024).
4. Hu, Z. *et al.* "Open-system simulation on quantum hardware."
   arXiv:2312.05371 (2023).

---

## See Also

- [Lindblad Solver](lindblad.md) — exact density matrix evolution
- [Error Mitigation](error_mitigation.md) — ZNE/DDD for noisy hardware circuits
- [Multi-Platform Export](multi_platform.md) — export ancilla circuits to other platforms

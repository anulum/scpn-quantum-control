# XY-Optimised Circuit Compiler

`scpn_quantum_control.phase.xy_compiler`

Compiler for time evolution under the Kuramoto-XY Hamiltonian

$$H = -\sum_{i<j} K_{ij}(X_iX_j + Y_iY_j) - \sum_i \omega_i Z_i .$$

Each coupling becomes one exact two-qubit gate with two CNOTs. The circuit as a
whole is a product formula with a proven error bound.

---

## Theory

### The XY Gate

$X_iX_j$ and $Y_iY_j$ commute, so

$$U_{XY}(\theta) = e^{-i\theta(X_iX_j + Y_iY_j)} = e^{-i\theta X_iX_j}\, e^{-i\theta Y_iY_j}$$

is exact. A rotation of both qubits about $X$ by $\pi/2$ turns $Y_iY_j$ into
$Z_iZ_j$ and keeps $X_iX_j$. A CNOT then maps $X_iX_j$ to $X$ on its control and
$Z_iZ_j$ to $Z$ on its target. One `Rx` and one `Rz` between two CNOTs therefore
apply both parts at once:

1. `Rx(π/2)` on both qubits,
2. CNOT from $i$ to $j$,
3. `Rx(2θ)` on $i$ and `Rz(2θ)` on $j$,
4. CNOT from $i$ to $j$,
5. `Rx(−π/2)` on both qubits.

The gate exchanges excitations between the two qubits and keeps their number.

### Product Formulas

Couplings that share an oscillator do not commute with each other, and a coupling
does not commute with two unequal frequencies. The compiler applies the terms
$H_1, \dots, H_m$ one after another: all fields first, then all couplings, each in
rising index order.

- **Order 1:** $S_1(\tau) = e^{-iH_m\tau} \cdots e^{-iH_1\tau}$ in each step. The error
  of a fixed evolution time falls as $1/r$ with the number of steps $r$.
- **Order 2:** the symmetric formula with half steps around a whole step of the last
  term. The error falls as $1/r^2$, and each step has almost twice the gates.

`edge_product_error_bound` in
[`phase.trotter_error`](phase_api.md#trotter_error-error-analysis) bounds the
spectral-norm distance between this circuit and the exact evolution.
`edge_product_steps` returns the fewest steps whose bound meets a target.

---

## API Reference

```python
from scpn_quantum_control.phase.xy_compiler import (
    xy_gate,
    xy_terms,
    compile_xy_trotter,
    depth_comparison,
)
```

### `xy_gate`

```python
xy_gate(
    qc: QuantumCircuit,
    i: int,               # first qubit
    j: int,               # second qubit
    angle: float,         # interaction angle θ in radians
) -> None
```

Appends the exact gate $e^{-i\theta(X_iX_j + Y_iY_j)}$ to `qc` in place. A coupling
of the Hamiltonian above has the angle $\theta = -K_{ij}\,t$.

### `xy_terms`

```python
terms = xy_terms(K, omega)   # tuple of XYTerm(coefficient, first, second)
```

Lists the terms in the order in which the circuit applies them. `second` is `None`
for a field $Z_i$. The coupling matrix is symmetrised, and entries below the sparsity
threshold are left out, as in `knm_to_hamiltonian`. Another shape and values that are
not real or not finite raise `ValueError`.

### `compile_xy_trotter`

```python
qc = compile_xy_trotter(
    K: np.ndarray,        # (n, n) coupling matrix
    omega: np.ndarray,    # (n,) frequencies
    t: float = 0.1,       # evolution time
    reps: int = 1,        # number of time steps
    order: int = 1,       # order of the product formula (1 or 2)
    *,
    prepare: bool = True, # start with Ry(omega_i mod 2π) on every qubit
) -> QuantumCircuit
```

With `prepare=False` the circuit is the evolution alone. A negative time gives the
inverse evolution of the second-order formula.

### `depth_comparison`

```python
result = depth_comparison(
    K: np.ndarray,
    omega: np.ndarray,
    t: float = 0.1,
    reps: int = 5,
    order: int = 1,
) -> dict
```

Compares the compiled circuit with Qiskit's synthesis of the same product formula.
Both circuits hold the same terms, have no prepared state and are transpiled with the
same settings into `cx`, `rz`, `rx` and `ry`.

```python
{
    "generic_depth": int,       # depth of Qiskit's PauliEvolutionGate circuit
    "optimised_depth": int,     # depth of the compiled circuit
    "reduction_pct": float,     # negative when the compiled circuit is deeper
    "generic_cx_count": int,
    "optimised_cx_count": int,
}
```

---

## Measured Example

Four oscillators with $K_{ij} = 0.45\,e^{-0.3|i-j|}$, frequencies from 0.8 to 1.2,
$t = 0.1$, five steps, all-to-all connectivity and Qiskit 2.6.3 at optimisation level 2:

| Order | Depth, Qiskit synthesis | Depth, this compiler | CNOTs, Qiskit synthesis | CNOTs, this compiler |
|-------|------------------------|----------------------|-------------------------|----------------------|
| 1 | 148 | 70 | 60 | 60 |
| 2 | 189 | 151 | 122 | 102 |

The numbers belong to this problem and this Qiskit version. `depth_comparison` measures
any other problem. On nearest-neighbour chains of 4 to 8 oscillators the two are almost
equal: median depth 102 against 103 and the same CNOTs in the
[readiness record](campaigns/phase3_native_decomposition_readiness_2026-12-27.md).

---

## Tutorial

### Basic Compilation

```python
import numpy as np
from scpn_quantum_control.phase.xy_compiler import (
    compile_xy_trotter, depth_comparison
)

n = 4
K = 0.45 * np.exp(-0.3 * np.abs(np.subtract.outer(range(n), range(n))))
np.fill_diagonal(K, 0.0)
omega = np.linspace(0.8, 1.2, n)

# First-order formula
qc1 = compile_xy_trotter(K, omega, t=0.1, reps=5, order=1)
print(f"Order 1 — Depth: {qc1.depth()}, Gates: {qc1.size()}")

# Second-order formula: smaller error, deeper circuit
qc2 = compile_xy_trotter(K, omega, t=0.1, reps=5, order=2)
print(f"Order 2 — Depth: {qc2.depth()}, Gates: {qc2.size()}")
```

### Steps for a Target Error

```python
from scpn_quantum_control.phase.trotter_error import (
    edge_product_error_bound, edge_product_steps
)

steps = edge_product_steps(K, omega, epsilon=1e-3, t_total=1.0, order=2)
qc = compile_xy_trotter(K, omega, t=1.0, reps=steps, order=2)
print(steps, edge_product_error_bound(K, omega, t=1.0, reps=steps, order=2))
```

### Depth Comparison with Qiskit's Synthesis

```python
cmp = depth_comparison(K, omega, t=0.1, reps=5)
print(f"Qiskit synthesis depth: {cmp['generic_depth']}")
print(f"Compiled depth: {cmp['optimised_depth']}")
print(f"Reduction: {cmp['reduction_pct']:.0f}%")
```

### Export

```python
from qiskit import qasm3

qc = compile_xy_trotter(K, omega, t=0.1, reps=3)
print(f"QASM length: {len(qasm3.dumps(qc))} characters")
```

`hardware.circuit_export` builds its own circuit from `K` and `omega` with Qiskit's
synthesis and does not use this compiler.

---

## References

1. Suzuki, M. "General theory of fractal path integrals."
   *J. Math. Phys.* **32**, 400 (1991).
2. Childs, A. M. et al. "Theory of Trotter error with commutator scaling."
   *Phys. Rev. X* **11**, 011020 (2021).

---

## See Also

- [Multi-Platform Export](multi_platform.md) — export Kuramoto-XY circuits to QASM/Quil/Cirq
- [Error Mitigation](error_mitigation.md) — ZNE/DDD on compiled circuits
- [Backend Selector](backend_selector.md) — auto-select compilation or simulation

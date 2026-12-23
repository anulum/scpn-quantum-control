# Tensor Network Methods

Two modules for tensor-network-based simulation of the Kuramoto-XY system:

1. **MPS/DMRG/TEBD** (`phase/mps_evolution.py`) — ground state and time
   evolution via quimb
2. **Contraction optimiser** (`phase/contraction_optimiser.py`) — optimal
   einsum paths via cotengra

Compressed states can extend beyond dense diagonalisation limits when their
bond growth and declared memory components remain admitted. A qubit count alone
does not qualify their accuracy, storage advantage or execution cost.

**Caveat:** Both modules require optional dependencies (`quimb`, `cotengra`).
Install the tensor runtime with `pip install scpn-quantum-control[tensor]`.

The N=30-40 TN/MPS baseline design is tracked in
[`TN/MPS Baseline Design`](tn_mps_baseline_design.md) and regenerated with
`scpn-bench s2-tn-mps-baseline-design`. It is a CPU-first plan, not a measured
N=40 tensor-network benchmark.

---

## Part 1: MPS Evolution

`scpn_quantum_control.phase.mps_evolution`

### Theory

#### Matrix Product States

An MPS represents an $n$-qubit state as a chain of tensors:

$$|\psi\rangle = \sum_{s_1 \ldots s_n} A^{s_1} A^{s_2} \cdots A^{s_n} |s_1 \ldots s_n\rangle$$

where each $A^{s_i}$ is a matrix of dimension $\chi \times \chi$ ($\chi$ =
bond dimension). Memory scales as $O(n \chi^2 d)$ instead of $O(d^n)$
for exact states.

MPS is efficient for states with bounded entanglement (area-law states).
Ground states of 1D gapped Hamiltonians satisfy this. Highly entangled
states (e.g., volume-law after long time evolution) require large $\chi$.

#### DMRG

Density Matrix Renormalisation Group searches variationally by optimizing MPS
tensors site-by-site. Energy convergence and bond refinement are diagnostics;
they do not guarantee the global ground state or its fidelity.

#### TEBD

Time-Evolving Block Decimation propagates $|\psi(t)\rangle = e^{-iHt}|\psi(0)\rangle$
by Trotterising the evolution into nearest-neighbour gates and applying them
to the MPS, truncating the bond dimension after each gate.

### Limitations

- **Hamiltonian convention:** `SpinHam1D(S=1/2)` uses spin operators
  $S_\alpha=\sigma_\alpha/2$. This MPS owner therefore evolves
  $-\sum K_{ij}(S^x_iS^x_j+S^y_iS^y_j)-\sum\omega_iS^z_i$;
  its Pauli-basis pair and on-site coefficients are $K_{ij}/4$ and
  $\omega_i/2$. A same-input comparison to a Pauli-normalised XY route is
  a different estimand. Match the Hamiltonian and initial-state preparation
  explicitly before treating a cross-method result as parity evidence.
  By default, `tebd_evolution` derives each initial product-state rotation
  from `omega[i]`, so rescaling `omega` to match on-site coefficients changes
  that default preparation. Pass a normalized `initial_state` vector to set
  preparation independently for a bounded comparison. The dense input must
  fit the active allocation budget and its chosen bond dimension and cutoff
  must represent it without truncation; a rank-two Bell state refuses at
  bond dimension one.
- **Nearest-neighbour only:** quimb's `SpinHam1D` supports NN couplings.
  Direct DMRG/TEBD calls reject longer-range terms from $K_{nm}$ unless
  `allow_long_range_truncation=True` is passed. Truncated runs report
  `coupling_scope="nearest_neighbour_truncated"` and
  `omitted_coupling_l1` so they cannot be mistaken for full-K simulations.
- **Bond dimension:** Higher $\chi$ → more accurate but slower. Typical
  values: $\chi = 32$–128 for ground states, $\chi = 64$–256 for dynamics.
- **Entanglement growth:** TEBD accuracy degrades at long times as
  entanglement grows beyond what the bond dimension can capture.

### API Reference

```python
from scpn_quantum_control.phase.mps_evolution import (
    is_quimb_available,
    dmrg_ground_state,
    tebd_evolution,
    export_mps_state,
)
```

#### `dmrg_ground_state`

```python
result = dmrg_ground_state(
    K: np.ndarray,          # (n, n) coupling matrix
    omega: np.ndarray,      # (n,) natural frequencies
    bond_dim: int = 64,     # maximum bond dimension
    cutoff: float = 1e-10,  # SVD truncation cutoff
    max_sweeps: int = 20,   # DMRG sweep limit
    allow_long_range_truncation: bool = False,
    *,
    max_memory_bytes: int | None = None,  # can only lower active policy
) -> dict
```

**Returns:**

```python
{
    "energy": float,         # ground state energy
    "mps": quimb.MatrixProductState,  # ground state MPS
    "converged": bool,       # True if energy converged
    "bond_dims": list[int],  # bond dimensions along the chain
    "diagnostics": MPSRunDiagnostics,  # compressed observations and admission
}
```

#### `tebd_evolution`

```python
result = tebd_evolution(
    K: np.ndarray,
    omega: np.ndarray,
    t_max: float = 1.0,     # total evolution time
    dt: float = 0.05,       # Trotter step size
    bond_dim: int = 64,     # maximum bond dimension
    cutoff: float = 1e-10,  # SVD truncation
    order: int = 2,         # Trotter order (2 or 4)
    allow_long_range_truncation: bool = False,
    *,
    initial_state: np.ndarray | None = None,  # normalized dense pure state
    max_memory_bytes: int | None = None,
) -> dict
```

**Returns:**

```python
{
    "times": np.ndarray,          # time points
    "R": np.ndarray,              # order parameter R(t)
    "bond_dims_final": list[int], # bond dimensions at final time
    "mps_final": quimb.MatrixProductState,  # final MPS
    "diagnostics": MPSRunDiagnostics,      # bonds, local losses and observables
}
```

#### `is_quimb_available`

```python
is_quimb_available() -> bool
```

Returns `True` if quimb is installed.

#### Approximation and export admission

`result["diagnostics"].to_dict()` records the actual runtime version, cutoff,
time step/order, contraction strategy and requested-time observations. Each
observation retains actual bond dimensions, tensor bytes, norm and normalized
local Pauli-Z values. TEBD sums squared local discarded singular-value norms;
this quantity is **not a global state, observable or fidelity error bound**.
The Trotter estimate remains separate. DMRG explicitly reports unavailable
discarded weights where its solver does not supply them.

The local reports come from Quimb's own truncated SVD, reached through a
registered split method, because Quimb's gate application does not forward a
report requested in the TEBD split options. The event count is the number of
splits that reported, truncating or not. Order two uses Quimb's second-order
step. Order four composes five of those steps with the Suzuki weights
`p, p, 1 - 4p, p, p`, `p = 1 / (4 - 4**(1/3))`; the fourth-order step of Quimb
1.13.0, which the `tensor` extra admits, converges at second order on the
four-site reference of the test suite. The step of Quimb 1.16.0 converges at
fourth order there, with the same errors as this composition. The order-four
Trotter figure is the same heuristic Quimb uses, the mean local Hamiltonian
norm times the fifth power of the step, summed over the steps. A two-site DMRG problem is one two-site block, so it runs right
sweeps only; the recorded strategy names this.

The byte ceiling admits declared tensor copies, local SVD buffers, model inputs
and observation records. It is a component model, not a reservation or a total
RSS guarantee. An insufficient ceiling refuses before solver construction.
Explicit dense preparation must also fit the remaining ceiling. Dense result
export is never automatic: call `export_mps_state(mps, max_memory_bytes=...)`
to request and admit its two dense buffers separately.

The required runtime tests compare product and Bell preparations, increasing
bond caps, entanglement growth and timestep refinement against independent
small-system references and a matched actual Aer MPS candidate. Exact small
states can require more tensor storage than dense amplitudes; a low cap can
save storage while losing accuracy. This is not a universal speed comparison.
See the [diagnostic API](differentiable_api.md#tensor-network-approximation-diagnostics).

### Tutorial

```python
import numpy as np
from scpn_quantum_control.phase.mps_evolution import (
    dmrg_ground_state, tebd_evolution, is_quimb_available
)

if not is_quimb_available():
    raise ImportError("Install quimb: pip install quimb")

n = 16
K = 0.45 * np.exp(-0.3 * np.abs(np.subtract.outer(range(n), range(n))))
np.fill_diagonal(K, 0.0)
omega = np.linspace(0.8, 1.2, n)

# Ground state
gs = dmrg_ground_state(
    K, omega, bond_dim=64, max_sweeps=20,
    allow_long_range_truncation=True, max_memory_bytes=64 * 1024**2,
)
print(f"DMRG energy: {gs['energy']:.6f}")
print(f"Converged: {gs['converged']}")
print(f"Bond dimensions: {gs['bond_dims']}")

# Time evolution
dyn = tebd_evolution(
    K, omega, t_max=2.0, dt=0.05, bond_dim=64, order=2,
    allow_long_range_truncation=True, max_memory_bytes=64 * 1024**2,
)
print(f"R(0) = {dyn['R'][0]:.3f}")
print(f"R(T) = {dyn['R'][-1]:.3f}")
print(dyn["diagnostics"].to_dict())
```

This example explicitly runs the nearest-neighbour truncation of the supplied
long-range matrix; the returned omitted coupling mass identifies that model
change. The chosen 64 MiB is a caller ceiling, not an observed host allowance.

### Bond Dimension Selection

| System | Recommended $\chi$ | Memory per MPS |
|--------|:-------------------:|:--------------:|
| $n \leq 16$ ground state | 32–64 | < 1 MB |
| $n = 32$ ground state | 64–128 | ~10 MB |
| $n = 64$ ground state | 128–256 | ~100 MB |
| Short-time dynamics ($t < 1$) | 64–128 | ~10 MB |
| Long-time dynamics ($t > 5$) | 256+ | ~1 GB |

---

## Part 2: Contraction Optimiser

`scpn_quantum_control.phase.contraction_optimiser`

### Theory

Tensor contraction order affects computational cost dramatically.
For a chain of matrix multiplications $A \cdot B \cdot C$, the parenthesisation
matters: $(AB)C$ vs $A(BC)$ can differ by orders of magnitude in flops.

`cotengra` (Gray & Kourtis, 2021) finds near-optimal contraction paths
for arbitrary tensor networks using hyper-optimisation over graph partitioning
algorithms.

This module provides a drop-in `np.einsum` replacement that uses cotengra
when available, with numpy fallback.

### API Reference

```python
from scpn_quantum_control.phase.contraction_optimiser import (
    is_cotengra_available,
    optimal_contraction_path,
    contract,
    benchmark_contraction,
)
```

#### `contract`

```python
result = contract(
    subscripts: str,        # einsum subscripts, e.g. "ij,jk->ik"
    *operands: np.ndarray,  # input tensors
    optimiser: str = "auto",  # "auto", "greedy", "optimal"
) -> np.ndarray
```

Drop-in replacement for `np.einsum`. Uses cotengra path optimisation
when available.

#### `optimal_contraction_path`

```python
path, info = optimal_contraction_path(
    subscripts: str,
    *operands: np.ndarray,
    optimiser: str = "auto",
) -> tuple[list[tuple[int, ...]], dict]
```

Returns the contraction path and metadata (flops, memory estimates)
without performing the contraction.

#### `benchmark_contraction`

```python
result = benchmark_contraction(
    subscripts: str,
    *operands: np.ndarray,
    n_repeats: int = 10,
) -> dict
```

**Returns:**

```python
{
    "naive_ms": float,       # wall time with default path (ms)
    "optimised_ms": float,   # wall time with cotengra path (ms)
    "speedup": float,        # naive / optimised
}
```

### Example

```python
import numpy as np
from scpn_quantum_control.phase.contraction_optimiser import (
    contract, benchmark_contraction, is_cotengra_available
)

print(f"cotengra available: {is_cotengra_available()}")

# Simple matrix chain
A = np.random.randn(100, 200)
B = np.random.randn(200, 300)
C = np.random.randn(300, 50)

# Drop-in replacement for np.einsum
result = contract("ij,jk,kl->il", A, B, C)
print(f"Result shape: {result.shape}")  # (100, 50)

# Benchmark
bench = benchmark_contraction("ij,jk,kl->il", A, B, C, n_repeats=20)
print(f"Naive: {bench['naive_ms']:.1f} ms")
print(f"Optimised: {bench['optimised_ms']:.1f} ms")
print(f"Speedup: {bench['speedup']:.1f}×")
```

---

## Comparison

| Feature | This module (quimb) | quimb standalone | ITensor | TeNPy |
|---------|---------------------|------------------|---------|-------|
| DMRG | Yes | Yes | Yes | Yes |
| TEBD | Yes | Yes | Yes | Yes |
| 2D PEPS | No | Yes | Yes | No |
| Hamiltonian | Kuramoto-XY (built-in) | Any | Any | Any |
| Language | Python | Python | Julia/C++ | Python |
| cotengra | Yes (via contraction_optimiser) | Yes | No | No |

Our modules wrap quimb with Kuramoto-XY-specific Hamiltonian construction
and order parameter extraction. They are not a quimb replacement.

---

## References

1. White, S. R. "Density matrix formulation for quantum renormalization
   groups." *PRL* **69**, 2863 (1992). (DMRG)
2. Vidal, G. "Efficient simulation of one-dimensional quantum many-body
   systems." *PRL* **93**, 040502 (2004). (TEBD)
3. Gray, J. & Kourtis, S. "Hyper-optimized tensor network contraction."
   *Quantum* **5**, 410 (2021). (cotengra)
4. Gray, J. "quimb: A Python library for quantum information and many-body
   calculations." *JOSS* **3**, 819 (2018).

---

## See Also

- [Sparse Hamiltonian](sparse.md) — sparse ED for intermediate system sizes
- [Symmetry Sectors](symmetry.md) — reduce Hilbert space before MPS
- [Neural Quantum States](neural_quantum_states.md) — alternative variational ansatz

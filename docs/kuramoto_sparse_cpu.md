<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2027 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2027 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->
<!-- SCPN Quantum Control — Sparse Kuramoto CPU path -->

# Sparse Kuramoto CPU Path

`oscillatools` exposes an explicit sparse CPU route for large classical
Kuramoto networks:

- `SparseKuramotoCoupling`
- `sparse_coupling_from_scipy`
- `sparse_coupling_from_edges`
- `ring_sparse_coupling`
- `sparse_networked_kuramoto_force`
- `sparse_kuramoto_euler_trajectory`
- `sparse_kuramoto_rk4_trajectory`

The dense `networked_kuramoto_force` and dense Euler/RK4 routes remain unchanged.
They are still the small dense-matrix correctness and multi-language dispatch
surfaces. The sparse route accepts SciPy sparse coupling matrices or canonical
COO edge records and evaluates
`F_i = sum_j K_ij sin(theta_j - theta_i)` over stored edges only.

## Duplicates, storage and placement

- **Duplicate entries:** `sparse_coupling_from_edges(n, row, col, weight,
  duplicates="sum")` and `sparse_coupling_from_scipy(matrix, duplicates="sum")`
  add repeated `(row, col)` entries. With `duplicates="refuse"` they raise
  instead. Diagonal and zero entries are dropped, and edges are sorted by
  `(row, col)`.
- **Storage:** `coupling.storage_report()` measures the stored row, column and
  weight arrays. Their total is linear in the number of edges, and the bytes a
  dense `N x N` matrix would need are reported but never allocated. A
  200,000-node ring stores 24 bytes per edge on 64-bit platforms. Its force
  evaluation peaks well below `12 * 8 * (N + E)` bytes and roughly doubles when
  `N` doubles.
- **Placement:** `sparse_kuramoto_execution_report()` states that the kernels run
  on the CPU in float64 through NumPy. Its `gpu_status` is `not_implemented`
  whatever devices the host has, so this path never stands in for GPU
  evidence or a GPU performance claim.

## Coupling that decays with distance, without a matrix

`K_jk = strength · exp(−rate · |j − k|)` is dense, so that neither a matrix nor an edge list fits for many oscillators. Two numbers
describe it, together with single entries that have a value of their own:

```python
import numpy as np

from oscillatools import DecayingKuramotoCoupling, decaying_kuramoto_dopri, decaying_kuramoto_rk4

count = 1_000_000
rng = np.random.default_rng(1)
theta0, omega = rng.uniform(-np.pi, np.pi, count), rng.normal(size=count)
coupling = DecayingKuramotoCoupling(
    count,
    strength=0.45,
    rate=0.3,
    row=np.array([0, 1]),
    col=np.array([1, 0]),
    weight=np.array([0.302, 0.302]),
)

run = decaying_kuramoto_rk4(theta0, omega, coupling, dt=0.01, n_steps=100, record_every=100)
run.order_parameter[-1], run.phases[-1]
free = decaying_kuramoto_dopri(theta0, omega, coupling, t_end=1.0, rtol=1e-6, atol=1e-8)
```

- `rate=0` couples all oscillators equally.
- One force takes work and memory in proportion to the number of oscillators. `decaying_kuramoto_force` returns it alone.
- A fixed-step run keeps every `record_every`-th state, an adaptive run the first and the last one. Both keep the order parameter at
  each record or accepted step.
- The Rust engine serves the calls when it is installed, and a NumPy and SciPy floor otherwise; `run.tier` names it.
- Forces agree with the sum over all pairs to rounding. The rounding grows with the reach `1 / rate` and at most with the number of
  oscillators.
- `to_dense()` returns the matrix for comparisons with small systems. Gradients need the matrix and `kuramoto_rk4_vjp`.

Measured on 1 January 2027 on one core of a desktop workstation that was busy with other work, Rust engine:

| N | Force | One RK4 step | Adaptive run to t = 1 |
|---:|---:|---:|---:|
| 10,000 | 0.41 ms | 4.6 ms | 0.06 s |
| 100,000 | 8.5 ms | 33 ms | 0.60 s |
| 1,000,000 | 55 ms | 282 ms | 4.4 s |

The run with a million oscillators took 133 MB of memory above the start of the process. The matrix alone would take 8 TB.

## Example

```python
import numpy as np
from scipy import sparse

from oscillatools import (
    sparse_coupling_from_scipy,
    sparse_kuramoto_rk4_trajectory,
    sparse_networked_kuramoto_force,
)

theta0 = np.linspace(0.0, 2.0 * np.pi, 100_000, endpoint=False)
omega = np.zeros(theta0.shape[0])
coupling = sparse.diags(
    diagonals=[0.05, 0.05],
    offsets=[-1, 1],
    shape=(theta0.shape[0], theta0.shape[0]),
    format="csr",
)
sparse_coupling = sparse_coupling_from_scipy(coupling)

force = sparse_networked_kuramoto_force(theta0, sparse_coupling)
trajectory = sparse_kuramoto_rk4_trajectory(theta0, omega, sparse_coupling, dt=0.01, n_steps=4)
```

## Evidence

The committed scaling artifact is
`docs/benchmarks/sparse_kuramoto_cpu.json`, generated with:

```bash
python scripts/bench_sparse_kuramoto_cpu.py --samples 3 --n-steps 1 --sizes 1000 10000 100000 1000000
```

Measured on 2026-07-09 with Python 3.12.13, NumPy 2.2.6, and SciPy 1.15.3:

| N | Stored edges | Force median | Euler median | RK4 median |
|---:|---:|---:|---:|---:|
| 1,000 | 2,000 | 0.040 ms | 0.063 ms | 0.214 ms |
| 10,000 | 20,000 | 0.262 ms | 1.023 ms | 2.140 ms |
| 100,000 | 200,000 | 14.236 ms | 15.552 ms | 49.873 ms |
| 1,000,000 | 2,000,000 | 81.760 ms | 141.238 ms | 566.206 ms |

This is sparse classical CPU scaling evidence for ring-network Kuramoto force
and fixed-step integrators. It is not quantum hardware evidence and not a broad
performance claim.

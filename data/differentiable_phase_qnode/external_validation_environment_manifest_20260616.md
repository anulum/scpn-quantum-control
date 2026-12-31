<!--
SPDX-License-Identifier: AGPL-3.0-or-later
Commercial license available
© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
ORCID: 0009-0009-3560-0851
Contact: www.anulum.li | protoscience@anulum.li
SCPN Quantum Control — Differentiable external-validation environment lock
-->

# Differentiable External-Validation Environment Lock

- Artefact ID: `differentiable-external-validation-environment-manifest-20260616`
- Classification: `functional_non_isolated`
- Python: `3.12.16`
- Platform: `Linux-7.0.0-44-generic-x86_64-with-glibc2.39`
- Claim boundary: Exact environment lockfile manifest for reviewer reproduction only; it does not promote performance, provider, QPU, GPU, hardware, or isolated_affinity benchmark claims.

| Lockfile | Role | SHA-256 | Pinned packages |
|---|---|---|---|
| `pyproject.toml` | Package metadata and bounded dependency ranges | `1273f428458a597aa9244e34562443137e4ceaca4fd2558f4301e59e6a0cca3c` | 0 |
| `requirements.txt` | Runtime dependency lock input | `ecb467d86f08dfc4aa3790de0f7d797462a04e755fd35d7fe275e0a1c2ebfb94` | 11 |
| `requirements-dev.txt` | Developer verification dependency lock input | `84d32a5a10fad7eccee582680750f5e64c2e90db3aa98d06221a6467d0dacc2d` | 35 |
| `requirements-ci-cross-platform-smoke.txt` | Cross-platform smoke CI lockfile | `4bffb9e21ed32257fec19bef37b67b19bb02834fab81f5f2aa410fbcc3b8dd78` | 17 |
| `requirements-ci-py312-linux.txt` | Python 3.12 Linux CI lockfile | `63198d3384ea0e23ee5fd67d87947a5d721c9ce10eed6d0541a89bafa239029f` | 162 |
| `requirements-ci-py313-linux.txt` | Python 3.13 Linux CI lockfile | `9a5e6788eef45d8de8ebc4d6edc0ef24d8cfcb3d857cad1e4e3715b72f60d646` | 162 |
| `requirements-ci-py315-linux.txt` | Python 3.15 Linux CI lockfile | `27efabe857bfd519df168b31dc5427f58c68c3153e9a6043e4ad0943eb27e6ac` | 162 |
| `data/differentiable_phase_qnode/local_benchmark_20260616T0955Z/framework_overlay_freeze.txt` | CPU framework overlay freeze used for JAX, PyTorch, TensorFlow, and PennyLane rows | `11a15a483d2f8f602b8d052dc1cf0824d37a86a47853a66b1cda1ed93caa56c6` | 54 |
| `data/differentiable_phase_qnode/local_benchmark_20260616T0955Z/enzyme_py39_freeze.txt` | Python 3.9 Enzyme/JAX runner freeze used for installed-toolchain hard-gap evidence | `2770738675e8ac3fbf3edd5f8b004a3c0d2621fd3324b77aa3a238437b947d32` | 10 |

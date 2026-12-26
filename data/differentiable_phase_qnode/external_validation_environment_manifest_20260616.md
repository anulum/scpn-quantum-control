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
| `pyproject.toml` | Package metadata and bounded dependency ranges | `cb3b42b0d43a95b45d0197a700d57e9df00c9a73996cea3c9848e93fa2e3a58b` | 0 |
| `requirements.txt` | Runtime dependency lock input | `9e5430a8f83db5b207cdedd7c81bfe62d433d1138d0bdd81012340f8ac6e2a9e` | 11 |
| `requirements-dev.txt` | Developer verification dependency lock input | `e5655bf55df5cb37efab21f2fe17e9669bc71f3cd60c82a195abe622b51e231d` | 35 |
| `requirements-ci-cross-platform-smoke.txt` | Cross-platform smoke CI lockfile | `4bffb9e21ed32257fec19bef37b67b19bb02834fab81f5f2aa410fbcc3b8dd78` | 17 |
| `requirements-ci-py312-linux.txt` | Python 3.12 Linux CI lockfile | `480d7e82c7ad3cc15400f3d46de90f2e40d34a15889312373f51d9cbf2f196b3` | 162 |
| `requirements-ci-py313-linux.txt` | Python 3.13 Linux CI lockfile | `3a2cbcc1f08d18ab17316f2fb29c6344ee1d740f540d99ab097bcffae9fc2165` | 162 |
| `requirements-ci-py315-linux.txt` | Python 3.15 Linux CI lockfile | `6dbbd4d318bf9e93adec53e064f5bfc22f66a59fe1ce9c3aedca8d052998e98b` | 162 |
| `data/differentiable_phase_qnode/local_benchmark_20260616T0955Z/framework_overlay_freeze.txt` | CPU framework overlay freeze used for JAX, PyTorch, TensorFlow, and PennyLane rows | `11a15a483d2f8f602b8d052dc1cf0824d37a86a47853a66b1cda1ed93caa56c6` | 54 |
| `data/differentiable_phase_qnode/local_benchmark_20260616T0955Z/enzyme_py39_freeze.txt` | Python 3.9 Enzyme/JAX runner freeze used for installed-toolchain hard-gap evidence | `2770738675e8ac3fbf3edd5f8b004a3c0d2621fd3324b77aa3a238437b947d32` | 10 |

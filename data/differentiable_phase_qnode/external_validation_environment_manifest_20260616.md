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
- Platform: `Linux-7.0.0-42-generic-x86_64-with-glibc2.39`
- Claim boundary: Exact environment lockfile manifest for reviewer reproduction only; it does not promote performance, provider, QPU, GPU, hardware, or isolated_affinity benchmark claims.

| Lockfile | Role | SHA-256 | Pinned packages |
|---|---|---|---|
| `pyproject.toml` | Package metadata and bounded dependency ranges | `586bdcde4ece52596067cf9587da3b21cdfc09e1258ce760b1397609cb661e20` | 0 |
| `requirements.txt` | Runtime dependency lock input | `ebf8fed298a3c59d7d1123c9e1f9d561ba16f6e3790d06344f5f3dd74977a7fe` | 11 |
| `requirements-dev.txt` | Developer verification dependency lock input | `f414178ef1af87c2e5490ac5bafe35af11eaf88bb3a627e06d3efeaef70dc76b` | 33 |
| `requirements-ci-cross-platform-smoke.txt` | Cross-platform smoke CI lockfile | `ec995d031989afe891bb9b4ef15312ee083231012697b90366028a27708a9d5a` | 17 |
| `requirements-ci-py312-linux.txt` | Python 3.12 Linux CI lockfile | `adc883d23756ec9e3295b9a0f0c175e148ed97ab5add54607a2cc86972f70183` | 157 |
| `requirements-ci-py313-linux.txt` | Python 3.13 Linux CI lockfile | `0f5e160e4516035f420b18bc0eef890dea055c3edf4a36dbee478db05d8cceb9` | 157 |
| `requirements-ci-py315-linux.txt` | Python 3.15 Linux CI lockfile | `ee22210abef1c9131b6fda49723aeaf724fbfd3e8bedd35adc0a8a1009620b49` | 157 |
| `data/differentiable_phase_qnode/local_benchmark_20260616T0955Z/framework_overlay_freeze.txt` | CPU framework overlay freeze used for JAX, PyTorch, TensorFlow, and PennyLane rows | `11a15a483d2f8f602b8d052dc1cf0824d37a86a47853a66b1cda1ed93caa56c6` | 54 |
| `data/differentiable_phase_qnode/local_benchmark_20260616T0955Z/enzyme_py39_freeze.txt` | Python 3.9 Enzyme/JAX runner freeze used for installed-toolchain hard-gap evidence | `2770738675e8ac3fbf3edd5f8b004a3c0d2621fd3324b77aa3a238437b947d32` | 10 |

<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2026 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->
<!-- SCPN Quantum Control — native decomposition readiness manifest -->

# Phase 3 Native Decomposition Readiness

Date: 2026-12-27

## Decision

- Readiness decision: `blocked_no_resource_gain_vs_current_xy`
- Ready for optional hardware: `False`
- Hardware submission: `False`
- QPU minutes spent: `0.0`

## Artefacts

- JSON summary: `data/phase3_native_decomposition/native_decomposition_readiness_2026-12-27.json`
- Transpile rows: `data/phase3_native_decomposition/native_decomposition_transpile_rows_2026-12-27.csv`
- Equivalence rows: `data/phase3_native_decomposition/native_decomposition_equivalence_rows_2026-12-27.csv`

## Reproduction

```bash
./.venv-linux/bin/python scripts/generate_native_decomposition_readiness.py
```

## Boundary

This readiness package is an offline compiler/equivalence gate. It is
not hardware evidence and does not authorise QPU submission.

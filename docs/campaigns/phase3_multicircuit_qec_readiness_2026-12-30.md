<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2026 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->
<!-- SCPN Quantum Control — multi-circuit QEC readiness manifest -->

# Phase 3 Multi-Circuit QEC Readiness

Date: 2026-12-30

## Decision

- Readiness decision: `blocked_physics_aware_decoder_did_not_beat_baselines`
- Ready for optional hardware: `False`
- Hardware submission: `False`
- QPU minutes spent: `0.0`
- Max encoded depth: `38`
- Max encoded qubits: `68`

## Artefacts

- JSON summary: `data/phase3_multicircuit_qec/qec_readiness_2026-12-30.json`
- Decoder rows: `data/phase3_multicircuit_qec/qec_decoder_rows_2026-12-30.csv`
- Resource rows: `data/phase3_multicircuit_qec/qec_resource_rows_2026-12-30.csv`

## Correction

The record of 2026-05-07 counted some harmless Z residuals as logical
failures and some logical failures as harmless. The decoder tested a Z residual
at the seams that belong to X residuals. The sampled errors, the seeds and the
decoder's corrections are the same here; only that decision differs. The earlier
files stay as they were published:

- `data/phase3_multicircuit_qec/qec_readiness_2026-05-07.json`
- `data/phase3_multicircuit_qec/qec_decoder_rows_2026-05-07.csv`
- `data/phase3_multicircuit_qec/qec_resource_rows_2026-05-07.csv`

## Reproduction

```bash
python scripts/generate_multicircuit_qec_readiness.py
```

## Boundary

This readiness package is an offline distance-3 surface-code
logical-metric gate. It is not hardware evidence, not a
fault-tolerance claim, and does not authorise QPU submission.

# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Studio QEC-readiness bundle quality gates
"""Build strict documentation, typing, execution, and coverage gates."""

from __future__ import annotations

from os import devnull

from tools.quality_coverage_paths import quality_coverage_file

Gate = tuple[str, list[str]]
STUDIO_QEC_READINESS_BUNDLE_SOURCE = "src/scpn_quantum_control/studio/qec_readiness_bundle.py"
STUDIO_QEC_INSTRUMENT_SOURCE = (
    "src/scpn_quantum_control/studio/qec_resource_instrument_artifact.py"
)
STUDIO_QEC_READINESS_BUNDLE_COVERAGE_COHORT = [
    "tests/test_studio_qec_readiness_bundle.py",
    "tests/test_studio_qec_resource_instrument_artifact.py",
]
STUDIO_QEC_READINESS_BUNDLE_COVERAGE_INCLUDE = (
    "--include=*/studio/qec_readiness_bundle.py,*/studio/qec_resource_instrument_artifact.py"
)
STUDIO_QEC_READINESS_BUNDLE_TYPING_RATCHET = [
    STUDIO_QEC_READINESS_BUNDLE_SOURCE,
    STUDIO_QEC_INSTRUMENT_SOURCE,
    *STUDIO_QEC_READINESS_BUNDLE_COVERAGE_COHORT,
    "tools/studio_qec_readiness_bundle_quality_gates.py",
    "tests/test_studio_qec_readiness_bundle_quality_gate.py",
]
STUDIO_QEC_READINESS_BUNDLE_DOCSTRING_RATCHET = [
    *STUDIO_QEC_READINESS_BUNDLE_TYPING_RATCHET,
]
STUDIO_QEC_READINESS_BUNDLE_COVERAGE_DATA_FILE = quality_coverage_file(
    "scpn-qc-studio-qec-readiness-bundle-quality.coverage"
)


def build_static_quality_gates(python: str) -> list[Gate]:
    """Build strict typing and complete NumPy-docstring gates."""
    return [
        (
            "mypy-strict-studio-qec-readiness-bundle-quality",
            [
                python,
                "-m",
                "mypy",
                "--strict",
                "--explicit-package-bases",
                *STUDIO_QEC_READINESS_BUNDLE_TYPING_RATCHET,
            ],
        ),
        (
            "ruff D Studio QEC-readiness bundle quality ratchet",
            [
                python,
                "-m",
                "ruff",
                "check",
                "--isolated",
                "--preview",
                "--select",
                "D,D413,D417,D420",
                "--config",
                'lint.pydocstyle.convention = "numpy"',
                *STUDIO_QEC_READINESS_BUNDLE_DOCSTRING_RATCHET,
            ],
        ),
    ]


def build_coverage_gates(python: str) -> list[Gate]:
    """Build public entrypoint execution and exact source-coverage gates."""
    return [
        (
            "Studio QEC-readiness bundle focused coverage",
            [
                python,
                "-m",
                "coverage",
                "run",
                "--rcfile=tools/child_process.coveragerc",
                f"--data-file={STUDIO_QEC_READINESS_BUNDLE_COVERAGE_DATA_FILE}",
                "--branch",
                "-m",
                "pytest",
                "-q",
                *STUDIO_QEC_READINESS_BUNDLE_COVERAGE_COHORT,
            ],
        ),
        (
            "Studio QEC-readiness bundle exact coverage threshold",
            [
                python,
                "-m",
                "coverage",
                "report",
                f"--rcfile={devnull}",
                f"--data-file={STUDIO_QEC_READINESS_BUNDLE_COVERAGE_DATA_FILE}",
                "--precision=2",
                "--fail-under=100",
                STUDIO_QEC_READINESS_BUNDLE_COVERAGE_INCLUDE,
            ],
        ),
    ]


__all__ = [
    "STUDIO_QEC_READINESS_BUNDLE_COVERAGE_COHORT",
    "STUDIO_QEC_READINESS_BUNDLE_COVERAGE_DATA_FILE",
    "STUDIO_QEC_READINESS_BUNDLE_DOCSTRING_RATCHET",
    "STUDIO_QEC_READINESS_BUNDLE_SOURCE",
    "STUDIO_QEC_READINESS_BUNDLE_TYPING_RATCHET",
    "build_coverage_gates",
    "build_static_quality_gates",
]

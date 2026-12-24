# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Studio readout-mitigation bundle quality gates
"""Build strict documentation, typing, execution, and coverage gates."""

from __future__ import annotations

from os import devnull

from tools.quality_coverage_paths import quality_coverage_file

Gate = tuple[str, list[str]]
STUDIO_READOUT_MITIGATION_BUNDLE_SOURCE = (
    "src/scpn_quantum_control/studio/readout_mitigation_bundle.py"
)
STUDIO_MITIGATION_INSTRUMENT_SOURCE = (
    "src/scpn_quantum_control/studio/mitigation_instrument_artifact.py"
)
EVIDENCE_COMPARISON_SOURCE = "src/scpn_quantum_control/evidence_comparison.py"
STUDIO_COMMITTED_DATA_SOURCE = "src/scpn_quantum_control/studio/committed_data.py"
STUDIO_PULSE_INSTRUMENT_SOURCE = "src/scpn_quantum_control/studio/pulse_instrument_artifact.py"
STUDIO_SENSING_INSTRUMENT_SOURCE = "src/scpn_quantum_control/studio/sensing_instrument_artifact.py"
STUDIO_CONTROL_INSTRUMENT_SOURCE = (
    "src/scpn_quantum_control/studio/control_proposal_instrument_artifact.py"
)
STUDIO_LEARNING_INSTRUMENT_SOURCE = (
    "src/scpn_quantum_control/studio/learning_instrument_artifact.py"
)
STUDIO_LEARNING_TEMPLATES_SOURCE = (
    "src/scpn_quantum_control/studio/learning_instrument_templates.py"
)
STUDIO_TOPOLOGY_INSTRUMENT_SOURCE = (
    "src/scpn_quantum_control/studio/topology_instrument_artifact.py"
)
STUDIO_TOPOLOGY_TEMPLATES_SOURCE = (
    "src/scpn_quantum_control/studio/topology_instrument_templates.py"
)
STUDIO_ATTESTATION_INSTRUMENT_SOURCE = "tools/studio_attestation_instrument.py"
STUDIO_BENCHMARK_DATABANK_SOURCE = "tools/studio_benchmark_databank.py"
STUDIO_READOUT_MITIGATION_BUNDLE_COVERAGE_COHORT = [
    "tests/test_studio_readout_mitigation_bundle.py",
    "tests/test_studio_mitigation_instrument_artifact.py",
    "tests/test_studio_committed_data.py",
    "tests/test_evidence_comparison.py",
    "tests/test_studio_pulse_instrument_artifact.py",
    "tests/test_studio_sensing_instrument_artifact.py",
    "tests/test_studio_control_proposal_instrument_artifact.py",
    "tests/test_studio_learning_instrument_artifact.py",
    "tests/test_studio_topology_instrument_artifact.py",
    "tests/test_studio_attestation_instrument.py",
    "tests/test_studio_benchmark_databank.py",
]
STUDIO_READOUT_MITIGATION_BUNDLE_COVERAGE_INCLUDE = (
    "--include=*/studio/readout_mitigation_bundle.py,"
    "*/studio/mitigation_instrument_artifact.py,*/studio/committed_data.py,"
    "*/scpn_quantum_control/evidence_comparison.py,"
    "*/studio/pulse_instrument_artifact.py,*/studio/sensing_instrument_artifact.py,"
    "*/studio/control_proposal_instrument_artifact.py,"
    "*/studio/learning_instrument_artifact.py,*/studio/learning_instrument_templates.py,"
    "*/studio/topology_instrument_artifact.py,*/studio/topology_instrument_templates.py,"
    "*/tools/studio_attestation_instrument.py,*/tools/studio_benchmark_databank.py"
)
STUDIO_READOUT_MITIGATION_BUNDLE_TYPING_RATCHET = [
    STUDIO_READOUT_MITIGATION_BUNDLE_SOURCE,
    STUDIO_MITIGATION_INSTRUMENT_SOURCE,
    STUDIO_COMMITTED_DATA_SOURCE,
    EVIDENCE_COMPARISON_SOURCE,
    STUDIO_PULSE_INSTRUMENT_SOURCE,
    STUDIO_SENSING_INSTRUMENT_SOURCE,
    STUDIO_CONTROL_INSTRUMENT_SOURCE,
    STUDIO_LEARNING_INSTRUMENT_SOURCE,
    STUDIO_LEARNING_TEMPLATES_SOURCE,
    STUDIO_TOPOLOGY_INSTRUMENT_SOURCE,
    STUDIO_TOPOLOGY_TEMPLATES_SOURCE,
    STUDIO_ATTESTATION_INSTRUMENT_SOURCE,
    STUDIO_BENCHMARK_DATABANK_SOURCE,
    *STUDIO_READOUT_MITIGATION_BUNDLE_COVERAGE_COHORT,
    "tools/studio_readout_mitigation_bundle_quality_gates.py",
    "tests/test_studio_readout_mitigation_bundle_quality_gate.py",
]
STUDIO_READOUT_MITIGATION_BUNDLE_DOCSTRING_RATCHET = [
    *STUDIO_READOUT_MITIGATION_BUNDLE_TYPING_RATCHET,
]
STUDIO_READOUT_MITIGATION_BUNDLE_COVERAGE_DATA_FILE = quality_coverage_file(
    "scpn-qc-studio-readout-mitigation-bundle-quality.coverage"
)


def build_static_quality_gates(python: str) -> list[Gate]:
    """Build strict typing and complete NumPy-docstring gates."""
    return [
        (
            "mypy-strict-studio-readout-mitigation-bundle-quality",
            [
                python,
                "-m",
                "mypy",
                "--strict",
                "--explicit-package-bases",
                *STUDIO_READOUT_MITIGATION_BUNDLE_TYPING_RATCHET,
            ],
        ),
        (
            "ruff D Studio readout-mitigation bundle quality ratchet",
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
                *STUDIO_READOUT_MITIGATION_BUNDLE_DOCSTRING_RATCHET,
            ],
        ),
    ]


def build_coverage_gates(python: str) -> list[Gate]:
    """Build public entrypoint execution and exact source-coverage gates."""
    return [
        (
            "Studio readout-mitigation bundle focused coverage",
            [
                python,
                "-m",
                "coverage",
                "run",
                "--rcfile=tools/child_process.coveragerc",
                f"--data-file={STUDIO_READOUT_MITIGATION_BUNDLE_COVERAGE_DATA_FILE}",
                "--branch",
                "-m",
                "pytest",
                "-q",
                *STUDIO_READOUT_MITIGATION_BUNDLE_COVERAGE_COHORT,
            ],
        ),
        (
            "Studio readout-mitigation bundle exact coverage threshold",
            [
                python,
                "-m",
                "coverage",
                "report",
                f"--rcfile={devnull}",
                f"--data-file={STUDIO_READOUT_MITIGATION_BUNDLE_COVERAGE_DATA_FILE}",
                "--precision=2",
                "--fail-under=100",
                STUDIO_READOUT_MITIGATION_BUNDLE_COVERAGE_INCLUDE,
            ],
        ),
    ]


__all__ = [
    "EVIDENCE_COMPARISON_SOURCE",
    "STUDIO_COMMITTED_DATA_SOURCE",
    "STUDIO_MITIGATION_INSTRUMENT_SOURCE",
    "STUDIO_PULSE_INSTRUMENT_SOURCE",
    "STUDIO_SENSING_INSTRUMENT_SOURCE",
    "STUDIO_CONTROL_INSTRUMENT_SOURCE",
    "STUDIO_LEARNING_INSTRUMENT_SOURCE",
    "STUDIO_LEARNING_TEMPLATES_SOURCE",
    "STUDIO_TOPOLOGY_INSTRUMENT_SOURCE",
    "STUDIO_TOPOLOGY_TEMPLATES_SOURCE",
    "STUDIO_READOUT_MITIGATION_BUNDLE_COVERAGE_COHORT",
    "STUDIO_READOUT_MITIGATION_BUNDLE_COVERAGE_DATA_FILE",
    "STUDIO_READOUT_MITIGATION_BUNDLE_COVERAGE_INCLUDE",
    "STUDIO_READOUT_MITIGATION_BUNDLE_DOCSTRING_RATCHET",
    "STUDIO_READOUT_MITIGATION_BUNDLE_SOURCE",
    "STUDIO_READOUT_MITIGATION_BUNDLE_TYPING_RATCHET",
    "build_coverage_gates",
    "build_static_quality_gates",
]

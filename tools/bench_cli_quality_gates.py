# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — benchmark CLI quality-gate specification
"""Build strict documentation, typing, and exact coverage gates."""

from __future__ import annotations

from os import devnull

from tools.quality_coverage_paths import quality_coverage_file

Gate = tuple[str, list[str]]

BENCH_CLI_QUALITY_RATCHET = [
    "src/scpn_quantum_control/bench_cli.py",
    "src/scpn_quantum_control/benchmarks/s3_design_protocol.py",
    "tests/test_bench_cli.py",
    "tests/test_bench_cli_branches.py",
    "tests/test_execution_surface_policy.py",
    "tests/test_s3_design_protocol.py",
    "tests/test_s3_design_protocol_guards.py",
    "tools/bench_cli_quality_gates.py",
    "tests/test_bench_cli_quality_gate.py",
]
"""Ordered strict-typing cohort."""

BENCH_CLI_DOCSTRING_RATCHET = [
    "src/scpn_quantum_control/bench_cli.py",
    "src/scpn_quantum_control/benchmarks/s3_design_protocol.py",
    "tests/test_bench_cli_branches.py",
    "tests/test_s3_design_protocol.py",
    "tests/test_s3_design_protocol_guards.py",
    "tools/bench_cli_quality_gates.py",
    "tests/test_bench_cli_quality_gate.py",
]
"""Ordered NumPy-docstring cohort without inherited test-file debt."""

BENCH_CLI_COVERAGE_COHORT = [
    "tests/test_bench_cli.py",
    "tests/test_bench_cli_branches.py",
    "tests/test_execution_surface_policy.py",
    "tests/test_s3_design_protocol.py",
    "tests/test_s3_design_protocol_guards.py",
]
"""Tests that own exact benchmark CLI coverage."""

BENCH_CLI_COVERAGE_DATA_FILE = quality_coverage_file("scpn-qc-bench-cli-quality.coverage")
"""Isolated coverage database for the benchmark CLI owner."""

BENCH_CLI_COVERAGE_INCLUDE = "*/bench_cli.py,*/benchmarks/s3_design_protocol.py"
"""Benchmark CLI and routed S3 protocol sources enforced at exact coverage."""


def build_static_quality_gates(python: str) -> list[Gate]:
    """Build strict typing and NumPy-docstring gates."""
    return [
        (
            "mypy-strict-bench-cli-quality",
            [
                python,
                "-m",
                "mypy",
                "--strict",
                "--explicit-package-bases",
                *BENCH_CLI_QUALITY_RATCHET,
            ],
        ),
        (
            "ruff D bench-cli quality ratchet",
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
                "lint.explicit-preview-rules = true",
                "--config",
                'lint.pydocstyle.convention = "numpy"',
                *BENCH_CLI_DOCSTRING_RATCHET,
            ],
        ),
    ]


def build_coverage_gates(python: str) -> list[Gate]:
    """Build focused execution and exact source-only coverage gates."""
    return [
        (
            "bench-cli focused coverage",
            [
                python,
                "-m",
                "coverage",
                "run",
                "--rcfile=tools/child_process.coveragerc",
                f"--data-file={BENCH_CLI_COVERAGE_DATA_FILE}",
                "--branch",
                "-m",
                "pytest",
                "-q",
                *BENCH_CLI_COVERAGE_COHORT,
            ],
        ),
        (
            "bench-cli exact coverage threshold",
            [
                python,
                "-m",
                "coverage",
                "report",
                f"--rcfile={devnull}",
                f"--data-file={BENCH_CLI_COVERAGE_DATA_FILE}",
                "--precision=2",
                "--fail-under=100",
                f"--include={BENCH_CLI_COVERAGE_INCLUDE}",
            ],
        ),
    ]


__all__ = [
    "BENCH_CLI_COVERAGE_COHORT",
    "BENCH_CLI_COVERAGE_DATA_FILE",
    "BENCH_CLI_COVERAGE_INCLUDE",
    "BENCH_CLI_DOCSTRING_RATCHET",
    "BENCH_CLI_QUALITY_RATCHET",
    "build_coverage_gates",
    "build_static_quality_gates",
]

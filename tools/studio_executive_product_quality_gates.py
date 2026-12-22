# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — Studio-executive quality-gate specification
"""Build strict documentation, typing, and exact coverage gates."""

from __future__ import annotations

from os import devnull
from pathlib import Path
from tempfile import gettempdir
from time import time_ns

from tools.quality_coverage_paths import quality_coverage_file

Gate = tuple[str, list[str]]
STUDIO_EXECUTIVE_PRODUCT_QUALITY_RATCHET = [
    "src/scpn_quantum_control/studio_executive_product.py",
    "src/scpn_quantum_control/studio/manifest.py",
    "src/scpn_quantum_control/studio/federation.py",
    "src/scpn_quantum_control/studio/verbs.py",
    "src/scpn_quantum_control/studio/executive_cli.py",
    "tests/test_studio_executive_product.py",
    "tests/test_studio_manifest.py",
    "tests/test_studio_executive_cli.py",
    "tools/studio_executive_product_quality_gates.py",
    "tests/test_studio_executive_product_quality_gate.py",
]
"""Ordered strict-typing and NumPy-docstring cohort."""
STUDIO_EXECUTIVE_PRODUCT_COVERAGE_COHORT = [
    "tests/test_studio_executive_product.py",
    "tests/test_studio_manifest.py",
    "tests/test_studio_executive_cli.py",
]
"""Tests that own exact Studio-executive product coverage."""
STUDIO_EXECUTIVE_PRODUCT_COVERAGE_DATA_FILE = quality_coverage_file(
    "scpn-qc-studio-executive-product-quality.coverage"
)
"""Isolated coverage database for the Studio-executive product owner."""


def build_static_quality_gates(python: str) -> list[Gate]:
    """Build strict typing and NumPy-docstring gates."""
    return [
        (
            "mypy-strict-studio-executive-product-quality",
            [
                python,
                "-m",
                "mypy",
                "--strict",
                "--explicit-package-bases",
                *STUDIO_EXECUTIVE_PRODUCT_QUALITY_RATCHET,
            ],
        ),
        (
            "ruff D studio-executive-product quality ratchet",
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
                *STUDIO_EXECUTIVE_PRODUCT_QUALITY_RATCHET,
            ],
        ),
    ]


def build_coverage_gates(python: str) -> list[Gate]:
    """Build focused execution and exact source-only coverage gates."""
    return [
        (
            "studio-executive-product focused coverage",
            [
                python,
                "-m",
                "coverage",
                "run",
                "--rcfile=tools/child_process.coveragerc",
                f"--data-file={STUDIO_EXECUTIVE_PRODUCT_COVERAGE_DATA_FILE}",
                "--branch",
                "-m",
                "pytest",
                "-q",
                *STUDIO_EXECUTIVE_PRODUCT_COVERAGE_COHORT,
            ],
        ),
        (
            "studio-executive-product exact coverage threshold",
            [
                python,
                "-m",
                "coverage",
                "report",
                f"--rcfile={devnull}",
                f"--data-file={STUDIO_EXECUTIVE_PRODUCT_COVERAGE_DATA_FILE}",
                "--precision=2",
                "--fail-under=100",
                "--include=*/studio_executive_product.py,*/studio/manifest.py,*/studio/federation.py,*/studio/verbs.py,*/studio/executive_cli.py",
            ],
        ),
    ]


def build_program_authoring_quality_gates(python: str) -> list[Gate]:
    """Build the additive native program-source owner gates for Studio CI.

    Parameters
    ----------
    python
        Existing locked interpreter selected by the caller.

    Returns
    -------
    list
        Strict typing, native documentation and exact branch-coverage commands.

    """
    production = [
        "src/scpn_quantum_control/studio/program_authoring.py",
        "src/scpn_quantum_control/studio/program_authoring_contracts.py",
        "src/scpn_quantum_control/studio/executive_compile.py",
        "src/scpn_quantum_control/studio/compiler_trace.py",
        "src/scpn_quantum_control/studio/request_values.py",
    ]
    tests = [
        "tests/test_studio_program_authoring.py",
        "tests/test_studio_executive_compile.py",
        "tests/test_studio_compiler_trace.py",
        "tests/test_studio_request_values.py",
    ]
    owners = [
        *production,
        *tests,
        "tools/studio_program_authoring_browser.py",
        "tools/tests/test_studio_program_authoring_browser.py",
        "tools/studio_compiler_trace_browser.py",
        "tools/tests/test_studio_compiler_trace_browser.py",
        "tools/studio_executive_product_quality_gates.py",
    ]
    data_file = quality_coverage_file("scpn-qc-studio-program-authoring.coverage")
    return [
        (
            "studio-program-authoring-strict",
            [python, "-m", "mypy", "--strict", "--explicit-package-bases", *owners],
        ),
        (
            "studio-program-authoring-native-docs",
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
                *owners,
            ],
        ),
        (
            "studio-program-authoring-native-coverage",
            [
                python,
                "-m",
                "coverage",
                "run",
                f"--rcfile={devnull}",
                f"--data-file={data_file}",
                "--branch",
                "-m",
                "pytest",
                "-q",
                *tests,
            ],
        ),
        (
            "studio-program-authoring-native-exact",
            [
                python,
                "-m",
                "coverage",
                "report",
                f"--rcfile={devnull}",
                f"--data-file={data_file}",
                "--precision=2",
                "--show-missing",
                "--fail-under=100",
                "--include=*/studio/program_authoring.py,*/studio/program_authoring_contracts.py,*/studio/executive_compile.py,*/studio/compiler_trace.py,*/studio/request_values.py",
            ],
        ),
    ]


def build_backend_profiles_quality_gates(python: str) -> list[Gate]:
    """Build native profile, export and browser boundary gates for Studio CI.

    Parameters
    ----------
    python
        Existing locked interpreter selected by the caller.

    Returns
    -------
    list
        Strict types, native docs and exact public adapter/export coverage.

    """
    production = [
        "src/scpn_quantum_control/hardware/backend_profiles.py",
        "src/scpn_quantum_control/hardware/provider_capability_discovery.py",
        "tools/export_backend_profiles.py",
    ]
    tests = ["tests/test_backend_profiles.py", "tests/test_provider_route_catalogue.py"]
    owners = [
        *production,
        "tests/test_backend_profiles.py",
        "tools/studio_backend_profiles_browser.py",
        "tools/tests/test_studio_backend_profiles_browser.py",
        "tools/studio_executive_product_quality_gates.py",
        "tests/test_studio_executive_product_quality_gate.py",
    ]
    data_file = quality_coverage_file("scpn-qc-studio-backend-profiles.coverage")
    return [
        (
            "studio-backend-profiles-strict",
            [python, "-m", "mypy", "--strict", "--explicit-package-bases", *owners],
        ),
        (
            "studio-backend-profiles-native-docs",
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
                *owners,
            ],
        ),
        (
            "studio-backend-profiles-native-coverage",
            [
                python,
                "-m",
                "coverage",
                "run",
                "--rcfile=tools/child_process.coveragerc",
                f"--data-file={data_file}",
                "--branch",
                "-m",
                "pytest",
                "-q",
                *tests,
            ],
        ),
        (
            "studio-backend-profiles-native-exact",
            [
                python,
                "-m",
                "coverage",
                "report",
                f"--rcfile={devnull}",
                f"--data-file={data_file}",
                "--precision=2",
                "--show-missing",
                "--fail-under=100",
                "--include=*/hardware/backend_profiles.py,*/hardware/provider_capability_discovery.py,*/tools/export_backend_profiles.py",
            ],
        ),
    ]


def build_operator_policy_quality_gates(python: str) -> list[Gate]:
    """Build full native policy provenance gates within the existing Studio job.

    Parameters
    ----------
    python
        Existing locked interpreter; caller-configured temporary storage owns output.

    Returns
    -------
    list
        Native strict types, complete documentation and exact statement/branch gates.
        Browser runtime coverage is produced by the shared real-browser journey.

    """
    production = [
        "src/scpn_quantum_control/hardware/operator_policy_contracts.py",
        "src/scpn_quantum_control/hardware/operator_policy.py",
        "src/scpn_quantum_control/studio_workspace/operator_policy.py",
        "tools/export_operator_policy_decisions.py",
    ]
    tests = [
        "tests/test_operator_policy_contracts.py",
        "tests/test_operator_policy_decisions.py",
        "tests/test_workspace_operator_policy.py",
        "tests/test_export_operator_policy_decisions.py",
    ]
    owners = [
        *production,
        *tests,
        "tools/studio_operator_policy_browser.py",
        "tools/tests/test_studio_operator_policy_browser.py",
        "tools/studio_executive_product_quality_gates.py",
        "tests/test_studio_executive_product_quality_gate.py",
    ]
    data_file = str(Path(gettempdir()) / "scpn-qc-studio-operator-policy.coverage")
    include = ",".join(
        "*/" + path.removeprefix("src/scpn_quantum_control/") for path in production
    )
    return [
        (
            "studio-operator-policy-strict",
            [
                python,
                "-m",
                "mypy",
                "--strict",
                "--explicit-package-bases",
                *owners,
            ],
        ),
        (
            "studio-operator-policy-native-docs",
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
                *owners,
            ],
        ),
        (
            "studio-operator-policy-native-coverage",
            [
                python,
                "-m",
                "coverage",
                "run",
                "--rcfile=tools/child_process.coveragerc",
                f"--data-file={data_file}",
                "--branch",
                f"--include={include}",
                "-m",
                "pytest",
                "-q",
                *tests,
            ],
        ),
        (
            "studio-operator-policy-native-exact",
            [
                python,
                "-m",
                "coverage",
                "report",
                f"--rcfile={devnull}",
                f"--data-file={data_file}",
                "--precision=2",
                "--show-missing",
                "--fail-under=100",
                f"--include={include}",
            ],
        ),
    ]


def build_operator_dossier_quality_gates(python: str) -> list[Gate]:
    """Build full native dossier provenance gates within the existing Studio job.

    Parameters
    ----------
    python
        Existing locked interpreter; caller-configured temporary storage owns output.

    Returns
    -------
    list
        Native strict types, complete documentation and exact statement/branch gates.
        Browser runtime coverage is produced by the shared real-browser journey.

    """
    production = [
        "src/scpn_quantum_control/studio/executive_execute.py",
        "src/scpn_quantum_control/studio/operator_review_dossier.py",
        "src/scpn_quantum_control/studio/operator_review_script.py",
        "tools/export_operator_review_dossiers.py",
    ]
    tests = [
        "tests/test_studio_executive_execute.py",
        "tests/test_operator_review_dossier.py",
        "tests/test_operator_review_script.py",
        "tests/test_export_operator_review_dossiers.py",
    ]
    owners = [
        *production,
        *tests,
        "tools/studio_operator_dossier_browser.py",
        "tools/tests/test_studio_operator_dossier_browser.py",
        "tools/studio_executive_product_quality_gates.py",
        "tests/test_studio_executive_product_quality_gate.py",
    ]
    data_file = str(Path(gettempdir()) / "scpn-qc-studio-operator-dossier.coverage")
    include = ",".join(
        "*/" + path.removeprefix("src/scpn_quantum_control/") for path in production
    )
    return [
        (
            "studio-operator-dossier-strict",
            [
                python,
                "-m",
                "mypy",
                "--strict",
                "--explicit-package-bases",
                *owners,
            ],
        ),
        (
            "studio-operator-dossier-native-docs",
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
                *owners,
            ],
        ),
        (
            "studio-operator-dossier-native-coverage",
            [
                python,
                "-m",
                "coverage",
                "run",
                "--rcfile=tools/child_process.coveragerc",
                f"--data-file={data_file}",
                "--branch",
                f"--include={include}",
                "-m",
                "pytest",
                "-q",
                *tests,
            ],
        ),
        (
            "studio-operator-dossier-native-exact",
            [
                python,
                "-m",
                "coverage",
                "report",
                f"--rcfile={devnull}",
                f"--data-file={data_file}",
                "--precision=2",
                "--show-missing",
                "--fail-under=100",
                f"--include={include}",
            ],
        ),
    ]


def build_workflow_quality_gates(python: str) -> list[Gate]:
    """Build whole workflow native type, documentation and exact coverage gates.

    Parameters
    ----------
    python
        Existing locked interpreter; caller-owned temporary storage holds coverage.

    Returns
    -------
    list
        Original graph, sweep, journal, executive loop and CLI owner commands.

    """
    modules = ("contracts", "sweep", "journal", "execution", "cli")
    production = [f"src/scpn_quantum_control/studio/workflow_{name}.py" for name in modules]
    tests = [
        *[f"tests/test_studio_workflow_{name}.py" for name in modules],
        "tests/test_studio_workflow_runtime_identity.py",
    ]
    owners = [
        *production,
        *tests,
        "examples/studio_workflow.py",
        "tools/studio_workflow_browser.py",
        "tests/test_studio_workflow_browser.py",
        "tools/tests/test_studio_workflow_browser_runtime.py",
        "tools/studio_workspace_browser_coverage.py",
        "tools/tests/test_studio_workspace_browser_coverage.py",
        "tools/build_studio_wasm_bundle.py",
        "tests/test_build_studio_wasm_bundle.py",
    ]
    data_file = str(Path(gettempdir()) / f"scpn-qc-studio-workflow-{time_ns()}.coverage")
    config = "tools/studio_workflow.coveragerc"
    include = ",".join("*/studio/workflow_" + name + ".py" for name in modules)
    return [
        (
            "studio-workflow-strict",
            [python, "-m", "mypy", "--strict", "--explicit-package-bases", *owners],
        ),
        (
            "studio-workflow-native-docs",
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
                *owners,
            ],
        ),
        (
            "studio-workflow-native-coverage",
            [
                python,
                "-m",
                "coverage",
                "run",
                f"--rcfile={config}",
                f"--data-file={data_file}",
                "--branch",
                f"--include={include}",
                "-m",
                "pytest",
                "-q",
                *tests,
            ],
        ),
        (
            "studio-workflow-native-combine",
            [
                python,
                "-m",
                "coverage",
                "combine",
                "--keep",
                f"--rcfile={config}",
                f"--data-file={data_file}",
            ],
        ),
        (
            "studio-workflow-native-exact",
            [
                python,
                "-m",
                "coverage",
                "report",
                f"--rcfile={config}",
                f"--data-file={data_file}",
                "--precision=2",
                "--show-missing",
                "--fail-under=100",
                f"--include={include}",
            ],
        ),
    ]


def build_provider_observation_quality_gates(python: str) -> list[Gate]:
    """Build exact native job custody and read-only Studio observation gates.

    Parameters
    ----------
    python
        Existing locked interpreter; caller-owned temporary storage holds coverage.

    Returns
    -------
    list
        Strict source/test types and native documentation, genuine SDK recovery
        and export execution, and exact changed-owner statement/branch coverage.
        Built browser/WASM coverage belongs to the shared journey companion.

    """
    production = [
        "src/scpn_quantum_control/hardware/provider_job_lifecycle.py",
        "src/scpn_quantum_control/studio/provider_observations.py",
        "tools/export_provider_observations.py",
    ]
    tests = [
        "tests/test_provider_job_lifecycle.py",
        "tests/test_provider_job_recovery.py",
        "tests/test_studio_provider_observations.py",
        "tests/test_export_provider_observations.py",
    ]
    owners = [
        *production,
        *tests,
        "tools/studio_provider_observation_browser.py",
        "tools/tests/test_studio_provider_observation_browser.py",
        "tools/studio_executive_product_quality_gates.py",
        "tests/test_studio_executive_product_quality_gate.py",
    ]
    data_file = str(
        Path(gettempdir()) / f"scpn-qc-studio-provider-observation-{time_ns()}.coverage"
    )
    include = ",".join(
        "*/" + path.removeprefix("src/scpn_quantum_control/") for path in production
    )
    return [
        (
            "studio-provider-observation-strict",
            [python, "-m", "mypy", "--strict", "--explicit-package-bases", *owners],
        ),
        (
            "studio-provider-observation-native-docs",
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
                *owners,
            ],
        ),
        (
            "studio-provider-observation-native-coverage",
            [
                python,
                "-m",
                "coverage",
                "run",
                "--rcfile=tools/child_process.coveragerc",
                f"--data-file={data_file}",
                "--branch",
                f"--include={include}",
                "-m",
                "pytest",
                "-q",
                *tests,
            ],
        ),
        (
            "studio-provider-observation-native-exact",
            [
                python,
                "-m",
                "coverage",
                "report",
                f"--rcfile={devnull}",
                f"--data-file={data_file}",
                "--precision=2",
                "--show-missing",
                "--fail-under=100",
                f"--include={include}",
            ],
        ),
    ]


__all__ = [
    "STUDIO_EXECUTIVE_PRODUCT_COVERAGE_COHORT",
    "STUDIO_EXECUTIVE_PRODUCT_COVERAGE_DATA_FILE",
    "STUDIO_EXECUTIVE_PRODUCT_QUALITY_RATCHET",
    "build_coverage_gates",
    "build_static_quality_gates",
    "build_program_authoring_quality_gates",
    "build_backend_profiles_quality_gates",
    "build_operator_policy_quality_gates",
    "build_operator_dossier_quality_gates",
    "build_workflow_quality_gates",
    "build_provider_observation_quality_gates",
]

# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — MLIR enzyme execution runner module
# scpn-quantum-control -- real Enzyme/LLVM toolchain reverse-mode AD execution runner
"""Capture real Enzyme/LLVM reverse-mode AD execution evidence beyond scalar replay.

This runner drives the installed Enzyme/LLVM toolchain end to end rather than recording
metadata: for each battery case it emits a C source with an ``__enzyme_autodiff`` call,
lowers it to LLVM IR with ``clang``, applies the Enzyme differentiation pass with ``opt``
and the ``LLVMEnzyme`` plugin, links the differentiated IR back to a native executable
with ``clang``, runs it, and checks the toolchain-produced gradient against the analytic
reference. Scalar, vector and 2x2/3x3 matrix families are covered, so the captured
evidence demonstrates compiler-native AD beyond a scalar derivative probe.

When the toolchain is absent (for example in a minimal CI image) the runner fails closed:
every case is recorded as a ``hard_gap`` with setup instructions and
``toolchain_available`` is ``False``, so the evidence is gated rather than fabricated.
"""

from __future__ import annotations

import os
import re

# Subprocess is used only through _run_tool.
import subprocess
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np
from numpy.typing import NDArray

from .._child_process import find_executable

FloatArray = NDArray[np.float64]
_Command = tuple[str, ...]

ENZYME_TOOLCHAIN_AD_STATUSES = frozenset({"executed", "hard_gap"})

_ENZYME_EXECUTION_CLAIM_BOUNDARY = (
    "Bounded real Enzyme/LLVM reverse-mode AD execution: scalar, vector and 2x2/3x3 "
    "matrix C kernels differentiated by the installed Enzyme pass and run natively, with "
    "the toolchain gradient checked against the analytic reference within float64 "
    "tolerance; no Enzyme-JAX, arbitrary-program, provider, hardware or performance claim."
)

_ENZYME_SETUP_INSTRUCTIONS = (
    "Install LLVM 18 (clang, opt) and the Enzyme LLVMEnzyme-18 plugin; expose the plugin "
    "path via the SCPN_ENZYME_PLUGIN environment variable or under ~/.local/opt/enzyme-*/lib."
)


@dataclass(frozen=True)
class EnzymeToolchainADCase:
    """One real Enzyme/LLVM reverse-mode AD execution row."""

    case_id: str
    operation_family: str
    operand_dimension: int
    status: str
    gradient_error: float | None
    runtime_seconds: float | None
    failure_class: str | None
    claim_boundary: str

    def __post_init__(self) -> None:
        """Validate the execution-case evidence invariants."""
        if not self.case_id.strip():
            raise ValueError("case_id must be non-empty")
        if not self.operation_family.strip():
            raise ValueError("operation_family must be non-empty")
        if self.operand_dimension <= 0:
            raise ValueError("operand_dimension must be positive")
        if self.status not in ENZYME_TOOLCHAIN_AD_STATUSES:
            raise ValueError("status must be executed or hard_gap")
        if not self.claim_boundary.strip():
            raise ValueError("claim_boundary must be non-empty")
        if self.status == "executed":
            if self.failure_class is not None:
                raise ValueError("executed cases must not carry a failure_class")
            for name, value in (
                ("gradient_error", self.gradient_error),
                ("runtime_seconds", self.runtime_seconds),
            ):
                if value is None or value < 0.0 or not np.isfinite(value):
                    raise ValueError(f"executed cases require a finite non-negative {name}")
        else:
            if not self.failure_class or not self.failure_class.strip():
                raise ValueError("hard_gap cases require a failure_class")
            if self.gradient_error is not None or self.runtime_seconds is not None:
                raise ValueError("hard_gap cases must not carry execution metrics")

    def to_dict(self) -> dict[str, object]:
        """Return JSON-ready execution-case metadata."""
        return {
            "case_id": self.case_id,
            "operation_family": self.operation_family,
            "operand_dimension": self.operand_dimension,
            "status": self.status,
            "gradient_error": self.gradient_error,
            "runtime_seconds": self.runtime_seconds,
            "failure_class": self.failure_class,
            "claim_boundary": self.claim_boundary,
        }


@dataclass(frozen=True)
class EnzymeToolchainADExecutionEvidence:
    """Aggregate real Enzyme/LLVM reverse-mode AD execution evidence."""

    artifact_id: str
    toolchain_available: bool
    toolchain: Mapping[str, str]
    cases: tuple[EnzymeToolchainADCase, ...]
    beyond_scalar_executed: bool
    executed_operation_families: tuple[str, ...]
    max_gradient_error: float
    gradient_parity_tolerance: float
    claim_boundary: str

    def __post_init__(self) -> None:
        """Validate aggregate Enzyme execution evidence invariants."""
        if not self.artifact_id.strip():
            raise ValueError("artifact_id must be non-empty")
        if not self.cases:
            raise ValueError("evidence requires at least one case")
        if not self.claim_boundary.strip():
            raise ValueError("claim_boundary must be non-empty")
        if self.gradient_parity_tolerance < 0.0 or not np.isfinite(self.gradient_parity_tolerance):
            raise ValueError("gradient_parity_tolerance must be finite and non-negative")
        executed = tuple(case for case in self.cases if case.status == "executed")
        toolchain = dict(self.toolchain)
        if any(not key or not value for key, value in toolchain.items()):
            raise ValueError("toolchain metadata must map non-empty strings")
        if self.toolchain_available:
            if not executed:
                raise ValueError("available toolchain must execute at least one case")
        else:
            if executed:
                raise ValueError("unavailable toolchain cannot record executed cases")
        families = tuple(dict.fromkeys(case.operation_family for case in executed))
        if tuple(self.executed_operation_families) != families:
            raise ValueError("executed_operation_families must list executed families in order")
        beyond = any(case.operation_family != "scalar" for case in executed)
        if self.beyond_scalar_executed != beyond:
            raise ValueError("beyond_scalar_executed must reflect an executed non-scalar family")
        observed = max((case.gradient_error or 0.0) for case in executed) if executed else 0.0
        if not np.isclose(self.max_gradient_error, observed, rtol=0.0, atol=1e-18):
            raise ValueError("max_gradient_error must equal the worst executed gradient_error")
        if executed and observed > self.gradient_parity_tolerance:
            raise ValueError("executed gradient_error exceeds the declared parity tolerance")

    def to_dict(self) -> dict[str, object]:
        """Return JSON-ready aggregate Enzyme execution evidence."""
        return {
            "artifact_id": self.artifact_id,
            "toolchain_available": self.toolchain_available,
            "toolchain": dict(self.toolchain),
            "cases": [case.to_dict() for case in self.cases],
            "beyond_scalar_executed": self.beyond_scalar_executed,
            "executed_operation_families": list(self.executed_operation_families),
            "max_gradient_error": self.max_gradient_error,
            "gradient_parity_tolerance": self.gradient_parity_tolerance,
            "claim_boundary": self.claim_boundary,
        }


@dataclass(frozen=True)
class _EnzymeToolchain:
    """Resolved Enzyme/LLVM toolchain locations and versions."""

    clang: str
    opt: str
    plugin: str
    metadata: Mapping[str, str]


def _resolve_enzyme_plugin() -> str | None:
    """Return the LLVMEnzyme plugin path from the environment or a known prefix."""
    override = os.environ.get("SCPN_ENZYME_PLUGIN")
    if override:
        candidate = Path(override).expanduser()
        if candidate.is_absolute() and candidate.is_file():
            return str(candidate.resolve(strict=True))
        return None
    installed = Path.home().glob(".local/opt/enzyme-*/lib/LLVMEnzyme-*.so")
    newest = max((path for path in installed if path.is_file()), key=_version_order, default=None)
    return None if newest is None else str(newest.resolve(strict=True))


def _version_order(plugin: Path) -> tuple[list[int], str]:
    """Order plugins by the numbers of their release folder and LLVM version."""
    location = "/".join(plugin.parts[-3:])
    return [int(number) for number in re.findall(r"\d+", location)], location


def _run_tool(command: _Command, *, timeout_seconds: int) -> subprocess.CompletedProcess[str]:
    """Run a command that starts with an absolute path, without a shell, and capture its text."""
    return subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
        check=False,
        shell=False,
    )


def _probe_version(executable: str) -> str:
    """Return the first --version line for an executable, or 'unknown'."""
    try:
        completed = _run_tool((executable, "--version"), timeout_seconds=30)
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    line = completed.stdout.strip().splitlines()
    return line[0].strip() if line else "unknown"


def resolve_enzyme_toolchain() -> _EnzymeToolchain | None:
    """Resolve clang, opt and the Enzyme plugin, or return None when any is absent."""
    clang = find_executable("clang")
    opt = find_executable("opt")
    plugin = _resolve_enzyme_plugin()
    if not clang or not opt or not plugin:
        return None
    metadata = {
        "clang": _probe_version(clang),
        "opt": _probe_version(opt),
        "enzyme_plugin": Path(plugin).name,
    }
    return _EnzymeToolchain(clang=clang, opt=opt, plugin=plugin, metadata=metadata)


_C_PROGRAM_TEMPLATE = """#include <stdio.h>
__attribute__((noinline)) double scpn_kernel(const double* x, int n) {{
{body}
}}
extern double __enzyme_autodiff(void*, const double*, double*, int);
int main(void) {{
    double x[{n}] = {{{inputs}}};
    double g[{n}] = {{{zeros}}};
    __enzyme_autodiff((void*)scpn_kernel, x, g, {n});
    for (int i = 0; i < {n}; i++) printf("%.17g\\n", g[i]);
    return 0;
}}
"""


@dataclass(frozen=True)
class EnzymeKernel:
    """A scalar C function of a vector and its analytic gradient.

    Attributes
    ----------
    case_id
        Name of the evidence row.
    operation_family
        Family of the operation, such as ``scalar``, ``vector`` or ``matrix``.
    body
        C statements that return a ``double`` computed from ``const double* x``
        with ``int n`` values. They are compiled and run on this machine.
    inputs
        Values of ``x``.
    reference_gradient
        Function that returns the analytic gradient for ``inputs``.

    """

    case_id: str
    operation_family: str
    body: str
    inputs: FloatArray
    reference_gradient: Callable[[FloatArray], FloatArray]


def _battery() -> tuple[EnzymeKernel, ...]:
    """Return the scalar, vector and matrix Enzyme execution battery."""
    return (
        EnzymeKernel(
            "scalar_square",
            "scalar",
            "    return x[0] * x[0];",
            np.array([3.0]),
            lambda x: 2.0 * x,
        ),
        EnzymeKernel(
            "vector_sum_squares_4",
            "vector",
            "    double s = 0.0;\n    for (int i = 0; i < n; i++) s += x[i] * x[i];\n    return s;",
            np.array([1.0, 2.0, 3.0, 4.0]),
            lambda x: 2.0 * x,
        ),
        EnzymeKernel(
            "vector_weighted_sum_4",
            "vector",
            (
                "    static const double w[4] = {0.5, -1.0, 2.0, 3.0};\n"
                "    double s = 0.0;\n    for (int i = 0; i < n; i++) s += w[i] * x[i];\n"
                "    return s;"
            ),
            np.array([1.0, 1.0, 1.0, 1.0]),
            lambda x: np.array([0.5, -1.0, 2.0, 3.0]),
        ),
        EnzymeKernel(
            "matrix_trace_2x2",
            "matrix",
            "    return x[0] + x[3];",
            np.array([2.0, 1.0, 1.0, 3.0]),
            lambda x: np.array([1.0, 0.0, 0.0, 1.0]),
        ),
        EnzymeKernel(
            "matrix_frobenius_3x3",
            "matrix",
            "    double s = 0.0;\n    for (int i = 0; i < n; i++) s += x[i] * x[i];\n    return s;",
            np.arange(1.0, 10.0, dtype=np.float64),
            lambda x: 2.0 * x,
        ),
    )


def _enzyme_gap(case: EnzymeKernel, failure_class: str) -> EnzymeToolchainADCase:
    """Return the record of a case that did not produce a gradient."""
    return EnzymeToolchainADCase(
        case_id=case.case_id,
        operation_family=case.operation_family,
        operand_dimension=int(case.inputs.size),
        status="hard_gap",
        gradient_error=None,
        runtime_seconds=None,
        failure_class=failure_class,
        claim_boundary=_ENZYME_EXECUTION_CLAIM_BOUNDARY,
    )


def _enzyme_steps(base: Path, toolchain: _EnzymeToolchain) -> tuple[_Command, ...]:
    """Return the commands that turn ``kernel.c`` in a folder into ``kernel.exe``."""
    source, ir, ad = (str(base / name) for name in ("kernel.c", "kernel.ll", "kernel_ad.ll"))
    plugin = f"-load-pass-plugin={toolchain.plugin}"
    return (
        (toolchain.clang, "-S", "-emit-llvm", "-O2", source, "-o", ir),
        (toolchain.opt, plugin, "-passes=enzyme", ir, "-S", "-o", ad),
        (toolchain.clang, ad, "-o", str(base / "kernel.exe"), "-lm"),
    )


def _run_enzyme_case(case: EnzymeKernel, toolchain: _EnzymeToolchain) -> EnzymeToolchainADCase:
    """Compile, differentiate, link and run one case through the real toolchain."""
    dimension = int(case.inputs.size)
    inputs = ", ".join(f"{value:.17g}" for value in case.inputs.tolist())
    zeros = ", ".join("0.0" for _ in range(dimension))
    source = _C_PROGRAM_TEMPLATE.format(body=case.body, n=dimension, inputs=inputs, zeros=zeros)
    start = time.perf_counter()
    try:
        with tempfile.TemporaryDirectory(prefix="scpn-enzyme-") as work:
            base = Path(work)
            (base / "kernel.c").write_text(source, encoding="utf-8")
            for command in _enzyme_steps(base, toolchain):
                completed = _run_tool(command, timeout_seconds=120)
                if completed.returncode != 0:
                    stage = Path(command[0]).name
                    detail = completed.stderr.strip().splitlines()
                    reason = detail[-1] if detail else f"{stage} returned {completed.returncode}"
                    return _enzyme_gap(case, f"{stage}: {reason}"[:200])
            run = _run_tool((str(base / "kernel.exe"),), timeout_seconds=60)
            runtime_seconds = time.perf_counter() - start
            if run.returncode != 0:
                return _enzyme_gap(case, f"execution returned {run.returncode}")
            produced = np.array([float(token) for token in run.stdout.split()], dtype=np.float64)
    except (OSError, subprocess.TimeoutExpired, ValueError) as error:
        return _enzyme_gap(case, f"{type(error).__name__}: {str(error)[:160]}")
    reference = np.asarray(case.reference_gradient(case.inputs), dtype=np.float64)
    gradient_error = float(np.max(np.abs(produced - reference)))
    return EnzymeToolchainADCase(
        case_id=case.case_id,
        operation_family=case.operation_family,
        operand_dimension=dimension,
        status="executed",
        gradient_error=gradient_error,
        runtime_seconds=float(runtime_seconds),
        failure_class=None,
        claim_boundary=_ENZYME_EXECUTION_CLAIM_BOUNDARY,
    )


def run_enzyme_toolchain_execution_evidence(
    *,
    artifact_id: str = "enzyme-toolchain-ad-execution",
    gradient_parity_tolerance: float = 1e-9,
    kernels: Sequence[EnzymeKernel] | None = None,
) -> EnzymeToolchainADExecutionEvidence:
    """Capture real Enzyme/LLVM reverse-mode AD execution evidence beyond scalar replay.

    Resolves the installed Enzyme/LLVM toolchain and runs the scalar, vector and matrix
    battery through it. When the toolchain is absent every case is recorded as a gated
    hard gap with setup instructions instead of being fabricated.

    Parameters
    ----------
    artifact_id
        Name of the evidence.
    gradient_parity_tolerance
        Largest admitted absolute difference from the analytic gradient.
    kernels
        Functions to differentiate in place of the battery.

    Returns
    -------
    EnzymeToolchainADExecutionEvidence
        One row for each kernel. A kernel that a stage of the toolchain refuses
        is a hard gap that names the stage.

    Raises
    ------
    ValueError
        If there is no kernel, an available toolchain executed none, or a
        gradient differs from its reference by more than the tolerance.

    """
    battery = _battery() if kernels is None else tuple(kernels)
    toolchain = resolve_enzyme_toolchain()
    if toolchain is None:
        cases = tuple(
            EnzymeToolchainADCase(
                case_id=case.case_id,
                operation_family=case.operation_family,
                operand_dimension=int(case.inputs.size),
                status="hard_gap",
                gradient_error=None,
                runtime_seconds=None,
                failure_class="enzyme toolchain unavailable (clang, opt or LLVMEnzyme plugin missing)",
                claim_boundary=_ENZYME_EXECUTION_CLAIM_BOUNDARY,
            )
            for case in battery
        )
        return EnzymeToolchainADExecutionEvidence(
            artifact_id=artifact_id,
            toolchain_available=False,
            toolchain={"status": "unavailable", "setup": _ENZYME_SETUP_INSTRUCTIONS},
            cases=cases,
            beyond_scalar_executed=False,
            executed_operation_families=(),
            max_gradient_error=0.0,
            gradient_parity_tolerance=gradient_parity_tolerance,
            claim_boundary=_ENZYME_EXECUTION_CLAIM_BOUNDARY,
        )
    cases = tuple(_run_enzyme_case(case, toolchain) for case in battery)
    executed = tuple(case for case in cases if case.status == "executed")
    families = tuple(dict.fromkeys(case.operation_family for case in executed))
    max_gradient_error = (
        max((case.gradient_error or 0.0) for case in executed) if executed else 0.0
    )
    return EnzymeToolchainADExecutionEvidence(
        artifact_id=artifact_id,
        toolchain_available=True,
        toolchain=MappingProxyType(dict(toolchain.metadata)),
        cases=cases,
        beyond_scalar_executed=any(case.operation_family != "scalar" for case in executed),
        executed_operation_families=families,
        max_gradient_error=float(max_gradient_error),
        gradient_parity_tolerance=gradient_parity_tolerance,
        claim_boundary=_ENZYME_EXECUTION_CLAIM_BOUNDARY,
    )

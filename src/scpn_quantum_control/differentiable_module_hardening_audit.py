# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SCPN Quantum Control — differentiable module hardening audit.
"""Module coverage and diagnostic audit for differentiable-programming surfaces."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]

DIFFERENTIABLE_MODULE_PATTERNS = (
    "src/scpn_quantum_control/phase_qnn_*.py",
    "src/scpn_quantum_control/differentiable*.py",
    "src/scpn_quantum_control/diff.py",
    "src/scpn_quantum_control/program_ad*.py",
    "src/scpn_quantum_control/phase/differentiable*.py",
    "src/scpn_quantum_control/phase/*gradient*.py",
    "src/scpn_quantum_control/phase/*provider*.py",
    "src/scpn_quantum_control/phase/*qnode*.py",
    "src/scpn_quantum_control/phase/*bridge*.py",
    "src/scpn_quantum_control/phase/qiskit_runtime.py",
    "src/scpn_quantum_control/phase/tensorflow_compatibility.py",
    "src/scpn_quantum_control/phase/*compiler*.py",
    "src/scpn_quantum_control/phase/*maintenance*.py",
    "src/scpn_quantum_control/phase/*state*.py",
    "src/scpn_quantum_control/phase/*checkpoint*.py",
    "src/scpn_quantum_control/phase/*export*.py",
    "src/scpn_quantum_control/phase/*autograd*.py",
    "src/scpn_quantum_control/phase/*training_loop*.py",
    "src/scpn_quantum_control/whole_program*.py",
    "src/scpn_quantum_control/benchmarks/differentiable*.py",
)


@dataclass(frozen=True)
class DifferentiableModuleHardeningRecord:
    """Hardening evidence for one differentiable-programming module."""

    module_path: str
    test_paths: tuple[str, ...]
    diagnostic_surfaces: tuple[str, ...]

    def __post_init__(self) -> None:
        """Validate that every registry row contains concrete evidence paths."""
        if not self.module_path:
            raise ValueError("module_path must be non-empty")
        if not self.test_paths or any(not path for path in self.test_paths):
            raise ValueError("test_paths must contain non-empty entries")
        if not self.diagnostic_surfaces or any(
            not surface for surface in self.diagnostic_surfaces
        ):
            raise ValueError("diagnostic_surfaces must contain non-empty entries")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready module-hardening row."""
        return {
            "module_path": self.module_path,
            "test_paths": list(self.test_paths),
            "diagnostic_surfaces": list(self.diagnostic_surfaces),
        }


@dataclass(frozen=True)
class DifferentiableModuleHardeningAuditResult:
    """Audit result for the differentiable module hardening registry."""

    passed: bool
    records: tuple[DifferentiableModuleHardeningRecord, ...]
    discovered_module_paths: tuple[str, ...]
    missing_registry_paths: tuple[str, ...]
    stale_registry_paths: tuple[str, ...]
    missing_test_paths: tuple[str, ...]
    errors: tuple[str, ...]
    claim_boundary: str

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-ready audit evidence."""
        return {
            "passed": self.passed,
            "records": [record.to_dict() for record in self.records],
            "discovered_module_paths": list(self.discovered_module_paths),
            "missing_registry_paths": list(self.missing_registry_paths),
            "stale_registry_paths": list(self.stale_registry_paths),
            "missing_test_paths": list(self.missing_test_paths),
            "errors": list(self.errors),
            "claim_boundary": self.claim_boundary,
        }


def differentiable_module_hardening_registry() -> tuple[DifferentiableModuleHardeningRecord, ...]:
    """Return the registered differentiable module hardening evidence map."""
    return (
        _record(
            "src/scpn_quantum_control/differentiable_axis_compilation.py",
            ("tests/test_differentiable_axis_compilation.py",),
            ("eager axis-sorter liveness", "compiler admission", "replacement-sorter guards"),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_axis_operators.py",
            ("tests/test_differentiable_axis_operators.py",),
            ("supplied binary-axis operator application", "native inverse-permutation order"),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_backend_capabilities.py",
            (
                "tests/test_differentiable_backend_capabilities.py",
                "tests/test_differentiable_backend_capabilities_native.py",
            ),
            ("optional framework admission", "native backend operator requirements"),
        ),
        _record(
            "src/scpn_quantum_control/benchmarks/differentiable_catalyst_comparison.py",
            ("tests/test_differentiable_catalyst_comparison.py",),
            ("unsupported-provider-route hard gaps", "compiler-workflow status fail-closed rows"),
        ),
        _record(
            "src/scpn_quantum_control/benchmarks/differentiable_evidence.py",
            ("tests/test_differentiable_benchmark_evidence.py",),
            ("runner isolation classification", "accelerator fallback hard gaps"),
        ),
        _record(
            "src/scpn_quantum_control/benchmarks/differentiable_external_contracts.py",
            ("tests/test_differentiable_external_contracts.py",),
            ("comparison row validation", "artifact serialization"),
        ),
        _record(
            "src/scpn_quantum_control/benchmarks/differentiable_external_comparison.py",
            ("tests/test_differentiable_external_comparisons.py",),
            ("dependency-missing rows", "correctness-mismatch rows"),
        ),
        _record(
            "src/scpn_quantum_control/benchmarks/differentiable_hardening_gate.py",
            ("tests/test_differentiable_hardening_gate.py",),
            ("bucket-test rejection", "benchmark-classification smoke cases"),
        ),
        _record(
            "src/scpn_quantum_control/benchmarks/differentiable_optimizer_convergence.py",
            ("tests/test_differentiable_optimizer_convergence.py",),
            (
                "ground-state optimizer convergence rows",
                "non-isolated evidence-class fail-closed rows",
            ),
        ),
        _record(
            "src/scpn_quantum_control/benchmarks/differentiable_programming.py",
            ("tests/test_differentiable_programming_benchmarks.py",),
            ("claim-boundary benchmark rows", "external-reference hard gaps"),
        ),
        _record(
            "src/scpn_quantum_control/benchmarks/differentiable_programming_contracts.py",
            ("tests/test_differentiable_programming_contracts.py",),
            ("benchmark result validation", "gradient and error normalization"),
        ),
        _record(
            "src/scpn_quantum_control/benchmarks/differentiable_programming_quantum.py",
            ("tests/test_differentiable_programming_quantum.py",),
            ("quantum reference cases", "framework availability boundaries"),
        ),
        _record(
            "src/scpn_quantum_control/differentiable.py",
            ("tests/test_differentiable_package_exports.py",),
            ("facade export compatibility", "diagnostic-only finite differences"),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_tensor_admission.py",
            ("tests/test_differentiable_tensor_admission.py",),
            (
                "real parameter/scalar admission",
                "late numeric/error reads and short-circuit parity",
            ),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_tensor_construction.py",
            (
                "tests/test_differentiable_tensor_construction.py",
                "tests/test_differentiable_tensor_construction_native.py",
            ),
            ("real native tensor construction", "storage and autograd lifetime preservation"),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_tensor_materialization.py",
            (
                "tests/test_differentiable_tensor_materialization.py",
                "tests/test_differentiable_tensor_materialization_native.py",
            ),
            ("real native host materialization", "original aliases and live capability order"),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_batch_helpers.py",
            ("tests/test_differentiable_batch_helpers.py",),
            ("parameter-shift sample tensors", "batched tangent/cotangent validation"),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_tree_vectors.py",
            ("tests/test_differentiable_tree_vectors.py",),
            ("native parameter-tree packing", "explicit host numerical namespace"),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_vmap.py",
            ("tests/test_differentiable_vmap.py",),
            ("eager vectorization transform", "nested output stacking boundaries"),
        ),
        _record(
            "src/scpn_quantum_control/program_ad_elementwise_primitives.py",
            (
                "tests/test_program_ad_elementwise_registry.py",
                "tests/test_program_ad_binary_elementwise_registry.py",
                "tests/test_program_ad_runtime_registry_dispatch.py",
            ),
            ("elementwise direct rules", "elementwise registry dispatch boundaries"),
        ),
        _record(
            "src/scpn_quantum_control/program_ad_builtin_contracts.py",
            ("tests/test_program_ad_builtin_contracts.py",),
            ("cold public imports", "user transform preservation on public reload"),
        ),
        _record(
            "src/scpn_quantum_control/program_ad_array_indexing.py",
            ("tests/test_program_ad_array_indexing_registry.py",),
            ("static gather direct rules", "scatter-add VJP boundaries"),
        ),
        _record(
            "src/scpn_quantum_control/program_ad_shape_transforms.py",
            ("tests/test_program_ad_shape_transforms.py",),
            ("static shape direct rules", "shape-transform VJP boundaries"),
        ),
        _record(
            "src/scpn_quantum_control/program_ad_signal_primitives.py",
            ("tests/test_program_ad_signal_primitives.py",),
            ("static signal direct rules", "signal VJP window boundaries"),
        ),
        _record(
            "src/scpn_quantum_control/program_ad_cumulative_primitives.py",
            ("tests/test_program_ad_cumulative_primitives.py",),
            ("static cumulative direct rules", "axis-aware cumulative VJP boundaries"),
        ),
        _record(
            "src/scpn_quantum_control/program_ad_trapezoid_primitives.py",
            ("tests/test_program_ad_trapezoid.py",),
            ("static trapezoid direct rules", "static-grid trapezoid VJP boundaries"),
        ),
        _record(
            "src/scpn_quantum_control/program_ad_reduction_primitives.py",
            (
                "tests/test_program_ad_reduction_norms.py",
                "tests/test_program_ad_runtime_registry_dispatch.py",
            ),
            ("static reduction direct rules", "reduction registry dispatch boundaries"),
        ),
        _record(
            "src/scpn_quantum_control/program_ad_stack_block_assembly.py",
            ("tests/test_program_ad_stack_block_assembly.py",),
            ("static stack/block direct rules", "nested assembly VJP boundaries"),
        ),
        _record(
            "src/scpn_quantum_control/program_ad_broadcast_assembly.py",
            ("tests/test_program_ad_broadcast_assembly.py",),
            ("static broadcast direct rules", "broadcast VJP reduction boundaries"),
        ),
        _record(
            "src/scpn_quantum_control/program_ad_assembly_primitives.py",
            (
                "tests/test_program_ad_broadcast_assembly.py",
                "tests/test_program_ad_split_assembly.py",
                "tests/test_program_ad_stack_block_assembly.py",
                "tests/test_program_ad_static_array_assembly.py",
                "tests/test_program_ad_triangular_diagonal_assembly.py",
                "tests/test_program_ad_runtime_registry_dispatch.py",
            ),
            ("assembly registry dispatch boundaries", "static assembly contract rules"),
        ),
        _record(
            "src/scpn_quantum_control/program_ad_stencil_primitives.py",
            ("tests/test_program_ad_finite_difference_stencils.py",),
            ("static stencil direct rules", "gradient VJP boundary coefficients"),
        ),
        _record(
            "src/scpn_quantum_control/program_ad_interpolation_primitives.py",
            ("tests/test_program_ad_interpolation.py",),
            ("static interpolation direct rules", "piecewise VJP boundaries"),
        ),
        _record(
            "src/scpn_quantum_control/program_ad_linalg_primitives.py",
            (
                "tests/test_program_ad_linalg_core.py",
                "tests/test_program_ad_linalg_direct_rules.py",
                "tests/test_program_ad_linalg_matrix_ops.py",
                "tests/test_program_ad_linalg_registry.py",
                "tests/test_program_ad_linalg_spectral.py",
            ),
            ("static linalg direct rules", "linalg registry dispatch boundaries"),
        ),
        _record(
            "src/scpn_quantum_control/program_ad_linalg_memory.py",
            ("tests/test_program_ad_linalg_memory.py",),
            ("linalg workspace admission", "native addressability and inherited cancellation"),
        ),
        _record(
            "src/scpn_quantum_control/program_ad_selection_primitives.py",
            (
                "tests/test_program_ad_selection_direct_rules.py",
                "tests/test_program_ad_selection_registry.py",
                "tests/test_program_ad_selection_folds.py",
            ),
            ("selection direct rules", "selection registry dispatch boundaries"),
        ),
        _record(
            "src/scpn_quantum_control/program_ad_product_primitives.py",
            (
                "tests/test_program_ad_product_contractions.py",
                "tests/test_program_ad_runtime_registry_dispatch.py",
            ),
            ("product direct rules", "product registry dispatch boundaries"),
        ),
        _record(
            "src/scpn_quantum_control/program_ad_fuzz_assurance.py",
            ("tests/test_program_ad_fuzz_assurance.py",),
            (
                "program-AD fuzz catalogue fail-closed rows",
                "assurance probe integrity boundaries",
            ),
        ),
        _record(
            "src/scpn_quantum_control/program_ad_adjoint.py",
            ("tests/test_program_adjoint_replay.py",),
            (
                "reverse-adjoint result records",
                "input-token replay helpers",
                "reverse-adjoint result accessors",
            ),
        ),
        _record(
            "src/scpn_quantum_control/program_ad_adjoint_generation.py",
            (
                "tests/test_program_ad_adjoint_generation.py",
                "tests/test_program_adjoint_replay.py",
            ),
            (
                "reverse-adjoint contribution rules",
                "adjoint generation dispatcher",
                "reverse-replay driver boundaries",
            ),
        ),
        _record(
            "src/scpn_quantum_control/program_ad_alias_contracts.py",
            ("tests/test_program_ad_alias_contracts.py",),
            ("alias/lattice record validation", "typed provenance serialization"),
        ),
        _record(
            "src/scpn_quantum_control/program_ad_alias_analysis.py",
            ("tests/test_program_ad_alias_effects.py",),
            ("alias/effect union-find summaries", "static alias-lattice provenance parsing"),
        ),
        _record(
            "src/scpn_quantum_control/program_ad_effect_ir.py",
            ("tests/test_program_ad_effect_ir.py",),
            ("effect-IR record validation", "effect-IR parser contracts"),
        ),
        _record(
            "src/scpn_quantum_control/program_ad_effect_admission.py",
            ("tests/test_program_ad_effect_admission.py",),
            ("objective effect findings before execution", "captured write and callback refusal"),
        ),
        _record(
            "src/scpn_quantum_control/program_ad_effect_analysis.py",
            ("tests/test_program_ad_effect_analysis.py",),
            ("helper source and namespace binding", "argument origin tracking"),
        ),
        _record(
            "src/scpn_quantum_control/program_ad_effect_call_binding.py",
            ("tests/test_program_ad_effect_call_binding.py",),
            ("native container call signature refusal"),
        ),
        _record(
            "src/scpn_quantum_control/program_ad_effect_dispatch.py",
            ("tests/test_program_ad_effect_dispatch.py",),
            ("frozen native call identities", "output position classification"),
        ),
        _record(
            "src/scpn_quantum_control/program_ad_effect_source_binding.py",
            ("tests/test_program_ad_effect_source_binding.py",),
            ("parsed source identity refusal"),
        ),
        _record(
            "src/scpn_quantum_control/program_ad_effect_values.py",
            ("tests/test_program_ad_effect_values.py",),
            ("abstract storage provenance", "shared container state"),
        ),
        _record(
            "src/scpn_quantum_control/program_ad_captured_state.py",
            ("tests/test_program_ad_captured_state.py",),
            ("captured state fingerprint refusal", "changed capture refusal"),
        ),
        _record(
            "src/scpn_quantum_control/program_ad_captured_memory.py",
            ("tests/test_program_ad_captured_memory.py",),
            ("capture traversal storage admission"),
        ),
        _record(
            "src/scpn_quantum_control/program_ad_tape_binding.py",
            ("tests/test_program_ad_tape_binding.py",),
            ("runtime tape content digest", "edited result refusal"),
        ),
        _record(
            "src/scpn_quantum_control/program_ad_registry.py",
            ("tests/test_program_ad_registry.py",),
            ("primitive registry contracts", "dispatch coverage reports"),
        ),
        _record(
            "src/scpn_quantum_control/program_ad_rust_bridge.py",
            ("tests/test_program_ad_rust_bridge.py",),
            ("Rust bridge result parsing", "extension fail-closed boundaries"),
        ),
        _record(
            "src/scpn_quantum_control/whole_program_frontend_contracts.py",
            ("tests/test_whole_program_frontend_contracts.py",),
            ("frontend record validation", "public contract identity"),
        ),
        _record(
            "src/scpn_quantum_control/whole_program_frontend.py",
            ("tests/test_whole_program_frontend.py",),
            ("source/bytecode introspection", "unsupported Python-semantics hard gaps"),
        ),
        _record(
            "src/scpn_quantum_control/whole_program_ad_product.py",
            ("tests/test_whole_program_ad_product.py",),
            (
                "whole-program AD product catalogue",
                "fail-closed invent-green route boundaries",
            ),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_api_contracts.py",
            ("tests/test_differentiable_api_contracts.py",),
            ("unified result envelopes", "dashboard record validation"),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_dashboard.py",
            ("tests/test_differentiable_dashboard.py",),
            ("claim-bounded capability rows", "optional conformance overlay"),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_api.py",
            ("tests/test_differentiable_api.py",),
            ("unified route wrappers", "unsupported-route dispatch"),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_benchmark_report.py",
            ("tests/test_differentiable_benchmark_report.py",),
            ("local conformance bundle", "non-isolated benchmark claim boundary"),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_canonical_api.py",
            ("tests/test_differentiable_package_exports.py",),
            ("canonical transform exports", "unsupported method rejection"),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_claim_ledger.py",
            ("tests/test_differentiable_claim_ledger.py",),
            ("public-language guard", "support-surface alignment errors"),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_claim_rendering.py",
            ("tests/test_differentiable_claim_rendering.py",),
            ("byte-for-byte committed markdown parity", "markdown table-control escaping"),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_external_validation.py",
            ("tests/test_differentiable_external_validation.py",),
            ("lockfile checksum drift", "artefact-bundle checksum drift"),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_framework_overlay.py",
            (
                "tests/test_differentiable_framework_overlay.py",
                "tests/test_differentiable_framework_ci_workflow.py",
            ),
            ("optional-dependency verification", "CPU-only overlay boundaries"),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_jax_adapter.py",
            ("tests/test_differentiable_jax.py",),
            ("optional-JAX dependency boundary", "JAX value-and-gradient validation"),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_consistency.py",
            ("tests/test_differentiable_consistency.py",),
            (
                "parameter-shift consistency diagnostics",
                "custom derivative consistency diagnostics",
            ),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_custom_derivatives.py",
            ("tests/test_differentiable_custom_derivatives.py",),
            (
                "exact custom JVP wrappers",
                "exact custom VJP wrappers",
                "custom Jacobian materialisation",
            ),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_exact_modes.py",
            ("tests/test_differentiable_exact_modes.py",),
            ("forward-mode dual gradients", "reverse-mode tape gradients"),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_fisher.py",
            ("tests/test_differentiable_fisher.py",),
            (
                "matrix-free empirical-Fisher products",
                "least-squares covariance estimation",
            ),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_finite_difference.py",
            ("tests/test_differentiable_finite_difference.py",),
            (
                "finite-difference diagnostics",
                "complex-step diagnostics",
                "Jacobian/JVP/VJP/Hessian/HVP wrappers",
            ),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_gradient_descent.py",
            ("tests/test_differentiable_gradient_descent_optimizer.py",),
            (
                "gradient-descent optimizer step",
                "gradient-descent minimize loop controls",
            ),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_implicit_kkt.py",
            ("tests/test_implicit_kkt_sensitivities.py",),
            (
                "root and KKT solution verification before sensitivities",
                "scale-free constraint activity and reduced-Hessian floor",
            ),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_implicit_sensitivity.py",
            ("tests/test_differentiable_implicit_sensitivity.py",),
            ("implicit stationary sensitivity", "fixed-point sensitivity solves"),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_levenberg_marquardt.py",
            ("tests/test_differentiable_levenberg_marquardt.py",),
            (
                "Gauss-Newton residual solves",
                "Levenberg-Marquardt trial and damping policy",
            ),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_module_hardening_audit.py",
            ("tests/test_differentiable_module_hardening_audit.py",),
            ("module inventory discovery", "module-specific test enforcement"),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_notebook_curriculum.py",
            ("tests/test_differentiable_notebook_curriculum.py",),
            (
                "notebook curriculum inventory",
                "executable notebook and claim-boundary validation",
            ),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_jax_transform_algebra.py",
            ("tests/test_differentiable_jax_transform_algebra.py",),
            (
                "native higher-order and custom derivative compositions",
                "structured native batching",
            ),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_api_core.py",
            ("tests/test_differentiable_api_core.py",),
            ("public numerical value and derivative routes", "original method and step defaults"),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_api_core_algorithms.py",
            ("tests/test_differentiable_api_core_algorithms.py",),
            ("supplied real AD providers", "coupled scalar and rectangular derivative references"),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_api_core_bindings.py",
            ("tests/test_differentiable_api_core_bindings.py",),
            ("objective-time live dependency reads", "result and primitive evaluation order"),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_batched_transform_execution.py",
            ("tests/test_differentiable_batched_transform_execution.py",),
            ("native batched derivatives", "sample axes and differentiable reductions"),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_native_curvature.py",
            ("tests/test_differentiable_native_curvature.py",),
            ("native Hessian and Jacobian operators", "caller-owned TensorFlow tape scope"),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_native_gradient.py",
            ("tests/test_differentiable_native_gradient.py",),
            ("native gradient operators", "original callable and gradient reuse"),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_native_linearization.py",
            ("tests/test_differentiable_native_linearization.py",),
            ("native JVP and VJP operators", "pullback resources and host conversion order"),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_structured_transform_execution.py",
            ("tests/test_differentiable_structured_transform_execution.py",),
            ("native structured derivatives", "nonseparable container and custom-rule batching"),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_local_transform_composition.py",
            ("tests/test_differentiable_local_transform_composition.py",),
            ("coupled local derivative identities", "actual gradients and rectangular Jacobians"),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_local_transform_primitives.py",
            ("tests/test_differentiable_local_transform_composition.py",),
            ("live numerical providers", "callback and scalar evaluation order"),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_transform_comparison.py",
            ("tests/test_differentiable_transform_comparison.py",),
            ("finite comparison input admission", "maximum absolute residual and live primitives"),
        ),
        _record(
            "src/scpn_quantum_control/phase/qnode_transform_algorithms.py",
            (
                "tests/test_phase_qnode_transforms.py",
                "tests/test_phase_qnode_transform_source_contracts.py",
            ),
            ("real scalar QNode execution", "original objective and dependency lookup scope"),
        ),
        _record(
            "src/scpn_quantum_control/phase/qnode_transform_bindings.py",
            (
                "tests/test_phase_qnode_transforms.py",
                "tests/test_phase_qnode_transform_source_contracts.py",
            ),
            (
                "live scalar derivative suppliers",
                "native missing-name and builtin fallback errors",
            ),
        ),
        _record(
            "src/scpn_quantum_control/phase/qnode_transform_contract_algorithms.py",
            (
                "tests/test_phase_qnode_transforms.py",
                "tests/test_phase_qnode_transform_source_contracts.py",
            ),
            (
                "scalar QNode result construction",
                "supported and refused original result identities",
            ),
        ),
        _record(
            "src/scpn_quantum_control/phase/qnode_transform_contract_bindings.py",
            (
                "tests/test_phase_qnode_transforms.py",
                "tests/test_phase_qnode_transform_source_contracts.py",
            ),
            ("live scalar admission primitives", "original result and directional-vector reads"),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_torch_transform_algebra.py",
            ("tests/test_differentiable_torch_transform_algebra.py",),
            (
                "native higher-order and custom derivative compositions",
                "structured native batching",
            ),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_tensorflow_transform_algebra.py",
            ("tests/test_differentiable_tensorflow_transform_algebra.py",),
            (
                "native higher-order and custom derivative compositions",
                "structured native batching",
            ),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_torch_graph_replay.py",
            (
                "tests/test_phase_torch_aot_autograd_export.py",
                "tests/test_phase_qnode_torch_capability_audits.py",
            ),
            ("loaded forward/backward graph replay", "empty-output refusal"),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_torch_state.py",
            (
                "tests/test_phase_torch_module_state.py",
                "tests/test_phase_qnode_torch_capability_audits.py",
            ),
            ("state key, shape and dtype comparison", "host and native descriptors"),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_torch_compile_specialisation.py",
            (
                "tests/test_phase_torch_bridge_compile_boundaries.py",
                "tests/test_phase_qnode_torch_capability_audits.py",
            ),
            ("qualified-release refusal before compilation", "caller setting restoration"),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_transform_algebra.py",
            ("tests/test_differentiable_transform_algebra.py",),
            (
                "transform-algebra metamorphic identities",
                "fail-closed unsupported transform boundaries",
            ),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_transform_support_matrix.py",
            ("tests/test_differentiable_transform_algebra.py",),
            (
                "transform-algebra support-matrix generation",
                "fail-closed support-row boundary classification",
            ),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_transform_support_matrix_artifact.py",
            ("tests/test_differentiable_transform_support_matrix_artifact.py",),
            (
                "fail-closed unserialised failed-audit emission",
                "committed-artefact regeneration drift validation",
            ),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_natural_gradient.py",
            (
                "tests/test_differentiable_natural_gradient.py",
                "tests/test_differentiable_natural_gradient_line_search.py",
            ),
            (
                "natural-gradient metric solves",
                "Armijo line-search and weighted-gradient aggregation",
                "natural-gradient optimizer loop controls",
            ),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_parameter_contracts.py",
            ("tests/test_differentiable_parameter_contracts.py",),
            ("parameter metadata validation", "multi-frequency shift conditioning"),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_parameter_shift.py",
            ("tests/test_differentiable_parameter_shift.py",),
            (
                "parameter-shift transform wrappers",
                "finite-shot uncertainty propagation",
            ),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_result_contracts.py",
            ("tests/test_differentiable_result_contracts.py",),
            ("derivative result validation", "facade export compatibility"),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_residual_weights.py",
            ("tests/test_differentiable_residual_weights.py",),
            ("Huber residual weights", "Soft-L1 residual weights"),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_registered_custom.py",
            ("tests/test_differentiable_registered_custom.py",),
            ("registry-backed custom JVP/VJP wrappers", "facade export compatibility"),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_scalar_kernels.py",
            ("tests/test_differentiable_scalar_kernels.py",),
            ("forward scalar elementary kernels", "reverse scalar pullback kernels"),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_sparse_derivatives.py",
            ("tests/test_differentiable_sparse_derivatives.py",),
            ("sparse derivative conversion", "empirical-Fisher metric conversion"),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_stochastic_policy.py",
            ("tests/test_stochastic_gradient_failure_policy.py",),
            ("confidence interval validation", "fail-closed uncertainty policy"),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_stochastic_estimators.py",
            ("tests/test_differentiable_stochastic_estimators.py",),
            ("SPSA gradient estimation", "score-function and shot-budget estimators"),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_transform_helpers.py",
            ("tests/test_differentiable_transform_helpers.py",),
            ("scalar transform helper contracts", "bounds and gradient clipping"),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_rust_python_inventory.py",
            ("tests/test_differentiable_rust_python_inventory.py",),
            ("rustification classification rows", "claim-ledger readiness guards"),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_architecture_map.py",
            ("tests/test_differentiable_architecture_map.py",),
            ("architecture routing rows", "rustification readiness guards"),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_dependency_environment_evidence.py",
            ("tests/test_differentiable_dependency_environment_evidence.py",),
            ("toolchain version rows", "execution route blockers"),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_dependency_environment_map.py",
            ("tests/test_differentiable_dependency_environment_map.py",),
            ("dependency profile rows", "environment readiness guards"),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_baseline_scorecard.py",
            ("tests/test_differentiable_baseline_scorecard.py",),
            ("category promotion blockers", "claim-ledger promotion guards"),
        ),
        _record(
            "src/scpn_quantum_control/differentiable_competitive_baselines.py",
            ("tests/test_differentiable_competitive_baselines.py",),
            ("competitive baseline freshness", "public promotion freshness gate"),
        ),
        _record(
            "src/scpn_quantum_control/whole_program_ad_result.py",
            ("tests/test_whole_program_ad_contracts.py",),
            ("whole-program result validation", "facade export compatibility"),
        ),
        _record(
            "src/scpn_quantum_control/whole_program_ad_api.py",
            ("tests/test_program_adjoint_replay.py",),
            ("whole-program API exports", "adjoint replay provenance"),
        ),
        _record(
            "src/scpn_quantum_control/whole_program_trace_runtime.py",
            ("tests/test_whole_program_trace_runtime.py",),
            ("runtime SSA/effect metadata", "source-line trace capture"),
        ),
        _record(
            "src/scpn_quantum_control/whole_program_trace_scatter.py",
            ("tests/test_whole_program_trace_scatter.py",),
            ("bounded scatter-add validation", "in-place ufunc refusal"),
        ),
        _record(
            "src/scpn_quantum_control/whole_program_trace_metadata.py",
            ("tests/test_whole_program_trace_metadata.py",),
            (
                "trace operand shape normalisation",
                "trace axis and reduction validation",
            ),
        ),
        _record(
            "src/scpn_quantum_control/whole_program_trace_predicates.py",
            ("tests/test_whole_program_trace_predicates.py",),
            (
                "primal control-flow predicate recording",
                "predicate-array shape boundaries",
            ),
        ),
        _record(
            "src/scpn_quantum_control/whole_program_trace_values.py",
            ("tests/test_whole_program_ad_contracts.py",),
            (
                "operator-intercepted trace value classes",
                "NumPy __array_function__ trace dispatch",
                "fail-closed nondifferentiability boundaries",
            ),
        ),
        _record(
            "src/scpn_quantum_control/phase/differentiable_audit_contracts.py",
            ("tests/test_phase_differentiable_audit_contracts.py",),
            ("immutable audit-report validation", "JSON-ready evidence serialization"),
        ),
        _record(
            "src/scpn_quantum_control/phase/differentiable_audit.py",
            ("tests/test_phase_differentiable_audit.py",),
            ("audit-suite failure rows", "bounded workflow diagnostics"),
        ),
        _record(
            "src/scpn_quantum_control/phase/differentiable_readiness.py",
            ("tests/test_phase_differentiable_readiness.py",),
            ("readiness ledger failures", "hardware-blocked promotion gates"),
        ),
        _record(
            "src/scpn_quantum_control/phase/gradient_backend.py",
            ("tests/test_phase_gradient_backend.py",),
            ("backend support planning", "unsafe hardware route blocking"),
        ),
        _record(
            "src/scpn_quantum_control/phase/gradient_descent.py",
            ("tests/test_phase_gradient_descent.py",),
            ("descent certificate failures", "finite-gradient validation"),
        ),
        _record(
            "src/scpn_quantum_control/phase/gradient_support_matrix.py",
            ("tests/test_phase_gradient_support_matrix.py",),
            ("gate and observable support reports", "unsupported transform alternatives"),
        ),
        _record(
            "src/scpn_quantum_control/phase/gradient_tape.py",
            ("tests/test_phase_gradient_tape.py",),
            ("tape support records", "provider-boundary records"),
        ),
        _record(
            "src/scpn_quantum_control/diff.py",
            ("tests/test_diff_namespace.py",),
            ("canonical namespace imports", "fail-closed circuit diagnostics"),
        ),
        _record(
            "src/scpn_quantum_control/phase/hardware_gradient_campaign.py",
            ("tests/test_phase_hardware_gradient_campaign.py",),
            ("live-ticket gates", "raw-count replay requirements"),
        ),
        _record(
            "src/scpn_quantum_control/phase/hardware_gradient_policy.py",
            ("tests/test_phase_hardware_gradient_policy.py",),
            ("provider allowlist gates", "shot-budget gates"),
        ),
        _record(
            "src/scpn_quantum_control/phase/hardware_gradient_publication.py",
            ("tests/test_phase_hardware_gradient_publication.py",),
            ("no-submit publication rows", "unpromoted benchmark placeholders"),
        ),
        _record(
            "src/scpn_quantum_control/phase/jax_bridge.py",
            ("tests/test_phase_jax_bridge.py",),
            ("missing-JAX dependency records", "host-callback boundaries"),
        ),
        _record(
            "src/scpn_quantum_control/phase/jax_bridge_contracts.py",
            ("tests/test_phase_jax_bridge_contracts.py",),
            ("contract identity", "serialization validation"),
        ),
        _record(
            "src/scpn_quantum_control/phase/jax_gradients.py",
            ("tests/test_phase_jax_gradients.py",),
            ("bounded gradient routes", "missing-JAX dependency records"),
        ),
        _record(
            "src/scpn_quantum_control/phase/jax_qnode_transforms.py",
            (
                "tests/test_phase_jax_qnode_transforms.py",
                "tests/test_phase_jax_qnode_transforms_integration.py",
                "tests/test_phase_jax_bridge_aot_export.py",
                "tests/test_phase_jax_qnode_input_validation.py",
                "tests/test_phase_jax_qnode_pytree_validation.py",
                "tests/test_phase_jax_qnode_aot_validation.py",
                "tests/test_phase_jax_qnode_statevector_edges.py",
            ),
            (
                "registered QNode public fail-closed transforms",
                "exact native, PyTree, PMAP, and AOT coverage",
            ),
        ),
        _record(
            "src/scpn_quantum_control/phase/natural_gradient.py",
            ("tests/test_phase_natural_gradient.py",),
            ("singular-metric damping", "accepted-descent certificates"),
        ),
        _record(
            "src/scpn_quantum_control/phase/pennylane_bridge.py",
            ("tests/test_phase_pennylane_bridge.py", "tests/test_phase_pennylane_import.py"),
            ("missing-PennyLane dependency records", "round-trip failure diagnostics"),
        ),
        _record(
            "src/scpn_quantum_control/phase/pennylane_provider_plugin.py",
            ("tests/test_phase_pennylane_provider_plugin.py",),
            ("provider-plugin artifact validation", "provider-exceedance blockers"),
        ),
        _record(
            "src/scpn_quantum_control/phase/provider_gradient.py",
            ("tests/test_phase_provider_gradient.py",),
            ("malformed callback records", "finite-shot uncertainty records"),
        ),
        _record(
            "src/scpn_quantum_control/phase/provider_gradient_audit.py",
            ("tests/test_phase_provider_gradient_audit.py",),
            ("provider readiness failures", "hardware-blocked rows"),
        ),
        _record(
            "src/scpn_quantum_control/phase/provider_hardware_gradient_audit.py",
            ("tests/test_phase_provider_hardware_gradient_audit.py",),
            ("no-submit provider audits", "missing evidence gates"),
        ),
        _record(
            "src/scpn_quantum_control/phase/provider_hardware_safety_audit.py",
            ("tests/test_phase_provider_hardware_safety_audit.py",),
            ("aggregate provider safety gate", "hardware-promotion blockers"),
        ),
        _record(
            "src/scpn_quantum_control/phase/qiskit_bridge.py",
            (
                "tests/test_phase_qiskit_bridge_contracts.py",
                "tests/test_phase_qiskit_gradients.py",
                "tests/test_phase_qiskit_runtime.py",
            ),
            ("no-submit Qiskit maturity rows", "provider execution blockers"),
        ),
        _record(
            "src/scpn_quantum_control/phase/qiskit_bridge_contracts.py",
            ("tests/test_phase_qiskit_bridge_contracts.py",),
            ("Runtime evidence contracts", "provider-method validation"),
        ),
        _record(
            "src/scpn_quantum_control/phase/qiskit_gradients.py",
            ("tests/test_phase_qiskit_gradients.py",),
            ("local shifted gradients", "finite-shot surrogate uncertainty"),
        ),
        _record(
            "src/scpn_quantum_control/phase/qiskit_runtime.py",
            ("tests/test_phase_qiskit_runtime.py",),
            ("Runtime evidence chains", "provider-exceedance blockers"),
        ),
        _record(
            "src/scpn_quantum_control/phase_qnn_model_numerics.py",
            ("tests/test_phase_qnn_numpy_model.py",),
            ("live numerical namespace", "original scalar constructor order"),
        ),
        _record(
            "src/scpn_quantum_control/phase_qnn_framework_gradients.py",
            ("tests/test_phase_qnn_framework_gradients.py", "tests/test_ml_convergence_qnn.py"),
            ("framework classifier gradients against parameter shift", "audit-evidence refusal"),
        ),
        _record(
            "src/scpn_quantum_control/phase_qnn_native_contracts.py",
            ("tests/test_phase_qnn_native_model.py",),
            ("classifier tensor-operation protocol", "native runtime structural typing"),
        ),
        _record(
            "src/scpn_quantum_control/phase_qnn_native_model.py",
            ("tests/test_phase_qnn_native_model.py",),
            ("admitted native classifier arithmetic", "caller-owned differentiation contexts"),
        ),
        _record(
            "src/scpn_quantum_control/phase_qnn_numpy_model.py",
            ("tests/test_phase_qnn_numpy_model.py",),
            ("bounded classifier probabilities", "public prediction and training composition"),
        ),
        _record(
            "src/scpn_quantum_control/phase/qnn_framework_bridge_matrix.py",
            ("tests/test_phase_qnn_framework_bridge_matrix.py",),
            ("bridge support assertions", "arbitrary simulator blockers"),
        ),
        _record(
            "src/scpn_quantum_control/phase/qnode_affinity_benchmark.py",
            ("tests/test_phase_qnode_affinity_benchmark.py",),
            ("isolation metadata boundaries", "non-isolated benchmark labels"),
        ),
        _record(
            "src/scpn_quantum_control/benchmarks/differentiable_isolated_benchmark_plan.py",
            ("tests/test_differentiable_isolated_benchmark_plan.py",),
            ("isolated benchmark batch rows", "promotion readiness guards"),
        ),
        _record(
            "src/scpn_quantum_control/phase/qnode_circuit.py",
            ("tests/test_phase_qnode_circuit.py",),
            ("gate and observable support errors", "density-route boundaries"),
        ),
        _record(
            "src/scpn_quantum_control/phase/qnode_circuit_builders.py",
            ("tests/test_phase_qnode_circuit_builders.py",),
            ("registered construction", "template validation"),
        ),
        _record(
            "src/scpn_quantum_control/phase/qnode_circuit_contracts.py",
            ("tests/test_phase_qnode_circuit_contracts.py",),
            ("contract identity", "constructor validation"),
        ),
        _record(
            "src/scpn_quantum_control/phase/qnode_circuit_differentiation.py",
            ("tests/test_phase_qnode_circuit_differentiation.py",),
            ("Fisher and metric boundaries", "gradient support errors"),
        ),
        _record(
            "src/scpn_quantum_control/phase/qnode_count_mapping.py",
            ("tests/test_phase_qnode_count_mapping.py",),
            (
                "explicit measurement-wire permutation",
                "raw-count custody and malformed-count refusal",
            ),
        ),
        _record(
            "src/scpn_quantum_control/phase/qnode_circuit_execution.py",
            ("tests/test_phase_qnode_circuit_execution.py",),
            ("statevector execution", "density and observable kernels"),
        ),
        _record(
            "src/scpn_quantum_control/phase/qnode_circuit_support.py",
            ("tests/test_phase_qnode_circuit_support.py",),
            ("support reports", "parameter-shift planning"),
        ),
        _record(
            "src/scpn_quantum_control/phase/qnode_execution_counts.py",
            ("tests/test_phase_qnode_execution_counts.py",),
            ("hypothetical shift-count refusal", "completed, blocked and failed call receipts"),
        ),
        _record(
            "src/scpn_quantum_control/phase/qnode_framework_parity.py",
            ("tests/test_phase_qnode_framework_parity.py",),
            ("framework parity gap rows", "missing dependency records"),
        ),
        _record(
            "src/scpn_quantum_control/phase/qnode_provider_transforms.py",
            ("tests/test_phase_qnode_provider_transforms.py",),
            ("provider callback support decisions", "hardware route blocking"),
        ),
        _record(
            "src/scpn_quantum_control/phase/qnode_shared_probes.py",
            ("tests/test_phase_qnode_shared_probes.py",),
            (
                "impure, sampled and hardware sharing refusals",
                "non-finite point, derivative and product refusals",
            ),
        ),
        _record(
            "src/scpn_quantum_control/phase/qnode_tape.py",
            ("tests/test_phase_qnode_tape.py",),
            ("tape replay support records", "dynamic-route blockers"),
        ),
        _record(
            "src/scpn_quantum_control/phase/qnode_transforms.py",
            ("tests/test_phase_qnode_transforms.py",),
            ("transform nesting support reports", "finite-shot curvature blockers"),
        ),
        _record(
            "src/scpn_quantum_control/phase/qnode_vector_transforms.py",
            ("tests/test_phase_qnode_vector_transforms.py",),
            ("JVP/VJP/Hessian shape checks", "complex-parameter blockers"),
        ),
        _record(
            "src/scpn_quantum_control/phase/tensorflow_bridge.py",
            (
                "tests/test_phase_tensorflow_gradients.py",
                "tests/test_phase_tensorflow_compatibility.py",
            ),
            ("missing-TensorFlow dependency records", "host-boundary diagnostics"),
        ),
        _record(
            "src/scpn_quantum_control/phase/tensorflow_bridge_contracts.py",
            ("tests/test_phase_tensorflow_bridge_contracts.py",),
            ("contract identity", "result serialization"),
        ),
        _record(
            "src/scpn_quantum_control/phase/tensorflow_compatibility.py",
            ("tests/test_phase_tensorflow_compatibility.py",),
            ("bounded compatibility evidence", "provider maturity blockers"),
        ),
        _record(
            "src/scpn_quantum_control/phase/tensorflow_gradients.py",
            ("tests/test_phase_tensorflow_gradients.py",),
            ("loader injection", "parameter-shift parity diagnostics"),
        ),
        _record(
            "src/scpn_quantum_control/phase/tensorflow_maintenance.py",
            ("tests/test_phase_tensorflow_maintenance.py",),
            ("compatibility-only decision", "Graph/XLA promotion blockers"),
        ),
        _record(
            "src/scpn_quantum_control/phase/torch_bridge.py",
            ("tests/test_phase_torch_bridge.py",),
            ("missing-PyTorch dependency records", "compile and func blockers"),
        ),
        _record(
            "src/scpn_quantum_control/phase/torch_bridge_contracts.py",
            ("tests/test_phase_torch_bridge_contracts.py",),
            ("contract identity", "serialization validation"),
        ),
        _record(
            "src/scpn_quantum_control/phase/torch_gradients.py",
            ("tests/test_phase_torch_gradients.py",),
            ("bounded gradient routes", "autograd boundaries"),
        ),
        _record(
            "src/scpn_quantum_control/phase/torch_qnode_transforms.py",
            ("tests/test_phase_torch_qnode_transforms.py",),
            ("registered QNode transforms", "compile-boundary diagnostics"),
        ),
        _record(
            "src/scpn_quantum_control/phase/torch_autograd_function.py",
            ("tests/test_phase_torch_autograd_function.py",),
            (
                "custom torch.autograd.Function backward parity",
                "optimizer integration and route blockers",
            ),
        ),
        _record(
            "src/scpn_quantum_control/phase/torch_module_state.py",
            ("tests/test_phase_torch_module_state.py",),
            ("strict module state_dict replay", "optimizer state_dict replay blockers"),
        ),
        _record(
            "src/scpn_quantum_control/phase/torch_device_state.py",
            ("tests/test_phase_torch_device_state.py",),
            ("CPU module.to state replay", "CUDA device-state transfer blockers"),
        ),
        _record(
            "src/scpn_quantum_control/phase/torch_checkpoint.py",
            ("tests/test_phase_torch_checkpoint.py",),
            ("weights-only checkpoint replay", "cross-runtime checkpoint blockers"),
        ),
        _record(
            "src/scpn_quantum_control/phase/torch_checkpoint_matrix.py",
            ("tests/test_phase_torch_checkpoint_matrix.py",),
            (
                "long-lived checkpoint matrix replay",
                "cross-runtime checkpoint matrix blockers",
            ),
        ),
        _record(
            "src/scpn_quantum_control/phase/torch_export.py",
            ("tests/test_phase_torch_export.py",),
            ("torch.export value replay", "AOTAutograd and dynamic-shape blockers"),
        ),
        _record(
            "src/scpn_quantum_control/phase/torch_export_shape_matrix.py",
            ("tests/test_phase_torch_export_shape_matrix.py",),
            (
                "multi-static-shape torch.export replay",
                "dynamic-shape export matrix blockers",
            ),
        ),
        _record(
            "src/scpn_quantum_control/phase/torch_dynamic_shape_export.py",
            ("tests/test_phase_torch_dynamic_shape_export.py",),
            (
                "input-driven dynamic-batch torch.export replay",
                "AOTAutograd/CUDA/cross-runtime dynamic-export blockers",
            ),
        ),
        _record(
            "src/scpn_quantum_control/phase/torch_aot_autograd_export.py",
            ("tests/test_phase_torch_aot_autograd_export.py",),
            (
                "AOTAutograd forward/backward FX graph persistence",
                "cross-runtime/CUDA/dynamic-shape AOTAutograd blockers",
            ),
        ),
        _record(
            "src/scpn_quantum_control/phase/torch_training_loop_matrix.py",
            ("tests/test_phase_torch_training_loop_matrix.py",),
            (
                "multi-scenario training-loop matrix",
                "CUDA/provider/performance training-loop blockers",
            ),
        ),
        _record(
            "src/scpn_quantum_control/phase/xy_compiler.py",
            ("tests/test_xy_compiler.py", "tests/test_xy_compiler_contracts.py"),
            ("compiler input validation", "unsupported mapping diagnostics"),
        ),
    )


def run_differentiable_module_hardening_audit(
    *,
    repo_root: Path = REPO_ROOT,
    registry: Sequence[DifferentiableModuleHardeningRecord] | None = None,
) -> DifferentiableModuleHardeningAuditResult:
    """Audit differentiable modules against registered tests and diagnostics."""
    records = tuple(registry or differentiable_module_hardening_registry())
    discovered = _discover_differentiable_modules(repo_root)
    registered_paths = tuple(record.module_path for record in records)
    registered_set = set(registered_paths)
    discovered_set = set(discovered)
    missing_registry = tuple(sorted(discovered_set - registered_set))
    stale_registry = tuple(sorted(registered_set - discovered_set))
    missing_tests = tuple(
        sorted(
            {
                test_path
                for record in records
                for test_path in record.test_paths
                if not (repo_root / test_path).is_file()
            }
        )
    )
    duplicate_paths = _duplicates(registered_paths)
    errors: list[str] = []
    errors.extend(f"missing registry entry: {path}" for path in missing_registry)
    errors.extend(f"stale registry entry: {path}" for path in stale_registry)
    errors.extend(f"missing test path: {path}" for path in missing_tests)
    errors.extend(f"duplicate registry entry: {path}" for path in duplicate_paths)
    for record in records:
        if not record.module_path.startswith("src/scpn_quantum_control/"):
            errors.append(f"{record.module_path}: module path is outside package")
        for test_path in record.test_paths:
            if not test_path.startswith("tests/test_"):
                errors.append(f"{record.module_path}: non-module-specific test path {test_path}")
    return DifferentiableModuleHardeningAuditResult(
        passed=not errors,
        records=records,
        discovered_module_paths=discovered,
        missing_registry_paths=missing_registry,
        stale_registry_paths=stale_registry,
        missing_test_paths=missing_tests,
        errors=tuple(errors),
        claim_boundary=(
            "This audit verifies differentiable module inventory, module-specific "
            "test surfaces, and declared fail-closed diagnostic surfaces. It does "
            "not prove full formal correctness, provider execution, hardware "
            "execution, or isolated benchmark promotion."
        ),
    )


def _record(
    module_path: str,
    test_paths: Sequence[str],
    diagnostic_surfaces: Sequence[str],
) -> DifferentiableModuleHardeningRecord:
    return DifferentiableModuleHardeningRecord(
        module_path=module_path,
        test_paths=tuple(test_paths),
        diagnostic_surfaces=tuple(diagnostic_surfaces),
    )


def _discover_differentiable_modules(repo_root: Path) -> tuple[str, ...]:
    paths: set[str] = set()
    for pattern in DIFFERENTIABLE_MODULE_PATTERNS:
        for path in repo_root.glob(pattern):
            if path.is_file() and path.name != "__init__.py":
                paths.add(path.relative_to(repo_root).as_posix())
    return tuple(sorted(paths))


def _duplicates(values: Iterable[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    duplicates: set[str] = set()
    for value in values:
        if value in seen:
            duplicates.add(value)
        seen.add(value)
    return tuple(sorted(duplicates))


__all__ = [
    "DIFFERENTIABLE_MODULE_PATTERNS",
    "DifferentiableModuleHardeningAuditResult",
    "DifferentiableModuleHardeningRecord",
    "differentiable_module_hardening_registry",
    "run_differentiable_module_hardening_audit",
]

# API Reference

## How to read this page

This API page is divided by abstraction level. Use it to decide whether you need a
stable entry point for integration, a workflow guide for experimentation, or a
source-level reference for extension and debugging.

The commercial goal is to reduce dependency on internal layout while keeping
advanced users with a direct path to deeper modules. Each function section below
is accompanied by explicit boundary context in the corresponding guide pages.

For exhaustive discoverability, use the
[complete Python module and API catalog](api/module_catalog.md). It lists every
ordinary source module and every documented public module-level class or
function. This curated page remains the decision guide: catalog membership does
not make an advanced or research module a stable facade.

## Package imports

Importing a package exposes its public names without loading every scientific
implementation. An exported object loads when first requested and keeps its
original defining module, type annotations and identity:

```python
import scpn_quantum_control as sqc
from scpn_quantum_control.phase import PhaseQNodeCircuit

build_ansatz = sqc.knm_to_ansatz
```

Existing import paths, ordered `__all__` declarations and star imports remain
available. Optional backend dependencies are required when selecting that
backend; an import failure still reports the originating dependency error.
`scpn_quantum_control.__version__` remains available for a source-tree import
without distribution metadata. Phase tooling uses ordinary Python imports.

## Differentiable programming entry points

The differentiable-programming surface has its own public guide and API map:

- [Differentiable Programming](differentiable_programming.md)
- [Quantum Gradients](quantum_gradients.md)
- [Differentiable API](differentiable_api.md)
- [Adaptive FIM next-experiment proposals](adaptive_fim_feedback.md)
- [Differentiable Roadmap](differentiable_roadmap.md)
- [Theory-Hook Promotion Matrix](theory_hook_promotion.md)
- [Theory-Hook Promotion API](api/theory_hook_promotion.md)
- [Deep-analysis Research Lanes](research_lanes.md)
- [Research-lane Registry API](api/research_lane_registry.md)
- [RL Research Governance](rl_research_governance.md)
- [RL Research Governance API](api/rl_research_governance.md)

Use these pages when you need gradient-bearing optimisation, parameter-shift
VQE, compiler/program AD kernels, primitive derivative registries, or planned
ML-framework adapters. Unsupported gradient modes must fail closed with an
explicit support reason; do not infer production support from an internal
symbol alone.

For first-path differentiable circuits, use `scpn_quantum_control.diff` or the
short `scpn.diff` compatibility namespace. `DifferentiableCircuit` binds the
local scalar objective, named parameters, backend/observable/adapter metadata,
shot policy, estimator provenance, and default gradient method into a callable
object. `run_differentiable_circuit_contract_audit()` checks call semantics,
transform composition, backend capability metadata, serialization provenance,
and fail-closed unsupported parameter/objective boundaries.

For visible correctness evidence, the phase gradient API includes
`verify_parameter_shift_gradient(...)` and
`verify_vqe_parameter_shift_gradient(...)` for first derivatives plus
`verify_parameter_shift_hessian(...)` and
`verify_vqe_parameter_shift_hessian(...)` for second-order curvature on standard
shift-compatible objectives. They emit finite-difference agreement certificates
with pass/fail status, absolute and relative error maxima, and evaluation counts
so notebooks, CI, and provider adapters can share the same verification record.

For deterministic one-dimensional vector outputs, use
`execute_phase_qnode_vector_jacobian(...)`,
`execute_phase_qnode_vector_jvp(...)`,
`execute_phase_qnode_vector_vjp(...)`, or
`execute_phase_qnode_vector_hessian(...)`. These public phase-facade routes
share one typed parameter-shift Jacobian computation after fail-closed planning;
directional support is locked to its `jacfwd`/`jacrev` backing policy across the
declared gate, observable, backend, and adapter matrix. Tangent, cotangent,
parameter, and output shapes remain explicit runtime contracts. Finite-shot,
provider, framework-adapter, and unapproved hardware routes do not execute the
objective.

For registered local training-suite evidence, use
`run_differentiable_model_training_evidence_suite(...)` to replay the seeded
QNN, QGNN, QSNN, Kuramoto-XY, open-system-control, and
inverse-coupling-recovery cases. Use
`run_registered_differentiable_training_suite_audit(...)` when you need the
TODO/promotion boundary: the registered local training-suite families are
evidenced without promoting arbitrary architectures, provider hardware, or
benchmark-performance claims.

For backend execution, use
`execute_provider_parameter_shift_gradient(...)` with a
`ProviderExpectationSample` callback. This is the supported bridge between SCPN
parameter-shift semantics and provider-specific execution layers: it records
shifted parameters, sample values, variances, shots, uncertainty propagation,
and fail-closed backend policy in one serialisable result.

For Qiskit-native circuit workflows, use
`generate_qiskit_parameter_shift_circuits(...)` to produce the plus/minus bound
circuits, or `execute_qiskit_statevector_parameter_shift(...)` to evaluate a
local Statevector value and gradient against a supplied observable. All three
routes take `parameters` as distinct Qiskit `Parameter` objects that name every
circuit parameter and nothing else: a missing, repeated or unused parameter, or
a parameter expression, is refused with `ValueError` before any circuit is
bound. Use
`execute_qiskit_finite_shot_parameter_shift(...)` when the same Qiskit circuit
needs provider-contract style shot accounting, sample variances, propagated
standard errors, and confidence radii without submitting hardware jobs.
Use `run_qiskit_maturity_audit(...)` to aggregate shifted-circuit generation,
local Statevector reference gradients, finite-shot surrogate uncertainty, and
no-submit provider hardware-gradient preparation. A validated
`QiskitRuntimePrimitiveExecutionArtifact` can attach Runtime primitive execution
metadata and clear only the runtime-primitive evidence gate; live QPU,
raw-count replay and calibration/statevector comparison require their own
validated artefacts, and benchmark promotion remains blocked until isolated
artefacts exist.
Use `build_qiskit_runtime_qpu_execution_artifact(...)` to convert captured
EstimatorV2/SamplerV2 Runtime job metadata and SHA-256 digests into a validated
no-submit `QiskitRuntimeQPUExecutionArtifact` before attaching live-QPU
evidence to the maturity audit.
Use `build_qiskit_runtime_qpu_provider_evidence_bundle(...)` when Runtime QPU,
raw-count replay, calibration/statevector comparison, and isolated benchmark
artefact IDs need to be attached as one validated evidence chain. The bundle
requires UTC capture and expiry timestamps, and the maturity audit rejects it
when the expiry is stale for the review cutoff; omitting the isolated benchmark
artefact ID keeps benchmark promotion blocked.
Use `build_qiskit_provider_gradient_workflow_artifact(...)` to attach captured
Qiskit Runtime provider-gradient workflow metadata for parameter-shift,
finite-difference, LCU, SPSA, QGT, and QFI routes. The maturity audit requires
the complete method set and, when Runtime QPU evidence is attached, the same
provider/backend/job/circuit/live-ticket chain. Each workflow artefact must
also carry method-specific provenance metadata: shift-rule metadata for
parameter-shift, stencil metadata for finite-difference, generator metadata for
LCU, perturbation metadata for SPSA, and matrix metadata for QGT/QFI.

For first-path user workflows, start with the
[Stable Facades API](stable_facades_api.md). It is the mkdocstrings reference
for public facades such as `scpn_quantum_control.kuramoto_core`. The lower-level
sections below are advanced module references for maintainers, extension authors,
and researchers who need direct subsystem access.

If you are evaluating what the software is for before choosing an API surface,
start with [Onboarding](onboarding.md). The API hierarchy below is intentionally
layered: stable facades for users, workflow guides for common tasks, runtime
contracts for persisted QPU data, and advanced references for subsystem extension.

## Reference Levels

| Level | Start here | Use when |
| --- | --- | --- |
| Stable facade | [Stable Facades API](stable_facades_api.md) | Building notebooks, tutorials, cross-repository integrations, or user-facing workflows. |
| Workflow guide | [Kuramoto Core Facade](kuramoto_core_facade.md) | Compiling arbitrary `K_nm`/`omega` problems without depending on low-level module layout. |
| Runtime contract | [QPU Data Artifact](qpu_data_artifact.md), [Pipeline Runtime Contract](pipeline_runtime_contract.md) | Exchanging persisted QPU results or compute-unit metadata. |
| Advanced module reference | This page and [Auto-Generated Module Index](autodoc.md) | Auditing, extending, or debugging subsystem internals. |

## API choice by job

| Job | Preferred API surface | Boundary |
|---|---|---|
| First local coupled-oscillator run | `scpn_quantum_control.kuramoto_core` and `QuantumKuramotoSolver` | Simulator evidence until a hardware ledger row is promoted. |
| Differentiable optimisation | `scpn_quantum_control.phase.param_shift`, `scpn_quantum_control.phase.qnn_training`, and `scpn_quantum_control.differentiable` | Use support matrices and verification records before claiming gradient support. |
| Quantum random-number streams | `scpn_quantum_control.entropy.QRNGStream`, `AerQuantumEntropySource`, `EntropyHealthReport` | Simulator-backed entropy source with FIPS/NIST health checks; not a device-independent hardware RNG claim. |
| Post-quantum trigger authorisation | `scpn_quantum_control.crypto.ml_dsa` and `scpn_quantum_control.crypto.pqc_trigger.PqcTriggerSigner` | FIPS 204 vector-conformant ML-DSA-65 implementation for signed pre-arm authorisation; not a FIPS-140 validated cryptographic module. |
| Pulse to FPGA artifact generation | `scpn_quantum_control.codegen.ultrascale_hls.emit_versioned_hls_artifact`, `verify_hls_artifact_manifest`, `pulse_to_vivado_hls`, and `scripts/export_ultrascale_hls_artifact.py` | Emits a versioned Vivado/Vitis HLS source directory plus `manifest.json` for the decoupled SC-NEUROCORE `hdl_gen.hls_ingest` contract; this repo does not run synthesis, prove timing closure, define board pin placement, or execute FPGA hardware. |
| Realtime loop telemetry | `RealtimeRuntimeConfig`, `VirtualRealtimeClock`, `run_realtime_control_loop`, and `SubMicrosecondTracker` | Software-loop latency accounting and benchmark evidence; not an intra-shot QPU feedback guarantee. |
| Control scope boundary | `scpn_quantum_control.control.*` plus [Control Scope Boundary](control_scope.md) | Synchronisation-control, FRC schedule scoring, and software-in-loop feedback analysis; not generic pulse-shape optimisation, provider-native pulse calibration, hardware drift compensation, or lab-instrument control. |
| FRC pulsed-shot QAOA | `scpn_quantum_control.bridge.fusion_core_frc` and `scpn_quantum_control.phase.frc_pulsed_qaoa` | Simulator/control-grade bridge for FRC scheduling and surrogate calibration; fusion-core physics provenance must be recorded before promotion. |
| SPO `knm.scpn-upde` handoff | `scpn_quantum_control.bridge.scpn_upde_edge` | Emits the 16-oscillator Paper-27 `K_nm`/`omega` edge for SPO computational agreement only; QPU execution and actuation permissions remain false. |
| Studio recompute verification | `scpn_quantum_control.studio.recompute_kernel` and `scpn_quantum_engine/studio_wasm_kernel` | Emits bit-exact `studio.xy-compile-recompute.v1` units for structural XY compile claims; continuous values use tolerance evidence and hardware counts use attestation. |
| NV-centre magnetometry | `scpn_quantum_control.sensing.nv_magnetometry_20T` | Simulation and calibration contracts for 0-20 T ODMR workflows; hardware calibration remains gated by explicit evidence. |
| Studio federation | `scpn-emit-studio-manifest`, `scpn_quantum_control.studio.federation`, and `scpn_quantum_control.studio.evidence_bundle` | Emits schema-A capability and architecture-map manifests plus schema-B `EvidenceBundle` objects for committed differentiable claim-ledger rows and hardware result packs. Bundles preserve existing claim boundaries; they do not promote new evidence. |
| Kuramoto acceleration and variants | `scpn_quantum_control.accel.*`, `scpn_quantum_control.variants`, and the Rust engine optional extra | Use benchmark classification and parity tests before quoting acceleration beyond local functional evidence. |
| Hardware result packaging | `scpn_quantum_control.hardware_result_packs` and QPU artefact contracts | Raw counts and manifests must pass release gates before public promotion. |
| Cross-repository integration | Stable facade pages and runtime contracts | Avoid internal module paths unless the contract page names them. |
| Commercial pilot | Stable facades, examples, release-readiness gates, and licence boundary docs | Closed-source or SaaS use requires commercial licensing. |

## API Selection Rules

- Prefer `scpn_quantum_control.kuramoto_core` for user-facing `K_nm`/`omega`
  workflows.
- Prefer `scpn_quantum_control.compiler.mlir` when using supported bounded
  differentiable primitives.
- Drop into lower-level packages only when you need a named subsystem contract
  that the stable facade does not expose.
- Treat unsupported AD, hardware, and promotion paths as fail-closed.

## stable facades

### `kuramoto_core`

```python
build_kuramoto_problem(K_nm, omega, metadata=None) -> KuramotoProblem
compile_hamiltonian(problem) -> SparsePauliOp
compile_dense_hamiltonian(problem) -> np.ndarray
compile_trotter_circuit(problem, time, trotter_steps=10, trotter_order=1) -> QuantumCircuit
compile_analog_program(problem, platform, duration, coupling_scale=1.0)
compile_hybrid_program(problem, platform, duration, ...)
measure_order_parameter(problem, statevector) -> tuple[float, float]
```

Validate an arbitrary symmetric Kuramoto coupling problem, attach serialisable
metadata, and compile the common Hamiltonian/circuit objects used by simulator,
witness, and hardware workflows. See [Kuramoto Core Facade](kuramoto_core_facade.md)
for the workflow page.

### `studio`

The Studio surface publishes QUANTUM capabilities and emits concrete evidence
bundles for existing committed artefacts:

```python
build_manifest()
build_federation_document()
write_federation_document(repo_root=None)
build_claim_ledger_bundles(rows_or_ledger=None, reference_validated_claim_ids=())
build_hardware_result_pack_bundles(manifest_path=None)
load_reference_validation_registry(path=DEFAULT_REFERENCE_VALIDATION_PATH)
measure_coverage_frontier_from_certifications(rows_or_ledger=None, registry=None)
validate_bundle(bundle)
validate_bundles(bundles)
verb_substrates()
evidence_axes(source)
build_xy_compile_recompute_unit(K_nm, omega, time, trotter_steps, trotter_order)
verify_xy_compile_recompute_unit(unit)
```

Use [Studio Federation](studio_federation.md) for the schema-A/schema-B workflow,
substrate axes, and claim-boundary rules.

### `bridge.scpn_upde_edge`

```python
build_paper27_scpn_upde_edge(time=0.1, trotter_steps=1, trotter_order=1) -> SCPNUPDEEdge
build_scpn_upde_edge(K_nm, omega, time=0.1, trotter_steps=1, trotter_order=1) -> SCPNUPDEEdge
validate_scpn_upde_edge_payload(payload) -> None
```

The edge schema is `knm.scpn-upde.v1`. It gives
`scpn-phase-orchestrator` a digest-locked `K_nm`/`omega` payload and Trotter
compile metadata while preserving the `computational-agreement` envelope. Do
not use this edge as hardware evidence or a canonical physics claim.

### `compiler.mlir`

```python
import numpy as np

from scpn_quantum_control import (
    CompilerADExecutableConfig,
    CompilerADTransformPlan,
    DifferentiableMLIRCompileConfig,
    MLIRCompileConfig,
    PhaseQNodeMLIRRuntimeExecutable,
    PrimitiveLoweringStatus,
    program_ad_interpolation_interp_derivative_rule,
    program_ad_stencil_gradient_derivative_rule,
    build_compiler_ad_transform_plan,
    compile_compiler_ad_transform_plan_to_mlir,
    compile_custom_derivative_rule_to_executable,
    compile_custom_derivative_rule_to_mlir,
    compile_kuramoto_to_mlir,
    compile_phase_qnode_circuit_to_mlir_runtime,
    compile_matrix_2x2_determinant_ad_to_native_llvm_jit,
    compile_matrix_2x2_eigenvalues_ad_to_native_llvm_jit,
    compile_matrix_2x2_eigensystem_ad_to_native_llvm_jit,
    compile_matrix_2x2_inverse_ad_to_native_llvm_jit,
    compile_matrix_2x2_solve_ad_to_native_llvm_jit,
    compile_matrix_frobenius_norm_squared_ad_to_native_llvm_jit,
    compile_matrix_matrix_product_ad_to_native_llvm_jit,
    compile_matrix_quadratic_form_ad_to_native_llvm_jit,
    compile_matrix_trace_ad_to_native_llvm_jit,
    compile_matrix_vector_product_ad_to_native_llvm_jit,
    compile_scalar_binary_elementwise_ad_to_native_llvm_jit,
    compile_scalar_quadratic_ad_to_native_llvm_jit,
    compile_scalar_unary_elementwise_ad_to_native_llvm_jit,
    compile_symmetric_2x2_cholesky_ad_to_native_llvm_jit,
    compile_vector_dot_ad_to_native_llvm_jit,
    compile_vector_squared_norm_ad_to_native_llvm_jit,
    compile_symmetric_2x2_eigenvalues_ad_to_native_llvm_jit,
    make_executable_ad_kernel_batching_rule,
    make_matrix_2x2_determinant_native_llvm_jit_primitive_transform,
    make_matrix_2x2_eigenvalues_native_llvm_jit_primitive_transform,
    make_matrix_2x2_inverse_native_llvm_jit_primitive_transform,
    make_matrix_2x2_solve_native_llvm_jit_primitive_transform,
    make_matrix_frobenius_norm_squared_native_llvm_jit_primitive_transform,
    make_matrix_matrix_product_native_llvm_jit_primitive_transform,
    make_matrix_quadratic_form_native_llvm_jit_primitive_transform,
    make_matrix_trace_native_llvm_jit_primitive_transform,
    make_matrix_vector_product_native_llvm_jit_primitive_transform,
    make_symmetric_2x2_cholesky_native_llvm_jit_primitive_transform,
    make_symmetric_2x2_eigenvalues_native_llvm_jit_primitive_transform,
    make_vector_dot_native_llvm_jit_primitive_transform,
    make_vector_squared_norm_native_llvm_jit_primitive_transform,
)

module = compile_kuramoto_to_mlir(
    problem,
    MLIRCompileConfig(time=0.4, trotter_steps=2, trotter_order=2),
)
module.text      # deterministic MLIR-style textual IR
module.sha256    # digest over module.text

diff_module = compile_custom_derivative_rule_to_mlir(
    rule,
    values,
    DifferentiableMLIRCompileConfig(),
)
kernel = compile_custom_derivative_rule_to_executable(
    rule,
    values,
    CompilerADExecutableConfig(),
)
kernel.jvp(values, tangent)

phase_runtime = compile_phase_qnode_circuit_to_mlir_runtime(phase_qnode, params)
phase_runtime.value(params)
phase_runtime.gradient(params)

interp_rule = program_ad_interpolation_interp_derivative_rule(
    sample_shape=(3,),
    xp=np.array([0.0, 1.0, 2.5, 4.0], dtype=np.float64),
    value_shape=(4,),
)
interp_rule.vjp(
    np.array([0.25, 1.75, 4.5, -1.0, 2.0, 0.5, 3.0], dtype=np.float64),
    np.ones(3, dtype=np.float64),
)

gradient_rule = program_ad_stencil_gradient_derivative_rule(
    source_shape=(2, 3),
    spacings=(np.array([0.0, 0.25, 1.0], dtype=np.float64),),
    axis=1,
    edge_order=1,
)
gradient_rule.vjp(
    np.arange(6.0, dtype=np.float64),
    np.ones(6, dtype=np.float64),
)
# Exact for fixed-shape, static-spacing first- and second-order stencils.
# Primitive batching maps only over non-differentiated outer axes.

native_kernel = compile_scalar_quadratic_ad_to_native_llvm_jit(
    rule,
    quadratic=3.0,
    linear=-2.0,
    constant=0.5,
    sample_values=values,
    config=CompilerADExecutableConfig(backend="native_llvm_jit"),
)
native_kernel.gradient(values)

native_unary_kernel = compile_scalar_unary_elementwise_ad_to_native_llvm_jit(
    rule,
    primitive="sin",
    sample_values=values,
    config=CompilerADExecutableConfig(backend="native_llvm_jit"),
)
native_unary_kernel.gradient(values)

native_binary_kernel = compile_scalar_binary_elementwise_ad_to_native_llvm_jit(
    rule,
    primitive="multiply",
    sample_values=np.array([1.5, -2.0], dtype=np.float64),
    config=CompilerADExecutableConfig(backend="native_llvm_jit"),
)
native_binary_kernel.gradient(np.array([1.5, -2.0], dtype=np.float64))

native_dot_kernel = compile_vector_dot_ad_to_native_llvm_jit(
    rule,
    dimension=2,
    sample_values=np.array([1.0, 2.0, -3.0, 4.0], dtype=np.float64),
    config=CompilerADExecutableConfig(backend="native_llvm_jit"),
)
native_dot_kernel.gradient(np.array([1.0, 2.0, -3.0, 4.0], dtype=np.float64))

native_norm_kernel = compile_vector_squared_norm_ad_to_native_llvm_jit(
    rule,
    dimension=3,
    sample_values=np.array([1.5, -2.0, 0.25], dtype=np.float64),
    config=CompilerADExecutableConfig(backend="native_llvm_jit"),
)
native_norm_kernel.gradient(np.array([1.5, -2.0, 0.25], dtype=np.float64))

native_matvec_kernel = compile_matrix_vector_product_ad_to_native_llvm_jit(
    rule,
    dimension=2,
    sample_values=np.array([2.0, -1.0, 0.5, 3.0, 1.5, -2.0], dtype=np.float64),
    config=CompilerADExecutableConfig(backend="native_llvm_jit"),
)
native_matvec_kernel.vjp(
    np.array([2.0, -1.0, 0.5, 3.0, 1.5, -2.0], dtype=np.float64),
    np.array([1.0, 1.0], dtype=np.float64),
)

native_matmul_kernel = compile_matrix_matrix_product_ad_to_native_llvm_jit(
    rule,
    dimension=2,
    sample_values=np.array([1.0, -2.0, 0.5, 3.0, 4.0, -1.0, 2.0, 0.25], dtype=np.float64),
    config=CompilerADExecutableConfig(backend="native_llvm_jit"),
)
native_matmul_kernel.jvp(
    np.array([1.0, -2.0, 0.5, 3.0, 4.0, -1.0, 2.0, 0.25], dtype=np.float64),
    np.array([0.2, -0.1, 0.3, 0.4, -0.5, 0.75, 0.25, -0.2], dtype=np.float64),
)

native_trace_kernel = compile_matrix_trace_ad_to_native_llvm_jit(
    rule,
    dimension=2,
    sample_values=np.array([2.0, -1.0, 0.5, 3.0], dtype=np.float64),
    config=CompilerADExecutableConfig(backend="native_llvm_jit"),
)
native_trace_kernel.gradient(np.array([2.0, -1.0, 0.5, 3.0], dtype=np.float64))

native_frobenius_kernel = compile_matrix_frobenius_norm_squared_ad_to_native_llvm_jit(
    rule,
    dimension=2,
    sample_values=np.array([2.0, -1.0, 0.5, 3.0], dtype=np.float64),
    config=CompilerADExecutableConfig(backend="native_llvm_jit"),
)
native_frobenius_kernel.gradient(np.array([2.0, -1.0, 0.5, 3.0], dtype=np.float64))

native_det_kernel = compile_matrix_2x2_determinant_ad_to_native_llvm_jit(
    rule,
    sample_values=np.array([2.0, -1.0, 0.5, 3.0], dtype=np.float64),
    config=CompilerADExecutableConfig(backend="native_llvm_jit"),
)
native_det_kernel.gradient(np.array([2.0, -1.0, 0.5, 3.0], dtype=np.float64))

native_matrix_eigen_kernel = compile_matrix_2x2_eigenvalues_ad_to_native_llvm_jit(
    rule,
    sample_values=np.array([2.0, 0.25, 0.75, 1.0], dtype=np.float64),
    config=CompilerADExecutableConfig(backend="native_llvm_jit"),
)
native_matrix_eigen_kernel.value(np.array([2.0, 0.25, 0.75, 1.0], dtype=np.float64))

native_matrix_eigensystem_kernel = compile_matrix_2x2_eigensystem_ad_to_native_llvm_jit(
    rule,
    sample_values=np.array([2.0, 0.25, 0.75, 1.0], dtype=np.float64),
    config=CompilerADExecutableConfig(backend="native_llvm_jit"),
)
native_matrix_eigensystem_kernel.value(
    np.array([2.0, 0.25, 0.75, 1.0], dtype=np.float64)
)

native_inverse_kernel = compile_matrix_2x2_inverse_ad_to_native_llvm_jit(
    rule,
    sample_values=np.array([2.0, -1.0, 0.5, 3.0], dtype=np.float64),
    config=CompilerADExecutableConfig(backend="native_llvm_jit"),
)
native_inverse_kernel.value(np.array([2.0, -1.0, 0.5, 3.0], dtype=np.float64))

native_solve_kernel = compile_matrix_2x2_solve_ad_to_native_llvm_jit(
    rule,
    sample_values=np.array([2.0, -1.0, 0.5, 3.0, 1.5, -2.0], dtype=np.float64),
    config=CompilerADExecutableConfig(backend="native_llvm_jit"),
)
native_solve_kernel.value(np.array([2.0, -1.0, 0.5, 3.0, 1.5, -2.0], dtype=np.float64))

native_cholesky_kernel = compile_symmetric_2x2_cholesky_ad_to_native_llvm_jit(
    rule,
    sample_values=np.array([4.0, 1.0, 3.0], dtype=np.float64),
    config=CompilerADExecutableConfig(backend="native_llvm_jit"),
)
native_cholesky_kernel.value(np.array([4.0, 1.0, 3.0], dtype=np.float64))

native_eigen_kernel = compile_symmetric_2x2_eigenvalues_ad_to_native_llvm_jit(
    rule,
    sample_values=np.array([2.0, 0.5, 3.0], dtype=np.float64),
    config=CompilerADExecutableConfig(backend="native_llvm_jit"),
)
native_eigen_kernel.value(np.array([2.0, 0.5, 3.0], dtype=np.float64))

native_quadratic_form_kernel = compile_matrix_quadratic_form_ad_to_native_llvm_jit(
    rule,
    dimension=2,
    sample_values=np.array([2.0, -1.0, 0.5, 3.0, 1.5, -2.0], dtype=np.float64),
    config=CompilerADExecutableConfig(backend="native_llvm_jit"),
)
native_quadratic_form_kernel.gradient(
    np.array([2.0, -1.0, 0.5, 3.0, 1.5, -2.0], dtype=np.float64)
)

native_batching_rule = make_executable_ad_kernel_batching_rule(native_det_kernel)

ad_plan = build_compiler_ad_transform_plan(custom_rule_registry)
ad_plan_module = compile_compiler_ad_transform_plan_to_mlir(ad_plan)
```

The MLIR compiler surface emits deterministic, auditable Kuramoto-XY IR with
explicit omega terms, coupling terms, Trotter parameters, resource counts, and
claim-boundary metadata. It also lowers exact custom derivative rules into a
deterministic differentiable-primitive MLIR-style interchange artifact carrying
parameter metadata, output values, exact custom Jacobian payloads, and resource
counts. `compile_custom_derivative_rule_to_executable()` adds an executable
compiler-backed AD boundary for exact custom primitive rules: it emits
deterministic MLIR provenance plus deterministic LLVM-style scalar-gradient
provenance for verified scalar-output kernels, binds normalized value/JVP/VJP
runtime kernels, exposes verified scalar-output `gradient()` execution through
VJP cotangent-one semantics, and verifies those kernels against the source rule
before returning. The executable snapshots the optional JVP/VJP callbacks once
at compilation, so its verified closures cannot drift if the source rule record
is subsequently replaced or tampered with. Missing transform directions remain
absent rather than becoming deferred runtime failures.
`compile_phase_qnode_circuit_to_mlir_runtime()` promotes the
registered local `PhaseQNodeCircuit` lowering from textual metadata to a
verified SCPN MLIR-runtime adapter with explicit dialect operation records,
runtime parameter shape/type checks, value/parameter-shift-gradient execution,
and a blocked interpreter-fallback success claim. Dialect metadata retains the
canonical serialized payload for `PauliTerm`, `SparsePauliHamiltonian`,
`PauliCovarianceObservable`, and `DenseHermitianObservable` instead of reducing
structured observables to display strings. It does not claim native
LLVM/JIT, provider, hardware, dynamic-circuit, or arbitrary-QNode compilation.
`run_enzyme_mlir_maturity_audit()` is the Enzyme/MLIR provider-exceedance gate:
it compiles and verifies a registered Phase-QNode through the SCPN MLIR-runtime
adapter, records the bounded in-process native LLVM/JIT support surface, probes
local `enzyme`, `opt`, `mlir-opt`, and `clang` commands only after resolving a
real executable and records version metadata when present, validates attached
native Enzyme execution evidence, validates an
attached MLIR/LLVM correctness artefact ID, validates the isolated benchmark
attachment against the Phase-QNode affinity artefact contract, and returns
hard-gap rows when the compiler stack or native Enzyme execution path is
unavailable. The audit remains non-promotional until successful native Enzyme
execution evidence, MLIR/LLVM correctness evidence, compiler-AD breadth
evidence derived from a raw `EnzymeMLIRCompilerADBreadthArtifact`, and a
promotion-ready `EnzymeMLIRBenchmarkAttachment` are attached together.
The affinity validator parses finite timing and host metadata, recomputes the
isolation verdict, and rejects recorded label, production-flag, or failure-list
contradictions; observation-mode validation never grants promotion readiness.
The 2026-06-16 committed evidence includes a bounded native LLVM Enzyme scalar
probe; it is not arbitrary-program AD, provider execution, hardware execution,
or performance evidence.
`make_program_ad_linalg_matrix_power_executable_lowering_rule()`
and `make_program_ad_linalg_multi_dot_executable_lowering_rule()` bind concrete
static linalg signatures to verified MLIR-runtime value/JVP kernels derived from
the direct derivative factories. Module-specific compiler tests cover registering
multiple concrete static linalg signatures in one compiler AD plan, including a
3x3 `matrix_power(..., 3)` kernel and a rectangular `multi_dot` chain, while
leaving LLVM/JIT and native-backend promotion fail-closed unless those separate
executable backends are verified. Rust Program AD value+gradient replay for
opcode-bearing static vector- and matrix-RHS `solve` output nodes and static
integer `matrix_power` output nodes is covered by the
bounded `program_ad_effect_ir.v1` replay boundary, not by this MLIR-runtime
lowering claim.
`compile_scalar_quadratic_ad_to_native_llvm_jit()` is the native executable
LLVM MCJIT backend for scalar quadratic primitives: it emits MLIR provenance,
generates LLVM IR for value, JVP, VJP, and gradient functions, verifies native
execution against the source derivative rule, and returns an executable kernel
with `backend="native_llvm_jit"`.
`compile_scalar_unary_elementwise_ad_to_native_llvm_jit()` extends the same
native execution boundary to scalar `sin`, `cos`, and `exp` elementwise
primitives using LLVM intrinsics for value and analytic derivative kernels.
`compile_scalar_binary_elementwise_ad_to_native_llvm_jit()` covers scalar
`add`, `subtract`, and `multiply` elementwise primitives with native value,
JVP, VJP, and two-component gradient kernels.
`compile_vector_dot_ad_to_native_llvm_jit()` emits dimension-specialised native
LLVM MCJIT kernels for vector dot products over concatenated `[x, y]` inputs,
with scalar value/JVP and full `[y, x]` VJP/gradient output.
`compile_vector_squared_norm_ad_to_native_llvm_jit()` covers nonlinear vector
reductions by compiling `sum(x_i**2)` with scalar value/JVP and exact
`2*x` VJP/gradient output.
`compile_matrix_vector_product_ad_to_native_llvm_jit()` adds vector-output
native linalg by compiling `A @ x` over row-major concatenated `[A, x]`
inputs with exact JVP and VJP output; `gradient()` remains fail-closed because
the public gradient helper is scalar-output only.
The optional `scpn_quantum_engine` Rust extension mirrors this smooth
matrix-vector primitive through `matrix_vector_product_value()`,
`matrix_vector_product_jvp()`, `matrix_vector_product_vjp()`, and
`matrix_vector_product_sum_gradient()`. The
`make_matrix_vector_product_native_llvm_jit_primitive_transform()` helper binds
that static dimension and `[A, x]` layout into the compiler registry with
shape, dtype, batching, native LLVM/JIT, and verified Rust PyO3 backend
metadata.
`compile_matrix_matrix_product_ad_to_native_llvm_jit()` extends native linalg
coverage to square `A @ B` over concatenated `[A, B]` inputs with exact
matrix-output JVP and VJP; `gradient()` remains fail-closed for the same
scalar-output boundary.
The optional `scpn_quantum_engine` Rust extension mirrors this smooth
matrix-matrix primitive through `matrix_matrix_product_value()`,
`matrix_matrix_product_jvp()`, `matrix_matrix_product_vjp()`, and
`matrix_matrix_product_sum_gradient()`. The
`make_matrix_matrix_product_native_llvm_jit_primitive_transform()` helper binds
the static dimension and left-then-right row-major layout into the compiler
registry with shape, dtype, batching, native LLVM/JIT, and verified Rust PyO3
backend metadata.
`compile_matrix_trace_ad_to_native_llvm_jit()` covers scalar-output matrix
reductions by compiling `trace(A)` over row-major matrix inputs with exact
identity-mask JVP, VJP, and gradient output.
`compile_matrix_frobenius_norm_squared_ad_to_native_llvm_jit()` covers
nonlinear scalar-output matrix reductions by compiling `sum(A_ij**2)` over
row-major matrix inputs with exact `2*A` JVP, VJP, and gradient output.
`compile_matrix_2x2_determinant_ad_to_native_llvm_jit()` adds a fixed-size
polynomial determinant primitive for row-major 2x2 matrices with exact
adjugate-gradient JVP, VJP, and gradient output.
The optional `scpn_quantum_engine` Rust extension mirrors this determinant
primitive through `matrix_2x2_determinant_value()`,
`matrix_2x2_determinant_jvp()`, `matrix_2x2_determinant_vjp()`, and
`matrix_2x2_determinant_gradient()`. The
`make_matrix_2x2_determinant_native_llvm_jit_primitive_transform()` helper
binds the determinant into the primitive registry with shape, dtype,
static-signature, batching, native LLVM/JIT, and verified Rust PyO3 metadata so
the planner clears the Rust backend hard gap only for that exact row-major 2x2
polynomial signature.
`compile_matrix_2x2_eigenvalues_ad_to_native_llvm_jit()` adds a bounded
real-simple nonsymmetric 2x2 spectral primitive over row-major matrix inputs
with exact closed-form eigenvalue, JVP, and VJP kernels; complex spectra,
repeated eigenvalues, and the public vector-output gradient helper remain
fail-closed.
The optional `scpn_quantum_engine` Rust extension mirrors this bounded
eigenvalue primitive through `matrix_2x2_eigenvalues_value()`,
`matrix_2x2_eigenvalues_jvp()`, `matrix_2x2_eigenvalues_vjp()`, and
`matrix_2x2_eigenvalues_sum_gradient()`. The
`make_matrix_2x2_eigenvalues_native_llvm_jit_primitive_transform()` helper
binds the same real-simple row-major 2x2 signature into the compiler registry
with shape, dtype, static-signature, batching, native LLVM/JIT, and verified
Rust PyO3 metadata. Complex spectra and repeated eigenvalues remain
fail-closed for both compiler and Rust backend claims.
`compile_matrix_2x2_eigensystem_ad_to_native_llvm_jit()` extends that native
spectral compiler lane to the bounded real-simple nonsymmetric 2x2 eigensystem
chart with exact closed-form eigenvalue/right-eigenvector value, JVP, and VJP
kernels; complex spectra, repeated eigenvalues, zero upper off-diagonal
eigenvector charts, and the public vector-output gradient helper remain
fail-closed.
The optional `scpn_quantum_engine` Rust extension now mirrors this bounded
eigensystem chart through `matrix_2x2_eigensystem_value()`,
`matrix_2x2_eigensystem_jvp()`, `matrix_2x2_eigensystem_vjp()`, and
`matrix_2x2_eigensystem_sum_gradient()` so the native compiler-AD lane has a
typed polyglot parity surface. The Rust path uses the same real-distinct and
upper off-diagonal chart boundary; it does not claim arbitrary eigensystem AD.
`make_matrix_2x2_eigensystem_native_llvm_jit_primitive_transform()` binds that
same bounded eigensystem primitive into the compiler registry with complete
shape, dtype, static-signature, batching, native LLVM/JIT, and verified Rust
PyO3 backend metadata. Rust backend readiness is signature-bound: the Rust
metadata must repeat the exact compiler static signature, list the exported
Rust value/JVP/VJP/sum-gradient functions, and carry verified parity
provenance before the planner clears the Rust backend hard gap. The planner
only clears the Rust backend hard gap for this explicit transform; all other
Rust differentiated backends remain fail-closed unless they provide their own
verified Rust metadata and lowering contract.
`compile_matrix_2x2_inverse_ad_to_native_llvm_jit()` adds a bounded
nonsingular row-major 2x2 inverse primitive with exact rational value, JVP,
and VJP kernels; singular matrices and the public vector-output gradient helper
remain fail-closed.
The optional `scpn_quantum_engine` Rust extension mirrors this inverse
primitive through `matrix_2x2_inverse_value()`, `matrix_2x2_inverse_jvp()`,
`matrix_2x2_inverse_vjp()`, and `matrix_2x2_inverse_sum_gradient()`. The
`make_matrix_2x2_inverse_native_llvm_jit_primitive_transform()` helper binds
the inverse into the primitive registry with the same nonsingular fail-closed
boundary, native LLVM/JIT lowering, primitive batching, and verified Rust PyO3
metadata. The Rust sum-gradient export is provenance for the vector-output
kernel; public `gradient()` remains scalar-output fail-closed.
`compile_matrix_2x2_solve_ad_to_native_llvm_jit()` adds a bounded nonsingular
row-major `A x = b` primitive over concatenated `[A, b]` inputs with exact
linear-solve value, JVP, and VJP kernels; singular matrices and the public
vector-output gradient helper remain fail-closed.
The optional `scpn_quantum_engine` Rust extension mirrors this solve primitive
through `matrix_2x2_solve_value()`, `matrix_2x2_solve_jvp()`,
`matrix_2x2_solve_vjp()`, and `matrix_2x2_solve_sum_gradient()`. The
`make_matrix_2x2_solve_native_llvm_jit_primitive_transform()` helper binds the
solve into the primitive registry with the same nonsingular fail-closed
boundary, native LLVM/JIT lowering, primitive batching, and verified Rust PyO3
metadata. The Rust sum-gradient export is provenance for the vector-output
kernel; public `gradient()` remains scalar-output fail-closed.
`compile_symmetric_2x2_cholesky_ad_to_native_llvm_jit()` adds a bounded
positive-definite symmetric factorisation primitive over upper-triangle
`[a00, a01, a11]` inputs with exact lower-triangle value, JVP, and VJP
kernels; non-positive-definite matrices and the public vector-output gradient
helper remain fail-closed.
The optional `scpn_quantum_engine` Rust extension mirrors this Cholesky
primitive through `symmetric_2x2_cholesky_value()`,
`symmetric_2x2_cholesky_jvp()`, `symmetric_2x2_cholesky_vjp()`, and
`symmetric_2x2_cholesky_sum_gradient()`. The
`make_symmetric_2x2_cholesky_native_llvm_jit_primitive_transform()` helper binds
the SPD Cholesky primitive into the registry with native LLVM/JIT lowering,
primitive batching, positive-definite fail-closed boundaries, and verified Rust
PyO3 metadata. The Rust sum-gradient export is provenance for the vector-output
kernel; public `gradient()` remains scalar-output fail-closed.
`compile_symmetric_2x2_eigenvalues_ad_to_native_llvm_jit()` adds a bounded
distinct-eigenvalue symmetric spectral primitive over upper-triangle
`[a00, a01, a11]` inputs with exact closed-form value, JVP, and VJP kernels;
repeated eigenvalues and the public vector-output gradient helper remain
fail-closed.
The optional `scpn_quantum_engine` Rust extension mirrors this symmetric
eigenvalue primitive through `symmetric_2x2_eigenvalues_value()`,
`symmetric_2x2_eigenvalues_jvp()`, `symmetric_2x2_eigenvalues_vjp()`, and
`symmetric_2x2_eigenvalues_sum_gradient()`. The
`make_symmetric_2x2_eigenvalues_native_llvm_jit_primitive_transform()` helper
binds the distinct-spectrum primitive into the registry with native LLVM/JIT
lowering, primitive batching, repeated-eigenvalue fail-closed boundaries, and
verified Rust PyO3 metadata. The Rust sum-gradient export is provenance for the
vector-output kernel; public `gradient()` remains scalar-output fail-closed.
`compile_matrix_quadratic_form_ad_to_native_llvm_jit()` extends native compiler
AD to rank-2 scalar linalg by compiling `x.T @ A @ x` over row-major
concatenated `[A, x]` inputs with exact matrix-entry gradients
`outer(x, x)` and vector gradients `(A + A.T) @ x`.
`make_matrix_quadratic_form_native_llvm_jit_primitive_transform()` binds that
same scalar energy primitive into the registry with one-call shape, dtype,
batching, MLIR-runtime, native LLVM/JIT, and Rust/PyO3 parity metadata. The
optional `scpn_quantum_engine` Rust extension mirrors the value, JVP, VJP, and
gradient helpers through `matrix_quadratic_form_value()`,
`matrix_quadratic_form_jvp()`, `matrix_quadratic_form_vjp()`, and
`matrix_quadratic_form_gradient()` with the same static
`primitive:quadratic_form;dimension:N;layout:matrix_then_vector` signature.
`make_matrix_trace_native_llvm_jit_primitive_transform()` binds the row-major
matrix-trace primitive into the registry with one-call shape, dtype, batching,
MLIR-runtime, native LLVM/JIT, and Rust/PyO3 parity metadata. The optional
Rust extension mirrors `trace(A)` through `matrix_trace_value()`,
`matrix_trace_jvp()`, `matrix_trace_vjp()`, and `matrix_trace_gradient()` with
the static `primitive:trace;dimension:N;layout:row_major` signature.
`make_matrix_frobenius_norm_squared_native_llvm_jit_primitive_transform()`
binds the row-major Frobenius-squared primitive into the registry with
one-call shape, dtype, batching, MLIR-runtime, native LLVM/JIT, and Rust/PyO3
parity metadata. The optional Rust extension mirrors `sum(A_ij**2)` through
`matrix_frobenius_norm_squared_value()`,
`matrix_frobenius_norm_squared_jvp()`,
`matrix_frobenius_norm_squared_vjp()`, and
`matrix_frobenius_norm_squared_gradient()` with the static
`primitive:frobenius_norm_squared;dimension:N;layout:row_major` signature.
`make_vector_squared_norm_native_llvm_jit_primitive_transform()` binds the
same squared-norm primitive into the registry with one-call shape, dtype,
batching, MLIR-runtime, native LLVM/JIT, and Rust/PyO3 parity metadata. The
optional Rust extension mirrors the value, JVP, VJP, and gradient helpers
through `vector_squared_norm_value()`, `vector_squared_norm_jvp()`,
`vector_squared_norm_vjp()`, and `vector_squared_norm_gradient()` with the
static `primitive:squared_norm;dimension:N` signature.
`make_vector_dot_native_llvm_jit_primitive_transform()` binds the bilinear
vector-dot primitive into the registry with one-call shape, dtype, batching,
MLIR-runtime, native LLVM/JIT, and Rust/PyO3 parity metadata. The optional
Rust extension mirrors `dot(x, y)` over concatenated `[x, y]` inputs through
`vector_dot_value()`, `vector_dot_jvp()`, `vector_dot_vjp()`, and
`vector_dot_gradient()` with the static
`primitive:dot;dimension:N;layout:x_then_y` signature.
`make_scalar_quadratic_native_llvm_jit_lowering_rule()` and
`make_scalar_unary_elementwise_native_llvm_jit_lowering_rule()` and
`make_scalar_binary_elementwise_native_llvm_jit_lowering_rule()` and
`make_vector_dot_native_llvm_jit_lowering_rule()` and
`make_vector_squared_norm_native_llvm_jit_lowering_rule()` and
`make_matrix_matrix_product_native_llvm_jit_lowering_rule()` and
`make_matrix_matrix_product_native_llvm_jit_primitive_transform()` and
`make_matrix_trace_native_llvm_jit_lowering_rule()` and
`make_matrix_frobenius_norm_squared_native_llvm_jit_lowering_rule()` and
`make_matrix_2x2_determinant_native_llvm_jit_lowering_rule()` and
`make_matrix_2x2_eigenvalues_native_llvm_jit_lowering_rule()` and
`make_matrix_2x2_eigensystem_native_llvm_jit_lowering_rule()` and
`make_matrix_2x2_inverse_native_llvm_jit_lowering_rule()` and
`make_matrix_2x2_solve_native_llvm_jit_lowering_rule()` and
`make_symmetric_2x2_cholesky_native_llvm_jit_lowering_rule()` and
`make_symmetric_2x2_eigenvalues_native_llvm_jit_lowering_rule()` and
`make_matrix_vector_product_native_llvm_jit_lowering_rule()` and
`make_matrix_vector_product_native_llvm_jit_primitive_transform()` and
`make_matrix_quadratic_form_native_llvm_jit_lowering_rule()` bind those native
backends to primitive registry lowering metadata when the primitive has the
matching static signature. Other primitive families remain fail-closed for
native LLVM/JIT until they provide their own verified lowering rule. This
surface does not claim LLVM/QIR lowering for unrelated primitives, cloud
submission, pulse compilation, or hardware execution.
`make_executable_ad_kernel_batching_rule()` binds a verified executable
compiler AD kernel into primitive-registry `vmap` dispatch. Its automatic mode
maps one-argument calls to `value` and two-argument calls to `jvp` or `vjp`
only when tangent and cotangent dimensions are unambiguous; equal input/output
dimensions require an explicit method selection and otherwise fail closed.
`build_compiler_ad_transform_plan()` converts registered primitive identities
into deterministic compiler AD transform metadata with explicit JVP/VJP/adjoint
intent, MLIR dialect operation names, primitive-specific batching-rule
presence, static-argument-rule presence, registry
lowering metadata, promoted static derivative factory/signature contracts,
promoted paired primitive nondifferentiability-policy, fail-closed boundary,
and boundary-policy contracts, executable MLIR-runtime availability when a
lowering rule is registered, and
fail-closed Rust/LLVM backend status. Its deterministic module metadata also
lists rule-coverage, JVP forward-readiness coverage, VJP reverse-readiness
coverage, batching-rule coverage, boundary-contracted policy/effect coverage,
aggregate boundary-contract primitive coverage, complete registry-contract primitive coverage,
reverse-contract primitive coverage, reverse-incomplete primitive identities,
adjoint-contract primitive coverage, adjoint-incomplete primitive identities,
transform-contract primitive coverage, transform-incomplete primitive identities,
native-backend contract coverage, native-backend incomplete primitive identities,
backend-specific Rust/LLVM/JIT contract coverage, backend-specific Rust/LLVM/JIT
incomplete primitive identities, backend-specific Rust/LLVM/JIT blocker
provenance maps, MLIR-runtime contract coverage, MLIR-runtime incomplete primitive identities,
MLIR-runtime blocker provenance maps, verified MLIR-runtime provenance coverage,
per-primitive readiness verdict metadata, aggregate readiness verdict counts,
per-primitive hard-gap queues, next hard-gap metadata, aggregate hard-gap counts,
per-hard-gap primitive reverse indexes,
global hard-gap priority ordering,
structured hard-gap frontier records,
boundary-policy coverage, MLIR-runtime lowering primitive
identities, and uncontracted primitive identities so derivative-only rules
cannot be mistaken for complete compiler contracts. Static program-AD array,
shape, elementwise, reduction, product, cumulative, and linalg contracts expose
MLIR metadata for direct derivative factories and fixed signatures; concrete
static linalg signatures can also bind optional verified MLIR-runtime lowering
rules, MLIR-runtime availability fails closed unless the primitive has a
registered lowering rule, and Rust native backend availability is recognized
only for primitives that carry verified Rust backend metadata with exact
static-signature parity and explicit Rust function metadata. LLVM/JIT native
backend availability is recognized only for primitives that carry verified
`native_llvm_jit` lowering metadata. Rust differentiated backend claims remain
fail-closed outside the bounded `rust_pyo3` eigenvalue, eigensystem, matrix-matrix,
quadratic-form, matrix-vector, matrix-trace, Frobenius-squared, vector squared-norm, and
vector-dot contracts until native Rust lowering is implemented for each
primitive.
`compile_compiler_ad_transform_plan_to_mlir()`
emits that plan as MLIR-style interchange; executable native LLVM/JIT
differentiated runtimes are marked executable only for verified native lowering
metadata, and native Rust differentiated runtime is marked available only when
the primitive includes verified Rust backend provenance.

### `control.realtime_runtime`

```python
from scpn_quantum_control import (
    CycleSample,
    RealtimeRuntimeConfig,
    RealtimeSLAConfig,
    SubMicrosecondTracker,
    VirtualRealtimeClock,
    evaluate_realtime_sla,
    run_realtime_control_loop,
)

clock = VirtualRealtimeClock()
config = RealtimeRuntimeConfig(sample_period_s=0.01, deadline_s=0.005)
result = run_realtime_control_loop(10, step_fn, config=config, clock=clock)
result.missed_deadlines
result.max_latency_s

sla = evaluate_realtime_sla(result, sla=RealtimeSLAConfig(max_latency_s=0.005))

tracker = SubMicrosecondTracker(target_rate_hz=100_000)
tracker.record(CycleSample(cycle_id=0, start_ns=0, end_ns=3_000, deadline_ns=5_000))
sub_us_report = tracker.report()
```

The runtime records scheduled start, actual start, finish time, latency, jitter,
deadline-miss state, and numeric metrics for fixed-period software control
loops. SLA helpers evaluate maximum and p95/p99 latency, maximum jitter, and
deadline-miss rate. The streaming tracker and `summarise_cycle_samples` batch
path report nanosecond timestamp telemetry with Rust/NumPy parity. The runtime
can use a monotonic wall clock or deterministic virtual clock. It is not an
intra-shot hardware-latency claim. See [Real-Time Runtime](realtime_runtime.md)
for timing definitions, failure semantics, acceleration dispatch, and measured
throughput context.

The complete public surface comprises the `RealtimeClock`,
`MonotonicRealtimeClock`, and `VirtualRealtimeClock` clock boundaries;
`RealtimeRuntimeConfig`, `RealtimeTickRecord`, `RealtimeRunResult`, and
`run_realtime_control_loop` fixed-period contracts; `RealtimeSLAConfig`,
`RealtimeSLAReport`, `evaluate_realtime_sla`, and `enforce_realtime_sla` SLA
contracts; and `CycleSample`, `SubMicrosecondReport`, `SubMicrosecondTracker`,
and `summarise_cycle_samples` high-rate telemetry contracts.

### `deployment.cloud_native`

```python
from scpn_quantum_control import CloudDeploymentSpec, ContainerResources
from scpn_quantum_control import generate_cloud_manifests

bundle = generate_cloud_manifests(
    CloudDeploymentSpec(
        name="scpn-qc",
        image="registry.example/scpn-quantum-control:0.10.0",
        command=("scpn-bench", "stable-core-contract-gate"),
        resources=ContainerResources(cpu="1000m", memory="1Gi"),
        env={"SCPN_EXECUTION_MODE": "offline"},
    )
)
bundle.files["deployment.yaml"]
bundle.files["docker-compose.yaml"]
```

Cloud-native deployment generation emits Kubernetes Deployment/Service and
Docker Compose manifests with resource limits, non-root execution,
read-only-root filesystem, no privilege escalation, and deterministic digests.
Secret-like environment variables are rejected. The generator does not read
credentials, create clusters, or contact cloud APIs.

### `hardware.hal`

```python
from scpn_quantum_control import (
    HardwareAbstractionLayer,
    LocalDeterministicSimulator,
    QuantumWorkload,
)

hal = HardwareAbstractionLayer.with_builtin_profiles()
profile = hal.profile("local_statevector")
hal.register_backend(LocalDeterministicSimulator(profile))

job = hal.submit(
    "local_statevector",
    QuantumWorkload(
        workload_id="demo",
        ir_format="mlir",
        program="module {}",
        n_qubits=4,
        shots=1024,
    ),
)
result = hal.result(job)
```

The HAL is the provider-neutral execution contract above the older descriptor
registry. Built-in profiles are metadata-only and do not import provider SDKs,
read credentials, open network sessions, or queue jobs. Cloud routes fail closed
unless a concrete adapter is injected and an approval token is supplied at
submission time.

Built-in route families cover IBM Quantum, IonQ direct, AWS Braket QPU and
managed-simulator routes, Azure Quantum QPU, emulator, and private-preview
routes, Quantinuum, Rigetti QCS, QuEra/Bloqade, IQM, Pasqal, OQC, D-Wave Leap,
qBraid IonQ, qBraid dynamic runtime, Strangeworks Compute, Quandela photonics,
and local simulator adapters.
Provider-specific SDK credentials, queue selection, pricing, and region policy
remain adapter responsibilities.

Aggregator/provider combinations are exposed separately from executable HAL
profiles through `built_in_aggregator_provider_routes()`. This keeps broad
broker catalogues explicit without duplicating runtime adapters: direct Braket
and Azure provider rows resolve to their specific HAL profiles, the direct IBM
Quantum row resolves to `ibm_quantum`, the direct D-Wave row resolves to
`dwave_leap`, the direct IonQ row resolves to `ionq_cloud`, the direct IQM row
resolves to `iqm_cloud`, the direct OQC row resolves to `oqc_cloud`, the direct
Pasqal row resolves to `pasqal_cloud`, the direct Quandela row resolves to
`quandela_cloud`, the direct Quantinuum row resolves to `quantinuum_cloud`, the
direct QuEra/Bloqade row resolves to `quera_bloqade`, the direct Rigetti row
resolves to `rigetti_qcs`, while dynamic qBraid and Strangeworks rows resolve
to `qbraid_runtime` and `strangeworks_compute` respectively. Use
`resolve_aggregator_provider_route()` when routing code needs a single
validated row plus the executable HAL profile for a requested aggregator,
provider, and IR format.
`aggregator_provider_optional_dependency_matrix()` adds the corresponding
offline SDK-import evidence for preflight checks before authenticated provider
capability probes or live submissions.
`probe_aggregator_provider_capability()` is the provider-neutral no-submit
contract for authenticated metadata probes: it resolves the broker route,
accepts only no-submit target snapshots, and returns ready/blocked/unknown
readiness decisions before any submission path is considered.
`snapshot_from_azure_target()`, `snapshot_from_braket_device()`,
`snapshot_from_dwave_solver()`, `snapshot_from_iqm_backend()`,
`snapshot_from_ionq_backend()`, `snapshot_from_oqc_target()`,
`snapshot_from_pasqal_target()`, `snapshot_from_qiskit_runtime_backend()`,
`snapshot_from_qbraid_device()`, `snapshot_from_quandela_processor()`,
`snapshot_from_quantinuum_backend()`, `snapshot_from_quera_bloqade()`,
`snapshot_from_rigetti_qcs()`, and `snapshot_from_strangeworks_backend()`
provide concrete no-submit adapters for
injected provider or broker SDK objects: they read declared target metadata,
route-supported IR formats, queue, limit, online, simulator, calibration, and
gate metadata without invoking submission APIs.
`build_openpulse_control_readiness()` extends this no-submit surface for
pulse-level control lanes by verifying OpenPulse-compatible IR and native
feature availability, then producing a calibration workflow dossier only when
the target metadata passes readiness gates.

## Advanced Module Reference

The following sections expose lower-level modules directly. Prefer the stable
facades above unless you specifically need a bridge adapter, solver class, or
subsystem implementation detail.

## bridge

### `knm_hamiltonian`

```python
knm_to_hamiltonian(K: np.ndarray, omega: np.ndarray) -> SparsePauliOp
```
Convert Knm coupling matrix and natural frequencies to XY Hamiltonian as Qiskit `SparsePauliOp`.
H = -\sum_{i<j} K_{ij}(X_iX_j + Y_iY_j) - \sum_i \omega_i Z_i$. Use when you need the
`SparsePauliOp` for circuit construction. For dense matrix operations, use `knm_to_dense_matrix`.

```python
knm_to_dense_matrix(K: np.ndarray, omega: np.ndarray, delta: float = 0.0) -> np.ndarray
```
Build dense XY Hamiltonian matrix (shape `2^n × 2^n`, complex). Uses Rust bitwise flip-flop
construction when `scpn_quantum_engine` is installed (10-50× faster than Qiskit for n≤10),
falls back to `knm_to_hamiltonian(...).to_matrix()`. Preferred for eigendecomposition, OTOC,
entanglement entropy, Krylov complexity, and any code that needs a numpy matrix.

```python
knm_to_sparse_matrix(K: np.ndarray, omega: np.ndarray, delta: float = 0.0) -> csc_matrix
```
Build sparse XY/XXZ Hamiltonian matrix in CSC format for large-scale memory-efficient simulation.

```python
knm_to_xxz_hamiltonian(K: np.ndarray, omega: np.ndarray, delta: float = 0.0) -> SparsePauliOp
```
XXZ Hamiltonian with anisotropy $\Delta$: H = -\sum_{i<j} K_{ij}(X_iX_j + Y_iY_j + \Delta Z_iZ_j) - \sum_i \omega_i Z_i$.
At $\Delta=0$: XY model (standard Kuramoto mapping). At $\Delta=1$: isotropic Heisenberg.

```python
knm_to_ansatz(K: np.ndarray, reps: int = 2, threshold: float = 0.01) -> QuantumCircuit
```
Build physics-informed ansatz: CZ entanglement only between pairs where `K[i,j] > threshold`.

```python
build_knm_paper27(L: int = 16, K_base: float = 0.45, K_alpha: float = 0.3) -> np.ndarray
```
Canonical {nm}$ coupling matrix from Paper 27 with exponential decay, calibration anchors, and cross-hierarchy boosts.

```python
build_kuramoto_ring(n: int, coupling: float = 1.0, omega: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]
```
Nearest-neighbour ring topology. Returns `(K, omega)`.

```python
OMEGA_N_16: np.ndarray  # 16 canonical frequencies (rad/s)
```

### `phase_artifact`

```python
LockSignatureArtifact(source_layer, target_layer, plv, mean_lag)
LayerStateArtifact(R, psi, lock_signatures={})
UPDEPhaseArtifact(layers, cross_layer_alignment, stability_proxy, regime_id, metadata={})
```

Helpers:

```python
UPDEPhaseArtifact.to_dict() -> dict
UPDEPhaseArtifact.to_json(indent=2) -> str
UPDEPhaseArtifact.from_dict(payload) -> UPDEPhaseArtifact
UPDEPhaseArtifact.from_json(payload) -> UPDEPhaseArtifact
```

### `orchestrator_adapter`

```python
PhaseOrchestratorAdapter.from_orchestrator_state(state, metadata=None) -> UPDEPhaseArtifact
PhaseOrchestratorAdapter.to_orchestrator_payload(artifact) -> dict
PhaseOrchestratorAdapter.to_scpn_control_telemetry(artifact) -> dict
PhaseOrchestratorAdapter.build_knm_from_binding_spec(binding_spec, zero_diagonal=False) -> np.ndarray
PhaseOrchestratorAdapter.build_omega_from_binding_spec(binding_spec, default_omega=1.0) -> np.ndarray
```

### `control_plasma_knm`

Compatibility bridge for `scpn-control` plasma-native Knm update.

```python
build_knm_plasma(mode="baseline", L=8, K_base=0.30, zeta_uniform=0.0, ..., repo_src=None) -> np.ndarray
build_knm_plasma_spec(...) -> dict  # {K, zeta, layer_names}
build_knm_plasma_from_config(R0, a, B0, Ip, n_e, ..., repo_src=None) -> np.ndarray
plasma_omega(L=8, repo_src=None) -> np.ndarray
```

### `sc_to_quantum`

```python
probability_to_angle(p: float) -> float  # p -> 2*arcsin(sqrt(p))
angle_to_probability(theta: float) -> float  # theta -> sin^2(theta/2)
bitstream_to_statevector(bits: np.ndarray) -> np.ndarray
measurement_to_bitstream(counts: dict, length: int) -> np.ndarray
```

### `spn_to_qcircuit`

```python
spn_to_circuit(W_in, W_out, thresholds) -> QuantumCircuit
```

## qsnn

### `dynamic_coupling.DynamicCouplingEngine`

```python
DynamicCouplingEngine(n_qubits, initial_K, omega, learning_rate=0.1, decay_rate=0.05)
    .step(dt: float) -> dict  # K_updated, correlation_matrix, statevector
    .run_coevolution(steps, dt) -> list[dict]
```
Quantum Hebbian Learning: macroscopic topology evolves according to microscopic quantum correlations.

### `qlif.QuantumLIFNeuron`

```python
QuantumLIFNeuron(v_rest=-70.0, v_threshold=-55.0, tau_mem=10.0, dt=1.0, n_shots=100)
    .step(input_current: float) -> int  # 0 or 1
    .get_circuit() -> QuantumCircuit
    .reset()
```

### `qsynapse.QuantumSynapse`

```python
QuantumSynapse(weight: float, w_min: float = 0.0, w_max: float = 1.0)
    .apply(circuit, pre_qubit, post_qubit)
    .effective_weight() -> float
```

### `qstdp.QuantumSTDP`

```python
QuantumSTDP(learning_rate: float = 0.01, shift: float = pi/2)
    .update(synapse, pre_measured, post_measured)
```

### `qlayer.QuantumDenseLayer`

```python
QuantumDenseLayer(n_neurons: int, n_inputs: int, weights: np.ndarray | None = None, spike_threshold: float = 0.5)
    .forward(input_values: np.ndarray) -> np.ndarray  # spike array (0/1)
    .get_weights() -> np.ndarray  # (n_neurons, n_inputs)
```

### `training.QSNNTrainer`

```python
QSNNTrainer(layer: QuantumDenseLayer, lr: float = 0.01, *, max_dense_gib: float | None = None)
    .parameter_shift_gradient(inputs, target) -> np.ndarray
    .train_epoch(X, y) -> float  # mean loss
    .train(X, y, epochs=10) -> list[float]  # loss history
    .train_with_diagnostics(X, y, epochs=10) -> QSNNTrainingRun
    .train_with_parameter_shift_descent(X, y, backend="statevector", max_steps=100) -> QSNNParameterShiftDescentRun
    .checkpoint() -> QSNNTrainingCheckpoint
    .restore(checkpoint) -> None
    .evaluate(X, y) -> QSNNEvaluation
```

Every forward pass simulates the layer densely, so the layer's qubit count
fixes a `2**n_qubits` statevector. Admission runs at construction and before each
forward-pass circuit is built, using the current layer size and process budget.
`DenseAllocationError` refuses an oversized state and its probability workspace;
two complex-vector equivalents cover the state plus real absolute-value/square
buffers. `max_dense_gib` overrides the budget for the lifetime of that trainer.
Replacing the layer does not reuse admission for its previous size.

The direct `QuantumDenseLayer.forward(input_values, *, max_dense_gib=None)` NumPy
path independently checks its statevector before allocation. It evolves in-place
and accumulates marginal probabilities without a full probability-vector copy.

`QSNNTrainer.parameter_shift_gradient()` delegates to the native
`scpn_quantum_control.differentiable` parameter-shift primitive. The training
demo is therefore no longer a separate manual-gradient implementation.
`train_with_diagnostics()` returns a structured `QSNNTrainingRun` with loss
history, monotonicity/best-loss diagnostics, sample count, learning rate, and
parameter-shift evaluation accounting.
`train_with_parameter_shift_descent()` connects QSNN full-batch MSE training to
the phase-native `parameter_shift_gradient_descent()` optimizer. The returned
`QSNNParameterShiftDescentRun` includes the optimizer trace, convergence
certificate, backend plan, sample count, parameter count, loss history, and
best loss. Hardware backends fail closed by default and restore the original
weights when planning or objective validation fails.

Training reads and writes no random state (`QSNN_RANDOMNESS`): forward passes
are exact statevectors and the gradients are deterministic, so the caller's
global NumPy generator is left untouched.

`checkpoint()` returns a `QSNNTrainingCheckpoint`: the exact synapse weights,
the learning rate (the whole state of the plain-descent optimiser), completed
epochs, loss history, and the training-data custody, meaning SHA-256 digests
of every training sample as the circuit encodes it and the raw training feature
box. A sample is digested after the encoder's clip to `[0, 1]`, with both signed
zeros merged, so rows the model cannot tell apart share one digest. `to_json()`
writes floats as `float.hex` under schema `qsnn_training_checkpoint.v2`;
`from_json()` refuses the earlier `v1` raw-byte digests, which cannot be
converted, and refuses any field with the wrong JSON type instead of coercing it. `restore()` on a trainer with the same layer shape
resumes exactly: two epochs, a checkpoint and two more equal four
uninterrupted epochs bit for bit.

`evaluate(X, y)` scores held-out data. It refuses any sample that encodes to
the same circuit as a training sample ("train/test overlap"), for example `1.2`
against a training `1.4`, also after a restore, and refuses
when no training data has been recorded. A sample with any feature outside
the training box is flagged as out of distribution and left out of
`in_distribution_loss`, which is `None` when every sample is flagged. The
claim boundary excludes physical fidelity, domain generalisation and
advantage.

## differentiable

Native scalar-objective autodiff surface. The core path has no PennyLane or JAX
runtime dependency; optional adapters expose JAX and PennyLane gradients when
those extras are installed.

```python
from scpn_quantum_control import (
    ArmijoLineSearchResult,
    CustomDerivativeCheckResult,
    CustomDerivativeRule,
    CustomDerivativeRegistry,
    DEFAULT_CUSTOM_DERIVATIVE_REGISTRY,
    DifferentiableOptimizer,
    DualNumber,
    FixedPointSensitivityResult,
    FisherConjugateGradientResult,
    FisherVectorProductResult,
    GradientCheckResult,
    HVPResult,
    HessianResult,
    ImplicitSensitivityResult,
    JVPResult,
    JacobianResult,
    LeastSquaresCovarianceResult,
    LevenbergMarquardtDampingUpdate,
    LevenbergMarquardtOptimizer,
    LevenbergMarquardtResult,
    LevenbergMarquardtStep,
    LevenbergMarquardtTrial,
    NaturalGradientOptimizationResult,
    NaturalGradientOptimizer,
    OptimizationResult,
    Parameter,
    ParameterBounds,
    ParameterShiftRule,
    PrimitiveIdentity,
    ReverseNode,
    ShotAllocationResult,
    SparseMatrixResult,
    StochasticGradientResult,
    VJPResult,
    allocate_parameter_shift_shots,
    armijo_backtracking_line_search,
    batch_complex_step_gradient,
    batch_custom_jacobian,
    batch_custom_jvp,
    batch_custom_vjp,
    batch_finite_difference_hvp,
    batch_finite_difference_jvp,
    batch_finite_difference_vjp,
    batch_value_and_parameter_shift_grad,
    batch_value_and_finite_difference_hvp,
    batch_value_and_finite_difference_jvp,
    batch_value_and_finite_difference_vjp,
    batch_value_and_complex_step_grad,
    batch_value_and_custom_jacobian,
    batch_value_and_custom_jvp,
    batch_value_and_custom_vjp,
    batch_vector_jacobian_product,
    check_custom_derivative_consistency,
    check_parameter_shift_consistency,
    complex_step_gradient,
    custom_derivative_rule_for,
    custom_gauss_newton_gradient,
    custom_jacobian,
    custom_jvp,
    custom_levenberg_marquardt_step,
    custom_vjp,
    dual_cos,
    dual_exp,
    dual_log,
    dual_sin,
    dense_to_sparse_matrix,
    empirical_fisher_conjugate_gradient,
    empirical_fisher_vector_product,
    evaluate_levenberg_marquardt_step,
    finite_difference_gradient,
    finite_difference_hessian,
    finite_difference_hvp,
    finite_difference_jacobian,
    finite_difference_jvp,
    finite_difference_vjp,
    forward_mode_gradient,
    gauss_newton_gradient,
    grad,
    hessian,
    huber_residual_weights,
    implicit_fixed_point_sensitivity,
    implicit_kkt_sensitivity,
    implicit_root_sensitivity,
    implicit_stationary_sensitivity,
    jacobian,
    least_squares_covariance,
    levenberg_marquardt_step,
    parameter_shift_gradient,
    parameter_shift_gradient_with_uncertainty,
    registered_custom_jacobian,
    registered_custom_jvp,
    registered_custom_vjp,
    register_custom_derivative_rule,
    reverse_cos,
    reverse_exp,
    reverse_log,
    reverse_mode_gradient,
    reverse_sin,
    soft_l1_residual_weights,
    sparse_empirical_fisher_metric,
    sparse_hessian,
    sparse_jacobian,
    update_levenberg_marquardt_damping,
    value_and_complex_step_grad,
    value_and_custom_jacobian,
    value_and_custom_jvp,
    value_and_custom_vjp,
    value_and_finite_difference_grad,
    value_and_finite_difference_hessian,
    value_and_finite_difference_hvp,
    value_and_finite_difference_jacobian,
    value_and_finite_difference_jvp,
    value_and_forward_mode_grad,
    value_and_grad,
    compile_whole_program_frontend,
    whole_program_grad,
    whole_program_value_and_grad,
    vmap,
    value_and_hessian,
    value_and_jacobian,
    value_and_parameter_shift_grad,
    value_and_reverse_mode_grad,
    vector_jacobian_product,
)

result = value_and_parameter_shift_grad(
    lambda theta: np.sin(theta[0]) + np.cos(theta[1]),
    [0.1, -0.2],
    parameters=[Parameter("theta"), Parameter("phi")],
)
result.value                # scalar objective value
result.gradient             # np.ndarray, same length as parameter vector
result.method               # "parameter_shift"

check = check_parameter_shift_consistency(
    lambda theta: np.sin(theta[0]),
    [0.3],
    tolerance=1e-5,
)
check.passed                # True when parameter shift matches finite difference

updated = DifferentiableOptimizer(learning_rate=0.01).step(
    [0.1, -0.2],
    result,
    bounds=[ParameterBounds(lower=-np.pi, upper=np.pi, periodic=True), ParameterBounds()],
    max_gradient_norm=10.0,
)

opt_result = DifferentiableOptimizer(learning_rate=0.05).minimize(
    lambda theta: 1.0 - np.cos(theta[0]),
    [0.3],
    gradient_method="parameter_shift",
    bounds=[ParameterBounds(lower=-np.pi, upper=np.pi, periodic=True)],
    max_gradient_norm=10.0,
    max_steps=100,
    gradient_tolerance=1e-8,
)
opt_result.reason            # "gradient_tolerance", "value_tolerance", or "max_steps"
opt_result.best_value        # lowest objective value observed

lm_result = LevenbergMarquardtOptimizer(damping=1e-3, max_steps=50).minimize(
    lambda theta: np.array([theta[0] - 1.0, 2.0 * (theta[1] + 0.5)]),
    [3.0, 1.5],
    bounds=[ParameterBounds(), ParameterBounds()],
    weight_fn=lambda residuals: soft_l1_residual_weights(residuals, scale=2.0),
)
lm_result.values             # final accepted parameter vector
lm_result.best_value         # lowest weighted residual objective observed
lm_result.accepted_history   # per-step LM trust-region acceptance flags
```

Available primitives:

```python
ArmijoLineSearchResult(values, value, step_size, direction, directional_derivative, accepted, evaluations, value_history, reason, parameter_names, trainable)
DualNumber(primal, tangent=0.0)
ReverseNode(primal)
Parameter(name: str, trainable: bool = True)
ParameterBounds(lower=None, upper=None, periodic=False)
ParameterShiftRule(shift: float = np.pi / 2, coefficient: float = 0.5, shifts=None, coefficients=None, frequencies=None)
FiniteShotSampleProvenance(sample_seed, shot_batch_id, source_class)
ParameterShiftSampleRecord(term_index, parameter_index, parameter_name, trainable, shift, coefficient, plus_value, minus_value, plus_variance, minus_variance, plus_shots, minus_shots, sample_seed, shot_batch_id, source_class, gradient_contribution, variance_contribution)
ShotAllocationResult(shots, predicted_standard_error, covariance, target_standard_error, total_shots, method, parameter_names, trainable)
QuantumGradientRejectedMethod(method, reasons, supported_if_requested)
QuantumGradientShotPolicy(finite_shot, requested_shots, planned_shots, defaulted, confidence_level, seed, reasons)
QuantumGradientMethodExplanation(capability, selected_plan, rejected_methods, shot_policy, fallback_path, requested_method, claim_boundary)
TapeGradientRecord(name, kind, plan, result, parameter_fingerprint, replay_fingerprint, contract_notes)
GradientTapeContractCheck(name, status, evidence, blocked_reason=None)
GradientTapeContractAuditResult(checks, passed, claim_boundary=GRADIENT_TAPE_CONTRACT_CLAIM_BOUNDARY)
SparseMatrixResult(row_indices, column_indices, values, shape, method, parameter_names, trainable)
FisherConjugateGradientResult(solution, residual_norm_history, iterations, converged, tolerance, damping, parameter_names, trainable)
FisherVectorProductResult(value, tangent, product, residual_projection, damping, method, evaluations, parameter_names, trainable)
GradientResult(value, gradient, method, shift, coefficient, evaluations, parameter_names, trainable)
StochasticGradientResult(value, gradient, standard_error, covariance, confidence_radius, shots, confidence_level, method, shift, coefficient, evaluations, parameter_names, trainable, records=(), claim_boundary=STOCHASTIC_PARAMETER_SHIFT_CLAIM_BOUNDARY, hardware_execution=False)
OptimizationResult(values, final_gradient, value_history, steps, converged, reason, best_values=None, best_value=None)
GradientCheckResult(reference, candidate, max_abs_error, l2_error, value_delta, tolerance, passed)
CustomDerivativeCheckResult(custom_jvp, custom_vjp, reference_jvp, reference_vjp, adjoint_inner_error, jvp_l2_error, vjp_l2_error, tolerance, passed)
CustomDerivativeRule(name, value_fn, jvp_rule=None, vjp_rule=None, parameter_names=(), trainable=())
HVPResult(value, hvp, tangent, method, step, evaluations, parameter_names, trainable)
JacobianResult(value, jacobian, method, step, evaluations, parameter_names, trainable)
JVPResult(value, jvp, tangent, method, step, evaluations, parameter_names, trainable)
HessianResult(value, hessian, method, step, evaluations, parameter_names, trainable)
ImplicitSensitivityResult(sensitivity, hessian, cross_derivative, damping, condition_number, method, parameter_names, trainable, hyperparameter_names)
FixedPointSensitivityResult(sensitivity, state_jacobian, parameter_jacobian, system_matrix, damping, condition_number, method, parameter_names, trainable, hyperparameter_names)
LeastSquaresCovarianceResult(covariance, standard_errors, residual_variance, degrees_of_freedom, condition_number, parameter_names, trainable)
NaturalGradientResult(base_gradient, metric, natural_gradient, damping, condition_number)
LevenbergMarquardtDampingUpdate(trial, next_damping, action)
LevenbergMarquardtResult(values, residual, value_history, damping_history, accepted_history, steps, converged, reason, best_values, best_value)
LevenbergMarquardtStep(gauss_newton, step, candidate_values, damping, predicted_reduction)
LevenbergMarquardtTrial(step_result, candidate_residual, candidate_value, actual_reduction, reduction_ratio, accepted)
NaturalGradientOptimizationResult(values, final_gradient, final_natural_gradient, value_history, gradient_norm_history, natural_step_norm_history, steps, converged, reason, best_values, best_value)
NaturalGradientOptimizer(learning_rate=0.01, damping=0.0, rcond=1e-12, max_step_norm=None)
VJPResult(value, cotangent, vjp, method, step, evaluations, parameter_names, trainable)
WeightedGradientResult(value, gradient, components, weights, method, evaluations, parameter_names, trainable)
armijo_backtracking_line_search(objective, values, gradient_result, direction, bounds=None, initial_step=1.0, contraction=0.5, sufficient_decrease=1e-4, max_steps=20) -> ArmijoLineSearchResult
parameter_shift_gradient(objective, values, parameters=None, rule=None) -> np.ndarray
value_and_parameter_shift_grad(objective, values, parameters=None, rule=None) -> GradientResult
multi_frequency_parameter_shift_rule(frequencies, shifts=None, max_condition=1e10) -> ParameterShiftRule
parameter_shift_gradient_with_uncertainty(plus_values, minus_values, plus_variances, minus_variances, plus_shots, minus_shots=None, *, sample_provenance=None, value=0.0, parameters=None, rule=None, confidence_level=0.95, confidence_z=1.959963984540054, failure_policy=None) -> StochasticGradientResult
allocate_parameter_shift_shots(plus_variances, minus_variances, target_standard_error, parameters=None, rule=None, min_shots=1, max_shots_per_evaluation=None) -> ShotAllocationResult
forward_mode_gradient(objective, values, parameters=None) -> np.ndarray
value_and_forward_mode_grad(objective, values, parameters=None) -> GradientResult
reverse_mode_gradient(objective, values, parameters=None) -> np.ndarray
value_and_reverse_mode_grad(objective, values, parameters=None) -> GradientResult
dual_sin(value) -> DualNumber
dual_cos(value) -> DualNumber
dual_exp(value) -> DualNumber
dual_log(value) -> DualNumber
reverse_sin(value) -> ReverseNode
reverse_cos(value) -> ReverseNode
reverse_exp(value) -> ReverseNode
reverse_log(value) -> ReverseNode
grad(objective, values, parameters=None, method="parameter_shift", rule=None, step=None) -> np.ndarray
value_and_grad(objective, values, parameters=None, method="parameter_shift", rule=None, step=None) -> GradientResult
whole_program_value_and_grad(objective, values, parameters=None, trace=True) -> WholeProgramADResult
compile_whole_program_frontend(objective) -> WholeProgramCompilerFrontendReport
whole_program_grad(objective, values, parameters=None, trace=True) -> np.ndarray
capture_whole_program_replay(result) -> WholeProgramReplayRecord
replay_whole_program(record, objective, *, max_execution_gib=None, deadline_monotonic=None, cancelled=None) -> WholeProgramReplayReport
WholeProgramReplayRecord.to_json() -> str
WholeProgramReplayRecord.from_json(text) -> WholeProgramReplayRecord
plan_quantum_gradient_estimator(occurrences, parameter_count, *, observable, calibration, shots=None, operations=()) -> QuantumGradientEstimatorPlan
execute_quantum_gradient_estimator(plan, objective, values, *, calibration, shots=None, parameters=None) -> GradientResult
vmap(function, in_axes=0, out_axes=0) -> callable
batch_parameter_shift_gradient(objectives, values, parameters=None, rule=None) -> np.ndarray
batch_value_and_parameter_shift_grad(objectives, values, parameters=None, rule=None) -> tuple[GradientResult, ...]
finite_difference_gradient(objective, values, parameters=None, step=1e-6) -> np.ndarray
value_and_finite_difference_grad(objective, values, parameters=None, step=1e-6) -> GradientResult
batch_value_and_finite_difference_grad(objectives, values, parameters=None, step=1e-6) -> tuple[GradientResult, ...]
complex_step_gradient(objective, values, parameters=None, step=1e-30) -> np.ndarray
custom_gauss_newton_gradient(rule, values, parameters=None, weights=None, damping=0.0, rcond=1e-12) -> NaturalGradientResult
custom_jacobian(rule, values, parameters=None) -> np.ndarray
value_and_custom_jacobian(rule, values, parameters=None) -> JacobianResult
custom_jvp(rule, values, tangent, parameters=None) -> np.ndarray
custom_vjp(rule, values, cotangent, parameters=None) -> VJPResult
value_and_complex_step_grad(objective, values, parameters=None, step=1e-30) -> GradientResult
value_and_custom_jvp(rule, values, tangent, parameters=None) -> JVPResult
value_and_custom_vjp(rule, values, cotangent, parameters=None) -> VJPResult
batch_complex_step_gradient(objectives, values, parameters=None, step=1e-30) -> np.ndarray
batch_custom_jvp(rule, values, tangents, parameters=None) -> np.ndarray
batch_value_and_custom_jvp(rule, values, tangents, parameters=None) -> tuple[JVPResult, ...]
batch_custom_vjp(rule, values, cotangents, parameters=None) -> np.ndarray
batch_value_and_custom_vjp(rule, values, cotangents, parameters=None) -> tuple[VJPResult, ...]
batch_custom_jacobian(rule, values, parameters=None) -> np.ndarray
batch_value_and_custom_jacobian(rule, values, parameters=None) -> tuple[JacobianResult, ...]
batch_value_and_complex_step_grad(objectives, values, parameters=None, step=1e-30) -> tuple[GradientResult, ...]
finite_difference_jacobian(objective, values, parameters=None, step=1e-6) -> np.ndarray
value_and_finite_difference_jacobian(objective, values, parameters=None, step=1e-6) -> JacobianResult
jacobian(objective, values, parameters=None, method="finite_difference", step=1e-6) -> np.ndarray
jacfwd(objective, values, parameters=None, method="finite_difference", step=1e-6) -> np.ndarray
jacrev(objective, values, parameters=None, method="finite_difference", step=1e-6) -> np.ndarray
value_and_jacfwd(objective, values, parameters=None, method="finite_difference", step=1e-6) -> JacobianResult
value_and_jacrev(objective, values, parameters=None, method="finite_difference", step=1e-6) -> JacobianResult
value_and_jacobian(objective, values, parameters=None, method="finite_difference", step=1e-6) -> JacobianResult
dense_to_sparse_matrix(matrix, parameter_names=None, trainable=None, method="dense_to_sparse", tolerance=0.0) -> SparseMatrixResult
sparse_jacobian(jacobian_result, tolerance=0.0) -> SparseMatrixResult
sparse_hessian(hessian_result, tolerance=0.0) -> SparseMatrixResult
sparse_empirical_fisher_metric(jacobian, weights=None, damping=0.0, tolerance=0.0) -> SparseMatrixResult
finite_difference_jvp(objective, values, tangent, parameters=None, step=1e-6) -> np.ndarray
value_and_finite_difference_jvp(objective, values, tangent, parameters=None, step=1e-6) -> JVPResult
batch_finite_difference_jvp(objective, values, tangents, parameters=None, step=1e-6) -> np.ndarray
batch_value_and_finite_difference_jvp(objective, values, tangents, parameters=None, step=1e-6) -> tuple[JVPResult, ...]
finite_difference_vjp(objective, values, cotangent, parameters=None, step=1e-6) -> VJPResult
batch_finite_difference_vjp(objective, values, cotangents, parameters=None, step=1e-6) -> np.ndarray
batch_value_and_finite_difference_vjp(objective, values, cotangents, parameters=None, step=1e-6) -> tuple[VJPResult, ...]
batch_vector_jacobian_product(jacobian, cotangents) -> tuple[VJPResult, ...]
vector_jacobian_product(jacobian, cotangent) -> VJPResult
finite_difference_hessian(objective, values, parameters=None, step=1e-4) -> np.ndarray
value_and_finite_difference_hessian(objective, values, parameters=None, step=1e-4) -> HessianResult
hessian(objective, values, parameters=None, method="finite_difference", step=1e-4) -> np.ndarray
value_and_hessian(objective, values, parameters=None, method="finite_difference", step=1e-4) -> HessianResult
implicit_stationary_sensitivity(hessian, cross_derivative, parameters=None, hyperparameter_names=None, damping=0.0, rcond=1e-12) -> ImplicitSensitivityResult
implicit_fixed_point_sensitivity(state_jacobian, parameter_jacobian, parameters=None, hyperparameter_names=None, damping=0.0, rcond=1e-12) -> FixedPointSensitivityResult
implicit_root_sensitivity(residual, state_jacobian, parameter_jacobian, solution, parameters, residual_tolerance=1e-10, rcond=1e-12) -> RootSensitivity
implicit_kkt_sensitivity(solution, objective_gradient, lagrangian_hessian, cross_derivative, constraint_values=None, constraint_jacobian=None, constraint_parameter_jacobian=None, multipliers=None, equality_values=None, equality_jacobian=None, equality_parameter_jacobian=None, equality_multipliers=None, kkt_tolerance=1e-9, active_tolerance=1e-7, rcond=1e-12) -> KktSensitivity
rk4_forward_sensitivity(rhs, state_jacobian, parameter_jacobian, initial_state, theta, final_time, steps, initial_sensitivity=None, event=None, divergence_bound=1e12) -> DiscreteSolverSensitivity
refine_solver_sensitivity(rhs, state_jacobian, parameter_jacobian, initial_state, theta, final_time, base_steps=16, refinements=4, tolerance=1e-8, order_tolerance=0.5, initial_sensitivity=None, event=None, divergence_bound=1e12) -> ContinuousSolverSensitivity
qualify_adaptive_dopri_gradient(initial_phases, omega, coupling, cotangent, final_time, rtols=(1e-6, 1e-8, 1e-10), atol_scale=1e-3, tolerance=1e-6) -> QualifiedAdaptiveGradient
qualify_delayed_sensitivity(history, omega, coupling, delay, final_time, base_steps_per_delay=4, refinements=4, tolerance=1e-6, order_tolerance=0.5) -> ContinuousSolverSensitivity
finite_difference_hvp(objective, values, tangent, parameters=None, step=1e-5) -> np.ndarray
value_and_finite_difference_hvp(objective, values, tangent, parameters=None, step=1e-5) -> HVPResult
batch_finite_difference_hvp(objective, values, tangents, parameters=None, step=1e-5) -> np.ndarray
batch_value_and_finite_difference_hvp(objective, values, tangents, parameters=None, step=1e-5) -> tuple[HVPResult, ...]
empirical_fisher_metric(jacobian, weights=None, damping=0.0) -> np.ndarray
empirical_fisher_conjugate_gradient(jacobian, rhs, weights=None, damping=1e-8, tolerance=1e-10, max_iterations=None) -> FisherConjugateGradientResult
empirical_fisher_vector_product(jacobian, tangent, weights=None, damping=0.0) -> FisherVectorProductResult
evaluate_levenberg_marquardt_step(objective, step_result, weights=None, acceptance_threshold=1e-4) -> LevenbergMarquardtTrial
gauss_newton_gradient(jacobian, weights=None, damping=0.0, rcond=1e-12) -> NaturalGradientResult
huber_residual_weights(residuals, delta=1.0, min_weight=0.0) -> np.ndarray
least_squares_covariance(jacobian, weights=None, residual_variance=None, damping=0.0, rcond=1e-12) -> LeastSquaresCovarianceResult
levenberg_marquardt_step(jacobian, values, weights=None, damping=1e-3, bounds=None, max_step_norm=None, rcond=1e-12) -> LevenbergMarquardtStep
custom_levenberg_marquardt_step(rule, values, parameters=None, weights=None, damping=1e-3, bounds=None, max_step_norm=None, rcond=1e-12) -> LevenbergMarquardtStep
soft_l1_residual_weights(residuals, scale=1.0, min_weight=0.0) -> np.ndarray
update_levenberg_marquardt_damping(trial, decrease_factor=1/3, increase_factor=2.0, min_damping=1e-12, max_damping=1e12, high_quality_ratio=0.75) -> LevenbergMarquardtDampingUpdate
check_parameter_shift_consistency(objective, values, parameters=None, rule=None, finite_difference_step=1e-6, tolerance=1e-5) -> GradientCheckResult
check_custom_derivative_consistency(rule, values, tangent, cotangent, parameters=None, finite_difference_step=1e-6, tolerance=1e-5) -> CustomDerivativeCheckResult
DifferentiableOptimizer(learning_rate=0.01).step(values, gradient_result, bounds=None, max_gradient_norm=None) -> np.ndarray
DifferentiableOptimizer(...).minimize(objective, initial_values, parameters=None, rule=None, gradient_method="parameter_shift", finite_difference_step=1e-6, bounds=None, max_gradient_norm=None, max_steps=100, gradient_tolerance=1e-8, value_tolerance=None) -> OptimizationResult
learn_couplings_from_observations(observation_model, target_observations, initial_couplings, n_nodes=None, edges=None, backend="statevector", rule=None, learning_rate=0.1, max_steps=100) -> CouplingLearningResult
verify_coupling_parameter_shift_gradient(observation_model, target_observations, couplings, n_nodes=None, edges=None, rule=None, finite_difference_step=1e-6, tolerance=1e-5) -> CouplingGradientVerificationResult
verify_parameter_shift_analytic_gradient(objective, analytic_gradient, values, rule=None, tolerance=1e-8) -> ParameterShiftAnalyticAgreement
run_differentiable_workflow_audit_suite(finite_shot_target_standard_error=0.02, coupling_learning_rate=0.35, coupling_max_steps=80, gradient_tolerance=1e-7) -> DifferentiableWorkflowAuditSuiteResult
run_finite_shot_gradient_uncertainty_audit(objective, initial_values, rule=None, plus_variances=0.04, minus_variances=0.04, target_standard_error=0.02, min_shots=64) -> FiniteShotGradientAuditResult
run_ml_framework_gradient_audit(objective=None, initial_values=None, rule=None, tolerance=1e-8, pennylane_gradient=None) -> MLFrameworkGradientAuditSuiteResult
run_parameter_shift_audit_suite(objective, analytic_gradient, initial_values, rule=None, finite_difference_step=1e-6, finite_difference_tolerance=1e-5, analytic_tolerance=1e-8, learning_rate=0.35, max_steps=80) -> DifferentiableQuantumAuditReport
run_known_phase_gradient_audit(initial_values=None, learning_rate=0.35, max_steps=80) -> DifferentiableQuantumAuditReport
run_phase_gradient_benchmark_suite(learning_rate=0.35, max_steps=100, finite_difference_step=1e-6, finite_difference_tolerance=1e-5, analytic_tolerance=1e-9) -> PhaseGradientBenchmarkSuiteResult
parameter_shift_gradient_descent(objective, initial_params, parameters=None, rule=None, backend="statevector", learning_rate=0.1, max_steps=100, gradient_tolerance=1e-8, value_tolerance=None) -> ParameterShiftTrainingResult
validate_parameter_shift_training(result, gradient_tolerance=None, target_value=None, target_value_tolerance=1e-8, min_decrease=None) -> ParameterShiftTrainingCertificate
NaturalGradientOptimizer(...).minimize(objective, initial_values, metric_fn, parameters=None, rule=None, gradient_method="parameter_shift", finite_difference_step=1e-6, bounds=None, max_steps=100, gradient_tolerance=1e-8, step_tolerance=1e-8, value_tolerance=None) -> NaturalGradientOptimizationResult
LevenbergMarquardtOptimizer(...).minimize(objective, initial_values, parameters=None, bounds=None, weight_fn=None, rcond=1e-12) -> LevenbergMarquardtResult
is_jax_autodiff_available() -> bool
jax_value_and_grad(objective, values) -> tuple[float, np.ndarray]
is_phase_jax_available() -> bool
jax_parameter_shift_value_and_grad(objective, values, jit=False, parameters=None, rule=None) -> PhaseJAXParameterShiftResult
plan_jax_cloud_validation_batch(runner="jarvislabs", accelerator_backend="cuda") -> PhaseJAXCloudValidationRunSpec
run_jax_phase_qnode_lowering_matrix() -> PhaseJAXPhaseQNodeLoweringMatrixResult
run_jax_nested_transform_algebra_audit(features, labels, params_batch, params_pytree, tolerance=1e-6) -> PhaseJAXNestedTransformAlgebraResult
run_jax_maturity_audit(features, labels, params, params_batch, params_pytree, tolerance=1e-6) -> PhaseJAXMaturityAuditResult
build_enzyme_mlir_benchmark_attachment(*, validation, required_breadth_cases, claim_boundary) -> EnzymeMLIRBenchmarkAttachment
build_enzyme_mlir_compiler_ad_breadth_artifact(*, artifact_id, cases, isolated_benchmark_evidence, claim_boundary) -> EnzymeMLIRCompilerADBreadthArtifact
build_enzyme_mlir_compiler_ad_breadth_evidence(*, artifact_id, cases, transform_modes, frontend_languages, isolated_benchmark_artifact_id, max_abs_error, runtime_seconds, claim_boundary) -> EnzymeMLIRCompilerADBreadthEvidence
build_enzyme_mlir_compiler_ad_breadth_gap_artifact(*, artifact_id, observed_cases, isolated_benchmark_evidence, default_transform_modes=("forward", "reverse", "jvp", "vjp"), default_frontend_language="mlir", missing_case_failure_class="missing_case_evidence", missing_case_setup_instructions="Attach raw Enzyme/MLIR compiler-AD case evidence before promotion.", claim_boundary="bounded Enzyme/MLIR compiler-AD breadth artifact; missing cases remain explicit hard gaps") -> EnzymeMLIRCompilerADBreadthArtifact
render_enzyme_mlir_compiler_ad_breadth_artifact_markdown(artifact) -> str
write_enzyme_mlir_compiler_ad_breadth_artifact(output_dir, artifact) -> EnzymeMLIRCompilerADBreadthArtifactFiles
run_enzyme_mlir_maturity_audit(circuit=None, parameters=None, *, toolchain_probe=None, version_probe=None, isolated_benchmark_artifact_id=None, isolated_benchmark_evidence=None, native_enzyme_execution_artifact_id=None, native_enzyme_execution_evidence=None, mlir_llvm_correctness_artifact_id=None, compiler_ad_breadth_evidence=None, compiler_ad_breadth_artifact=None) -> EnzymeMLIRMaturityAuditResult
is_phase_pennylane_available() -> bool
check_pennylane_parameter_shift_agreement(objective, pennylane_gradient, values, tolerance=1e-6, parameters=None, rule=None) -> PennyLaneGradientAgreementResult
run_pennylane_plugin_matrix(provider_execution_artifact=None, provider_gradient_parity_artifact=None, hardware_execution_artifact=None, provider_evidence_bundle=None, evidence_freshness_as_of_utc="2026-06-27T00:00:00Z") -> PennyLanePluginMatrixResult
run_pennylane_maturity_audit(objective, pennylane_objective, pennylane_gradient, values, circuit, phase_qnode_values, import_tape=None, device_name="default.qubit", shots=None, interface="autograd", diff_method="parameter-shift", value_tolerance=1e-8, gradient_tolerance=1e-6, parameters=None, rule=None, provider_execution_artifact=None, provider_gradient_parity_artifact=None, hardware_execution_artifact=None, provider_evidence_bundle=None, evidence_freshness_as_of_utc="2026-06-27T00:00:00Z") -> PennyLaneMaturityAuditResult
build_qiskit_runtime_qpu_execution_artifact(*, artifact_id, provider_name, primitive_name, backend_name, job_id, session_id, circuit_fingerprint, observable_fingerprint, parameter_digest, result_digest, metadata_digest, transpiled_circuit_digest, live_execution_ticket, backend_allowlist_id, shot_budget_id, runtime_session_mode, shots) -> QiskitRuntimeQPUExecutionArtifact
build_qiskit_provider_gradient_workflow_artifact(*, artifact_id, provider_name, backend_name, job_id, primitive_name, gradient_method, circuit_fingerprint, observable_fingerprint, parameter_digest, gradient_digest, metadata_digest, shots, parameter_count, gradient_dimension, hardware_execution, live_ticket_id, method_metadata=None, claim_boundary="qiskit_provider_gradient_workflow_capture") -> QiskitProviderGradientWorkflowArtifact
build_qiskit_runtime_qpu_provider_evidence_bundle(*, artifact_id, runtime_qpu_execution_artifact, raw_count_replay_artifact, calibration_comparison_artifact, captured_at_utc, valid_until_utc, isolated_benchmark_artifact_id=None) -> QiskitRuntimeQPUProviderEvidenceBundle
run_qiskit_maturity_audit(circuit, observable, parameters, values, shots, rule=None, shift=1.5707963267948966, confidence_level=0.95, confidence_z=1.959963984540054, provider_preparation_audit=None, runtime_primitive_artifact=None, runtime_qpu_execution_artifact=None, raw_count_replay_artifact=None, calibration_comparison_artifact=None, qpu_provider_evidence_bundle=None, provider_gradient_workflow_artifacts=None, evidence_freshness_as_of_utc="2026-06-27T00:00:00Z") -> QiskitMaturityAuditResult
run_differentiable_provider_hardware_safety_audit(*, live_execution_ticket=None, raw_count_replay_artifact_id=None, calibration_snapshot_artifact_id=None, statevector_comparison_artifact_id=None, isolated_benchmark_artifact_id=None) -> DifferentiableProviderHardwareSafetyAuditResult
build_registered_phase_qnode_circuit(n_qubits, operations, observable, max_depth=None, max_operations=None) -> PhaseQNodeRegisteredCircuitSpec
build_phase_qnode_template(name, n_qubits, n_layers=1, entangler="chain", observable=None) -> PhaseQNodeTemplateSpec
build_sparse_ising_chain_hamiltonian(n_qubits, x_field=0.0, z_field=0.0, zz_coupling=1.0, periodic=False) -> SparsePauliHamiltonian
phase_qnode_depth_profile(circuit) -> PhaseQNodeDepthProfile
registered_phase_qnode_decompositions() -> tuple[str, ...]
registered_phase_qnode_noise_channels() -> tuple[str, ...]
decompose_phase_qnode_controlled_gate(operation) -> tuple[PhaseQNodeOperation, ...]
phase_qnode_gradient_support_report(circuit, parameters) -> PhaseQNodeSupportReport
phase_qnode_metric_support_report(circuit, parameters) -> PhaseQNodeSupportReport
phase_qnode_computational_basis_fisher_support_report(circuit, parameters, min_probability=1e-15) -> PhaseQNodeSupportReport
phase_qnode_density_support_report(circuit, parameters) -> PhaseQNodeSupportReport
execute_phase_qnode_density_matrix(circuit, parameters) -> PhaseQNodeDensityExecutionResult
build_pennylane_qnode_from_phase_qnode(circuit, device_name="default.qubit", shots=None, interface="autograd", diff_method="parameter-shift") -> PennyLaneQNodeConversionResult
check_pennylane_phase_qnode_round_trip(circuit, values, device_name="default.qubit", shots=None, interface="autograd", diff_method="parameter-shift", value_tolerance=1e-8, gradient_tolerance=1e-6) -> PennyLaneRoundTripResult
is_phase_torch_available() -> bool
torch_parameter_shift_value_and_grad(objective, values, parameters=None, rule=None) -> PhaseTorchParameterShiftResult
torch_bounded_qnn_value_and_grad(features, labels, params, tolerance=1e-6) -> PhaseTorchQNNGradientResult
torch_autograd_qnn_value_and_grad(features, labels, params, tolerance=1e-6) -> PhaseTorchAutogradQNNGradientResult
torch_autograd_function_qnn_loss(features, labels, params, tolerance=1e-6) -> torch.Tensor
run_torch_autograd_function_audit(features, labels, initial_params, learning_rate=0.05, tolerance=1e-6) -> PhaseTorchAutogradFunctionResult
run_torch_func_compatibility_audit(features, labels, params, params_batch, tolerance=1e-6) -> PhaseTorchFuncCompatibilityResult
run_torch_compile_compatibility_audit(features, labels, params, tolerance=1e-6, fullgraph=True, dynamic=False) -> PhaseTorchCompileCompatibilityResult
torch_bounded_qnn_module(features, labels, initial_params, trainable=True) -> torch.nn.Module
torch_bounded_qnn_layer(features, labels, initial_params, trainable=True) -> torch.nn.Module
run_torch_module_wrapper_audit(features, labels, initial_params, tolerance=1e-6) -> PhaseTorchModuleWrapperAuditResult
validate_torch_bounded_qnn_state_dict(module, state_dict) -> PhaseTorchModuleStateValidationResult
run_torch_module_state_audit(features, labels, initial_params, learning_rate=0.05, tolerance=1e-6) -> PhaseTorchModuleStateAuditResult
run_torch_module_device_state_audit(features, labels, initial_params, target_devices=("cpu", "cuda"), tolerance=1e-6) -> PhaseTorchDeviceStateAuditResult
run_torch_module_checkpoint_audit(features, labels, initial_params, checkpoint_path=None, learning_rate=0.05, tolerance=1e-6) -> PhaseTorchCheckpointAuditResult
run_torch_long_lived_checkpoint_matrix(features, labels, initial_params, checkpoint_path=None, replay_count=2, learning_rate=0.05, tolerance=1e-6) -> PhaseTorchCheckpointMatrixResult
run_torch_module_export_audit(features, labels, initial_params, export_path, tolerance=1e-6) -> PhaseTorchExportAuditResult
run_torch_export_shape_matrix(export_dir, scenarios=None, tolerance=1e-6) -> PhaseTorchExportShapeMatrixResult
run_torch_dynamic_shape_export_audit(export_path, replay_cases=None, initial_params=None, tolerance=1e-6) -> PhaseTorchDynamicShapeExportResult
run_torch_aot_autograd_export_audit(features, labels, initial_params, artifact_dir, tolerance=1e-6) -> PhaseTorchAOTAutogradExportResult
run_torch_training_loop_audit(features, labels, initial_params, learning_rate=0.1, steps=4, tolerance=1e-6, fullgraph=True, dynamic=False) -> PhaseTorchTrainingLoopAuditResult
run_torch_training_loop_matrix(scenarios=None, tolerance=1e-6) -> PhaseTorchTrainingLoopMatrixResult
run_torch_phase_qnode_lowering_matrix() -> PhaseTorchPhaseQNodeLoweringMatrixResult
torch_phase_qnode_compile_audit(circuit, params, tolerance=1e-6, fullgraph=False, dynamic=False) -> PhaseTorchPhaseQNodeCompileResult
plan_torch_cloud_validation_batch(runner="jarvislabs", accelerator_backend="cuda") -> PhaseTorchCloudValidationRunSpec
run_torch_maturity_audit(features, labels, params, params_batch, tolerance=1e-6, fullgraph=True, dynamic=False, live_overlay_artifact_path=None) -> PhaseTorchMaturityAuditResult
is_phase_tensorflow_available() -> bool
tensorflow_parameter_shift_value_and_grad(objective, values, parameters=None, rule=None) -> PhaseTensorFlowParameterShiftResult
run_tensorflow_gradient_tape_compatibility_audit(features, labels, params, tolerance=1e-6) -> PhaseTensorFlowGradientTapeCompatibilityResult
run_tensorflow_function_compatibility_audit(features, labels, params, tolerance=1e-6) -> PhaseTensorFlowFunctionCompatibilityResult
run_tensorflow_xla_compatibility_audit(features, labels, params, tolerance=1e-6) -> PhaseTensorFlowXLACompatibilityResult
tensorflow_bounded_qnn_keras_layer(features, labels, initial_params, trainable=True) -> tf.keras.layers.Layer
run_tensorflow_keras_layer_wrapper_audit(features, labels, initial_params, tolerance=1e-6) -> PhaseTensorFlowKerasLayerWrapperAuditResult
run_tensorflow_phase_qnode_lowering_matrix() -> PhaseTensorFlowPhaseQNodeLoweringMatrixResult
run_tensorflow_maturity_audit(features, labels, params, tolerance=1e-6) -> PhaseTensorFlowMaturityAuditResult
natural_gradient(gradient_result, metric, damping=0.0, rcond=1e-12) -> NaturalGradientResult
weighted_gradient_sum(components, weights, method="weighted_sum") -> WeightedGradientResult
```

All native and optional-adapter inputs are fail-closed real-numeric boundaries:
parameter arrays, objective return values, optimiser learning rates,
parameter-shift rules, JAX objective values, phase JAX host-callback gradients,
PennyLane agreement gradients, PyTorch/TensorFlow tensor-bridge gradients,
TensorFlow `GradientTape`/`tf.function`/XLA/Keras bridge gradients, and gradients reject strings,
booleans, object arrays, complex values, shape
mismatches, and non-finite numbers before training or hardware-adapter code
consumes them.
`DifferentiableOptimizer.minimize()` is deliberately bounded: it records scalar
objective history, preserves non-trainable parameters, and exits only through
explicit gradient tolerance, optional value tolerance, or `max_steps`.
`learn_couplings_from_observations()` learns symmetric zero-diagonal oscillator
coupling matrices from parameter-shift-compatible observation models. It
returns `CouplingLearningResult` with learned matrix, static edge list,
target/predicted observations, residuals, optimizer trace, convergence
certificate, backend plan, and an explicit claim boundary rejecting arbitrary
classical regression and default hardware execution.
`verify_coupling_parameter_shift_gradient()` compares the coupling objective's
parameter-shift gradient against an independent central finite-difference
reference for small smooth observation models. Its certificate records both
gradient vectors, absolute-error vector, maximum error, evaluation counts,
edge provenance, and a claim boundary excluding discontinuous, shot-noisy,
hardware-only, or arbitrary regression models.
`run_parameter_shift_audit_suite()` packages reviewer-facing gradient evidence
into one report: parameter-shift versus central finite-difference agreement,
parameter-shift versus caller-supplied analytic gradient agreement, and
parameter-shift gradient-descent convergence with a training certificate.
`run_known_phase_gradient_audit()` is the built-in deterministic phase-rotation
benchmark for onboarding, CI, and paper evidence tables. It intentionally
excludes discontinuous objectives, stochastic hardware shots, arbitrary
regressors, and undeclared generator spectra.
`run_phase_gradient_benchmark_suite()` expands this into a deterministic
multi-case conformance suite covering single-frequency phase rotations,
multi-frequency rotations with a declared shift rule, and a coupled pair phase
loss. Its aggregate result reports per-case audit reports, worst gradient
error, best objective values, unsupported scenarios, and an explicit boundary
that this is not a blanket hardware or arbitrary-program AD certificate.
`plan_generalised_parameter_shift()` records per-parameter finite generator
spectra, `value_and_generalised_parameter_shift_grad()` evaluates the declared
plus/minus shifts for exact local scalar-objective gradients, and
`estimate_generalised_parameter_shift_shot_noise()` propagates materialised
shifted means, variances, shot counts, provenance, and confidence-policy
status into a stochastic envelope. These functions require declared spectra
and caller-supplied samples; they do not infer opaque generators, submit
provider jobs, execute hardware, or promote benchmark evidence.
`run_finite_shot_gradient_uncertainty_audit()` verifies stochastic
parameter-shift uncertainty propagation for deterministic shifted expectation
values with declared plus/minus variances and planned shot budgets. It records
the deterministic gradient, stochastic gradient, standard errors, confidence
radii, shot allocation, containment flags, and explicit non-claims for live
hardware sampling, detector drift, and queue calibration.
`run_differentiable_workflow_audit_suite()` aggregates the supported
differentiable-programming evidence lanes into one report: phase-gradient
conformance, finite-shot uncertainty containment, coupling-gradient
verification, and parameter-shift coupling training. It is the recommended
single-call audit for release notes and reviewer evidence, while explicitly
excluding arbitrary Python reverse-mode AD, live provider calibration, dynamic
circuit topology, and mutation-heavy program IR semantics.
`build_synchronisation_objective()` composes local analytic losses for the
global Kuramoto order parameter, pairwise phase-locking, and disjoint
cluster-synchronisation targets. The individual term builders
`kuramoto_order_parameter_target_term()`, `phase_locking_target_term()`, and
`cluster_synchronisation_target_term()` expose exact gradients checked against
finite differences. They operate on explicit phase vectors and do not submit
provider jobs, sample hardware, promote benchmark evidence, or claim ownership
of the standalone `oscillatools` Kuramoto package surface.
`run_ml_framework_gradient_audit()` records optional JAX, PyTorch, TensorFlow,
and PennyLane parity status against the native parameter-shift gradient. It
executes adapters only when their dependencies are importable, records
unavailable dependencies fail-closed, and marks PennyLane as blocked unless a
caller-supplied QNode gradient callable is provided. This is parity evidence,
not a full accelerator, autograd graph, or framework-native training-loop
certificate.
`build_pennylane_qnode_from_phase_qnode()` and
`run_pennylane_maturity_audit()` preserve PennyLane plugin breadth while
failing closed before `qml.device(...)` for unsafe device/interface/diff
metadata, undocumented generated-QNode interface or diff-method aliases, and
non-coercive shot metadata: `shots=None` is analytic mode and finite-shot mode
requires an explicit positive integer, not a boolean, float, or numeric string.
Provider-plugin execution artefacts use the same shot-count
boundary, must identify provider-plugin execution in `execution_mode`, must
carry explicit PennyLane `interface`, `diff_method`, and `shot_policy` metadata,
must use canonical PennyLane interfaces (`auto`, `autograd`, `jax`, `tf`,
`torch`) and documented QNode diff methods (`adjoint`, `backprop`, `best`,
`device`, `finite-diff`, `hadamard`, `parameter-shift`, `spsa`) instead of
undocumented aliases, and must keep
`shot_policy="analytic"` paired with `shots=None` or `shot_policy="finite_shot"`
paired with a positive shot count. Provider execution evidence still does not
promote provider-gradient or hardware execution.
Provider-plugin gradient parity artefacts are a separate evidence boundary:
they must match the provider execution artefact identity, backend, circuit
fingerprint, PennyLane interface, diff method, and shot policy, carry SHA-256
gradient digests, and prove `max_abs_error <= tolerance` before the plugin
matrix marks
`provider_plugin_gradient_parity` as passed.
Hardware-plugin execution artefacts are also separate: they require a live
execution ticket, provider allowlist, shot-budget ID, hardware evidence ID,
raw-count and calibration digests, calibration capture/expiry timestamps,
positive integer shots, and an execution mode that identifies live hardware
rather than simulator or replay execution before `hardware_plugin_execution`
can pass. The plugin matrix rejects stale calibration metadata at the review
cutoff.
PennyLane plugin-matrix route records are also fail-closed evidence objects:
route names, reasons, and requirement labels are control-clean strings, and
route statuses are limited to `passed`, `blocked`, or `failed`.
Qiskit Runtime QPU execution evidence is similarly split from no-submit
Runtime primitive metadata: `QiskitRuntimeQPUExecutionArtifact` accepts only
EstimatorV2 or SamplerV2 routes, requires live-ticket, backend-allowlist,
shot-budget, ISA/transpiled-circuit digest, Runtime result/metadata digests,
positive shots, and a live QPU session mode, and clears only the
`live_qpu_execution_ticket` gate. `build_qiskit_runtime_qpu_execution_artifact(...)`
is the no-submit construction path for captured Runtime metadata and digests; it
does not contact a provider or create hardware evidence by itself. Raw-count
replay must then match the Runtime QPU provider, backend, job, circuit
fingerprint, live ticket, and shots before `raw_count_capture_replay_harness`
can pass. Calibration comparison must match the same Runtime QPU provider,
backend, circuit fingerprint, and live ticket before
`live_backend_statevector_reference_comparison` can pass. Isolated benchmark
promotion remains a separate evidence requirement.
`QiskitRuntimeQPUProviderEvidenceBundle` is the no-submit bundled attachment
for a matching Runtime QPU execution artefact, raw-count replay artefact, and
calibration/statevector comparison artefact. Build it with
`build_qiskit_runtime_qpu_provider_evidence_bundle(...)` when a reviewer needs
one chain identifier in the maturity audit. The bundle requires
`captured_at_utc` and `valid_until_utc`; inverted windows are rejected at
construction and expired bundles are rejected during maturity audit. The bundle
only clears the isolated benchmark gate when `isolated_benchmark_artifact_id`
is present; otherwise the benchmark promotion gate remains blocked.
`QiskitProviderGradientWorkflowArtifact` validates captured provider-gradient
workflow metadata for `parameter_shift`, `finite_difference`, `lcu`, `spsa`,
`qgt`, and `qfi`. Build it with
`build_qiskit_provider_gradient_workflow_artifact(...)` from captured Runtime
job IDs, digests, shot counts, parameter dimensions, live-ticket evidence, and
method-specific provenance metadata. The metadata must name the expected method
schema, workflow version, provenance artefact ID, and the per-method payload:
shift rule/count for parameter-shift, stencil/step size for finite-difference,
generator digest/count for LCU, perturbation seed/count for SPSA, and matrix
digest/dimension for QGT/QFI.
The maturity audit accepts provider-gradient workflow evidence only when the
complete method set is attached and, if Runtime QPU evidence is present, every
workflow artefact matches the same provider, backend, job, circuit, live ticket,
and shot count.
`EnzymeMLIRCompilerADBreadthEvidence` validates captured compiler-AD breadth
for scalar forward/reverse mode, vector JVP/VJP, matrix JVP/VJP, loop activity,
alias activity, MLIR lowering, LLVM IR generation, and native Enzyme execution
checks. `EnzymeMLIRCompilerADBreadthCaseEvidence` records the raw case-level
rows, and `build_enzyme_mlir_compiler_ad_breadth_artifact(...)` validates that
the raw artifact covers exactly the required case set and links to a
promotion-ready isolated benchmark attachment.
`build_enzyme_mlir_compiler_ad_breadth_gap_artifact(...)` assembles partial
captures into the same complete 11-case artifact while filling absent cases as
named `hard_gap` rows and exposing `failed_case_ids`.
`write_enzyme_mlir_compiler_ad_breadth_artifact(...)` persists the validated
raw artifact as paired JSON and reviewer Markdown files and returns
`EnzymeMLIRCompilerADBreadthArtifactFiles`. The maturity audit can
derive `EnzymeMLIRCompilerADBreadthEvidence` from a promotion-ready artifact,
but keeps provider-exceedance blocked until MLIR/LLVM correctness, native
Enzyme execution, the raw breadth artifact, the derived breadth evidence, and a
promotion-ready `EnzymeMLIRBenchmarkAttachment` all match. Build the benchmark
attachment with `build_enzyme_mlir_benchmark_attachment(...)` from
`PhaseQNodeAffinityArtifactValidation`; a string benchmark ID alone remains a
hard gap.
`parameter_shift_gradient_descent()` is the phase-native training surface for
quantum objectives: it plans a fail-closed backend route, evaluates native
parameter-shift gradients, applies Armijo backtracking, and records
`ParameterShiftTrainingStep` traces with method, shift-term, and evaluation
provenance. `validate_parameter_shift_training()` turns that trace into a
certificate for monotone accepted values, final-gradient tolerance, target-value
tolerance, and minimum achieved decrease.
`armijo_backtracking_line_search()` provides a fail-closed sufficient-decrease
step selector for scalar objectives, masking frozen directions, projecting
declared bounds, and returning accepted/rejected provenance plus trial values.
The optimizer accepts `gradient_method="parameter_shift"` for gate-generator
objectives and `gradient_method="finite_difference"` for smooth diagnostic
objectives that are not parameter-shift compatible.
`ParameterBounds` applies closed-interval projection to optimizer updates and
initial values, allowing angular, hardware-calibration, or physically admissible
parameter domains to be enforced at the differentiable layer.
For quantum rotation angles, set `periodic=True` with finite `lower` and `upper`
to wrap values into the half-open interval `[lower, upper)` instead of clipping.
`max_gradient_norm` clips only trainable-gradient components before an optimizer
step, which prevents unstable updates while preserving frozen parameters.
`OptimizationResult` also records `best_values` and `best_value`, so callers can
recover the best observed iterate even when the final bounded step is not the
lowest objective point in the run.
`finite_difference_gradient()` is provided as a central-difference diagnostic
and fallback for smooth scalar objectives that are not generated by a
parameter-shift-compatible quantum gate; production gate gradients should keep
using `parameter_shift_gradient()` when the generator rule is known.
`parameter_shift_gradient_with_uncertainty()` propagates independent plus/minus
shot variances into gradient standard errors, diagonal covariance, and
confidence radii. It also requires finite-shot sample provenance with a sample
seed, shot-batch ID, and allowlisted source class before caller-supplied
plus/minus tensors can become accepted replay evidence. This keeps
hardware-calibration gradients honest when finite shot budgets dominate
deterministic numerical error.
`allocate_parameter_shift_shots()` turns plus/minus estimator variances and a
target gradient standard error into integer per-shift shot budgets with
predicted uncertainty. Optional per-evaluation caps deliberately surface when a
budget cannot meet the target instead of hiding residual stochastic risk.
`forward_mode_gradient()` and `value_and_forward_mode_grad()` provide true
dual-number forward-mode automatic differentiation for scalar objectives written
against the `DualNumber` arithmetic contract and supported elementary
primitives. The canonical `grad(..., method="forward_mode")` dispatches through
this exact tangent-propagation path instead of finite differences.
`reverse_mode_gradient()` and `value_and_reverse_mode_grad()` provide
dependency-free tape backpropagation for scalar objectives written against the
`ReverseNode` arithmetic contract and supported elementary primitives. The
canonical `grad(..., method="reverse_mode")` dispatches through this exact
adjoint-propagation path and evaluates the objective once.
`complex_step_gradient()` provides high-accuracy first derivatives for
real-analytic scalar objectives that can safely propagate infinitesimal complex
perturbations; the public parameter boundary remains real-valued, and objective
outputs must still be scalar and finite. The batched complex-step helpers mirror
the parameter-shift and finite-difference batch contracts so multi-objective
calibration workflows retain per-objective value, metadata, and evaluation
provenance.
`check_parameter_shift_consistency()` compares a parameter-shift candidate
against central finite differences and returns explicit error metrics, so custom
rules can be validated before being used in training loops.
`CustomDerivativeRule`, `custom_jvp()`, and `custom_vjp()` provide an exact-rule boundary for primitives with known physics derivatives. Custom rules evaluate the primitive once, enforce trainable masks, reject shape drift, and preserve JVP/VJP provenance without falling back to finite-difference steps.
`PrimitiveIdentity`, `CustomDerivativeRegistry`, and the `registered_custom_*` helpers bind exact custom derivative rules to stable primitive identities such as quantum gate, Hamiltonian, or residual-map implementations. The registry rejects malformed identities and conflicting registrations unless explicit overwrite is requested, allowing polyglot primitive surfaces to resolve derivative rules by identity instead of passing rule objects manually through every call.
`PrimitiveTransformRule` extends that identity binding with primitive-specific batching rules, executable compiler lowering rules, and lowering metadata. `primitive_contract_for()` returns the registered derivative/batching/lowering/shape/dtype/static-argument/policy/effect contract view, while `primitive_complete_contract_for()` fails closed until every compiler- and vectorization-facing facet is declared, including static-argument rules and fail-closed nondifferentiable-boundary metadata. Program AD assembly primitives (`scpn.program_ad.assembly:concatenate@1`, `scpn.program_ad.assembly:stack@1`, `scpn.program_ad.assembly:append@1`, `scpn.program_ad.assembly:block@1`, `scpn.program_ad.assembly:broadcast_to@1`, `scpn.program_ad.assembly:broadcast_arrays@1`, `scpn.program_ad.assembly:tril@1`, `scpn.program_ad.assembly:triu@1`, `scpn.program_ad.assembly:diagonal@1`, `scpn.program_ad.assembly:split@1`, `scpn.program_ad.assembly:array_split@1`, `scpn.program_ad.assembly:hsplit@1`, `scpn.program_ad.assembly:vsplit@1`, and `scpn.program_ad.assembly:dsplit@1`), signal primitives (`scpn.program_ad.signal:convolve@1` and `scpn.program_ad.signal:correlate@1`), interpolation primitives (`scpn.program_ad.interpolation:interp@1`), and stencil primitives (`scpn.program_ad.stencil:gradient@1`), elementwise primitives (`scpn.program_ad.elementwise:sin@1`, `cos@1`, `exp@1`, `expm1@1`, `log@1`, `log1p@1`, `sqrt@1`, `tan@1`, `tanh@1`, `arcsin@1`, `arccos@1`, `reciprocal@1`, `square@1`, `abs@1`, `negative@1`, `add@1`, `subtract@1`, `multiply@1`, `divide@1`, `power@1`, `maximum@1`, and `minimum@1`), selection primitives (`scpn.program_ad.selection:where@1` and `clip@1`), shape primitives (`scpn.program_ad.shape:atleast_1d@1`, `atleast_2d@1`, `atleast_3d@1`, `expand_dims@1`, `flip@1`, `moveaxis@1`, `repeat@1`, `tile@1`, `reshape@1`, `ravel@1`, `roll@1`, `rot90@1`, `squeeze@1`, `swapaxes@1`, and `transpose@1`), reduction primitives (`scpn.program_ad.reduction:sum@1`, `prod@1`, `mean@1`, and `trapezoid@1`), product primitives (`scpn.program_ad.product:dot@1`, `vdot@1`, `inner@1`, `outer@1`, `matmul@1`, `tensordot@1`, and `einsum@1`), cumulative primitives (`scpn.program_ad.cumulative:cumsum@1`, `cumprod@1`, and `diff@1`), array indexing primitives (`scpn.program_ad.array:getitem@1`, `take@1`, `take_along_axis@1`, `delete@1`, `pad@1`, and `insert@1`), and linalg primitives (`scpn.program_ad.linalg:det@1`, `inv@1`, `solve@1`, `trace@1`, `diag@1`, `diagflat@1`, `matrix_power@1`, `multi_dot@1`, `eig@1`, `eigh@1`, `eigvals@1`, `eigvalsh@1`, `svd@1`, and `pinv@1`) are identity-gated through this contract surface before trace execution and expose primitive-specific shape/dtype/static-argument rules plus deterministic NumPy batching rules for mapped scalar/array outputs. Direct registry derivative kernels are available where the flat-vector primitive signature is unambiguous (unary elementwise `sin`, `cos`, `exp`, `expm1`, `log`, `log1p`, `sqrt`, `tan`, `tanh`, `arcsin`, `arccos`, `reciprocal`, `square`, fail-closed `abs`, and `negative`; equal-flat binary elementwise `add`, `subtract`, `multiply`, `divide`, positive-base `power`, tie-fail-closed `maximum`, and tie-fail-closed `minimum`; `sum`, zero-safe `prod`, `mean`, static-grid `trapezoid`; `dot`, `vdot`, and vector `inner` over two equal flat operands; `outer` over two equal flat operands; `matmul` over two equal square-matrix operands; static-axis `tensordot` over fixed ranked tensors; static-axis `concatenate`, `stack`, and `append` over fixed operand shapes, nested-layout `block` over fixed operand-shape trees, static broadcast-to and broadcast-arrays expansion adjoints, static triangular masks, static diagonal gather/scatter adjoints, and static split-family gather partitions; static-grid interpolation, signal convolution and correlation over fixed rank-1 operands, and static scalar/coordinate-spacing finite-difference stencils; static `repeat` and `tile` with scatter-add adjoints; static atleast-rank promotion; `cumsum`, zero-safe `cumprod`, first-order `diff`; `det`, `inv`, square-matrix `trace`, vector- or matrix-RHS `solve`, real-simple diagonalizable `eig`, and distinct-spectrum symmetric `eigh`, real-simple diagonalizable `eigvals`, distinct-spectrum symmetric `eigvalsh`, and distinct-positive singular-value `svd`, and constant-full-rank `pinv`). Direct elementwise, signal, interpolation, stencil, reduction, product, cumulative, shape, and feasible linalg kernels expose exact JVP and VJP rules for forward- and reverse-mode registry dispatch; `program_ad_elementwise_binary_derivative_rule()` builds direct value/JVP/VJP rules for fixed broadcasted binary elementwise signatures; `program_ad_selection_where_derivative_rule()` and `program_ad_selection_clip_derivative_rule()` build direct value/JVP/VJP rules for fixed static piecewise-selection and clipping signatures; `program_ad_reduction_sum_derivative_rule()`, `program_ad_reduction_mean_derivative_rule()`, `program_ad_reduction_prod_derivative_rule()`, and `program_ad_reduction_trapezoid_derivative_rule()` build direct value/JVP/VJP rules for fixed flat or axis-aware reduction signatures; `program_ad_cumulative_cumsum_derivative_rule()`, `program_ad_cumulative_cumprod_derivative_rule()`, and `program_ad_cumulative_diff_derivative_rule()` build direct value/JVP/VJP rules for fixed flat or axis-aware cumulative signatures; `program_ad_product_inner_derivative_rule()`, `program_ad_product_outer_derivative_rule()`, `program_ad_product_matmul_derivative_rule()`, `program_ad_product_tensordot_derivative_rule()`, and `program_ad_product_einsum_derivative_rule()` build direct value/JVP/VJP rules for fixed inner-product, flattened outer-product, rank-1/rank-2 matmul including rectangular matrix products, static-axis tensordot tensor contractions, and explicit static einsum tensor contractions; `program_ad_array_getitem_derivative_rule()`, `program_ad_array_take_derivative_rule()`, `program_ad_array_take_along_axis_derivative_rule()`, `program_ad_array_delete_derivative_rule()`, `program_ad_array_pad_derivative_rule()`, and `program_ad_array_insert_derivative_rule()` build direct value/JVP/VJP rules for fixed static gather-index, static-take, and static take-along-axis signatures with repeated-index scatter-add adjoints, including static integer/boolean advanced getitem selectors; `program_ad_shape_atleast_1d_derivative_rule()`, `program_ad_shape_atleast_2d_derivative_rule()`, `program_ad_shape_atleast_3d_derivative_rule()`, `program_ad_shape_expand_dims_derivative_rule()`, `program_ad_shape_flip_derivative_rule()`, `program_ad_shape_moveaxis_derivative_rule()`, `program_ad_shape_repeat_derivative_rule()`, `program_ad_shape_tile_derivative_rule()`, `program_ad_shape_reshape_derivative_rule()`, `program_ad_shape_ravel_derivative_rule()`, `program_ad_shape_roll_derivative_rule()`, `program_ad_shape_rot90_derivative_rule()`, `program_ad_shape_squeeze_derivative_rule()`, `program_ad_shape_swapaxes_derivative_rule()`, and `program_ad_shape_transpose_derivative_rule()` build direct value/JVP/VJP rules for fixed shape-transform signatures while base array/shape/reduction registry dispatch remains fail-closed until static metadata is supplied; `program_ad_assembly_concatenate_derivative_rule()`, `program_ad_assembly_stack_derivative_rule()`, `program_ad_assembly_append_derivative_rule()`, `program_ad_assembly_block_derivative_rule()`, `program_ad_assembly_broadcast_to_derivative_rule()`, `program_ad_assembly_broadcast_arrays_derivative_rule()`, `program_ad_assembly_tril_derivative_rule()`, `program_ad_assembly_triu_derivative_rule()`, `program_ad_assembly_diagonal_derivative_rule()`, and `program_ad_assembly_split_derivative_rule()` build direct value/JVP/VJP rules for fixed static-axis concatenate, stack, append, nested block, static triangular masks, static diagonal gather/scatter adjoints, and static split-family assembly signatures; `program_ad_interpolation_interp_derivative_rule()` builds direct value/JVP/VJP rules for fixed static-grid interpolation signatures; `program_ad_signal_convolve_derivative_rule()` and `program_ad_signal_correlate_derivative_rule()` build direct value/JVP/VJP rules for fixed rank-1 signal/kernel convolution and correlation signatures; `program_ad_linalg_solve_derivative_rule()` builds direct value/JVP/VJP rules for fixed vector- or matrix-RHS linear solves, `program_ad_linalg_trace_derivative_rule()`, `program_ad_linalg_diag_derivative_rule()`, and `program_ad_linalg_diagflat_derivative_rule()` build direct diagonal scatter/gather adjoint rules for fixed trace/diagonal signatures, and `program_ad_linalg_matrix_power_derivative_rule()` and `program_ad_linalg_multi_dot_derivative_rule()` build direct value/JVP/VJP rules for fixed static powers and fixed operand-shape sequences, `program_ad_linalg_eig_derivative_rule()` builds exact eigenvalue/eigenvector JVP/VJP rules for fixed real square matrices with real simple diagonalizable eigensystems, and `program_ad_linalg_eigh_derivative_rule()` builds exact eigenvalue/eigenvector JVP/VJP rules for fixed square symmetric matrices with distinct eigenvalues, `program_ad_linalg_eigvals_derivative_rule()` builds exact eigenvalue JVP/VJP rules for fixed real square matrices with real simple diagonalizable spectra, `program_ad_linalg_eigvalsh_derivative_rule()` builds exact spectral JVP/VJP rules for fixed square symmetric matrices with distinct eigenvalues, and `program_ad_linalg_svdvals_derivative_rule()` builds exact singular-value JVP/VJP rules for fixed rank-2 matrices with distinct positive singular values, and `program_ad_linalg_pinv_derivative_rule()` builds exact Moore-Penrose pseudoinverse JVP/VJP rules for fixed rank-2 matrices that stay above a static rank cutoff. Array and shape primitive metadata records static gather-index scatter-add, static-take scatter-add, static take-along-axis scatter-add, static delete scatter-add, static constant-pad scatter-add, static constant-insert scatter-add, static rank promotion, static singleton-axis insertion, static axis flip, static axis relocation, static repeat scatter-add, static tile scatter-add, element-count-preserving reshape, flat-view, static integer roll, static quarter-turn rotation, static singleton-axis removal, static axis exchange, and static-axis-permutation boundaries. Assembly primitive metadata records static operand-shape and axis concatenate/stack/append, static nested block-layout, static broadcast expansion boundaries, static triangular mask boundaries, static diagonal offset/axis gather/scatter boundaries, and static split-family gather/scatter boundaries. Interpolation primitive metadata records static strictly increasing grids, default/static boundary policies, and bounded compact Rust value+gradient replay for static-grid `interp` Program AD IR. Signal primitive metadata records rank-1, non-empty operand, static-mode convolution-window boundaries, and bounded compact Rust value+gradient replay for static `convolve`/`correlate` Program AD IR. Stencil primitive metadata records positive source shapes, static scalar/coordinate spacing, static axes, edge-order boundaries, and bounded compact Rust value+gradient replay for static `gradient` Program AD IR. Selection primitive metadata records predicate branch and clipping-boundary policies, elementwise primitive metadata records positive-domain, endpoint-singularity, denominator, variable-power, cusp, and tie boundaries where those mathematical domains affect differentiability, reduction and cumulative metadata records static-axis, stable-shape, zero-factor, non-empty, ordered-sequence, and finite-difference spacing boundaries, product primitive metadata records dot, vdot, inner, outer, matmul, static-axis tensordot, and explicit static einsum contraction-alignment boundaries, and linalg primitive metadata records the singular, diagonal-offset, flattened-diagonal, static-shape, real-simple diagonalizable eigensystem, or distinct-spectrum symmetric-eigenspace, real-simple diagonalizable eigenspace, or distinct-positive singular-value, or rank-threshold nondifferentiable boundary for each primitive; all boundary classes are marked fail-closed for compiler and registry planning. Compiler contracts expose static MLIR signature metadata and derivative-factory names for array, assembly, signal, shape, elementwise, reduction, product, cumulative, and linalg planning surfaces, but remain intentionally incomplete until native lowering rules exist. When `vmap(..., primitive_identity=..., registry=...)` is used, the transform dispatches through the registered batching rule instead of the generic eager loop; missing batching rules fail closed. Compiler AD planning consumes the same lowering metadata and lowering-rule presence for MLIR-runtime/Rust/LLVM status reporting.
`check_custom_derivative_consistency()` audits an exact rule pair against the adjoint identity `<J t, c> = <t, J^T c>` and finite-difference JVP/VJP references before the rule is trusted in production control paths.
`custom_jacobian()` and `value_and_custom_jacobian()` materialise exact dense Jacobians from custom JVP columns or VJP rows, preserving trainable masks and `step=0.0` provenance for downstream least-squares, natural-gradient, and benchmark workflows.
The `batch_custom_*` helpers provide exact batched JVP, VJP, and Jacobian transforms over tangent, cotangent, or parameter batches so custom physics derivatives can be benchmarked and vectorised without finite-difference reconstruction.
`custom_gauss_newton_gradient()` and `custom_levenberg_marquardt_step()` feed exact custom residual Jacobians into least-squares optimisation directly, preserving damping, weights, bounds, trainable masks, and solver provenance without finite-difference Jacobian reconstruction.
The `batch_value_*` helpers return one `GradientResult` per scalar objective so
multi-objective workflows keep objective values, gradient metadata, trainable
masks, and evaluation counts instead of only a stacked gradient matrix.
The canonical transform helpers `grad()`, `value_and_grad()`, `jacobian()`, `jacfwd()`, `jacrev()`, `jvp()`, `vjp()`, and
`hessian()` provide stable user-facing names with explicit method dispatch. `jacfwd()` and `jacrev()` are explicit transform-algebra aliases over the current finite-difference Jacobian backend until true forward- and reverse-Jacobian engines land; `jvp()` and `vjp()` are canonical finite-difference directional and adjoint-product transform names over the same validated backend. Tests guarantee their composition semantics without overclaiming backend implementation. Transform nesting contracts cover `grad(vmap(f))`, `vmap(grad(f))`, JVP/VJP consistency against Jacobians, Hessian symmetry, custom derivative rules under `vmap`, whole-program AD under `vmap`, whole-program `grad(vmap(f))` with JVP/VJP/Hessian composition over the resulting program-AD gradient, and JVP/VJP over whole-program AD Hessian transforms against analytic third-derivative contractions.
`vmap()` adds a composable eager vectorization transform over selected input axes, with broadcast arguments, nested tuple/list/dict outputs, explicit `out_axes`, trace-aware slicing and stacking inside whole-program AD objectives, and fail-closed shape validation. It is deterministic NumPy execution, not a JIT claim.
`whole_program_value_and_grad()` is the exact operator-intercepted whole-program AD path for differentiable Python programs that execute through traceable scalar and array values. It emits bytecode/source IR metadata, records `WholeProgramIRNode` graph nodes, preserves trainable masks, executes Python loops, local aliasing, list and rank-1/rank-2 array mutation, accepted closure/default/keyword-only/`*args`/`**kwargs`/generator-expression semantics, supported Python scalar `abs()` plus NumPy scalar and vector ufuncs including `absolute`/`abs`, reciprocal, `log1p`, `expm1`, `tan`, `arcsin`, and `arccos` with zero-cusp absolute-value and singular reciprocal/log1p/tan/inverse-trig boundaries rejected, axis reductions, means, registry-gated static-axis stack/concatenate/append, `np.hstack`/`np.vstack`/`np.column_stack`/`np.dstack` convenience assembly, nested `np.block` assembly, static `np.split`/`np.array_split`/`np.hsplit`/`np.vsplit`/`np.dsplit` gather assembly, static `np.tril`/`np.triu` triangular masking with zeroed masked-entry adjoints, static `np.diagonal` offset/axis gather assembly, registry-gated `np.append`, including `axis=None` concatenate flattening, reshape including static `np.broadcast_to`/`np.broadcast_arrays` broadcast assembly, registry-gated singleton-axis `expand_dims`/`squeeze`, static axis-permutation `swapaxes`/`moveaxis`, and static index-permutation `roll`/`flip`/`rot90`, registry-gated static `repeat` and `tile` scatter-add adjoints, registry-gated static atleast-rank promotion, and one inferred `-1` dimension/ravel composition, registry-gated clip/norm workflows including axis-aware Euclidean vector norms and static two-axis Frobenius matrix norms with non-Euclidean, spectral/nuclear/induced-matrix, dynamic-axis, repeated-axis, and zero-norm boundaries rejected, dot/vdot/matmul products, static-axis `np.tensordot` tensor contractions, explicit static `np.einsum` tensor contractions, registry-gated `np.convolve` and `np.correlate` signal kernels with compact `signal:` IR nodes and exact reverse replay, determinant with compact `linalg:det:{n}x{n}` IR nodes and exact reverse cofactor replay, inverse with compact `linalg:inv:{n}x{n}:{row}:{col}` IR nodes and exact inverse-output reverse replay, solve with compact `linalg:solve:{n}x{n}:rhs:{shape}` IR nodes and exact implicit-system reverse replay, trace with compact `linalg:trace:{rows}x{cols}:offset:{k}` IR nodes, diagonal extraction/construction with compact `linalg:diag:{shape}:offset:{k}` gather/scatter nodes, flattened diagonal construction with compact `linalg:diagflat:{shape}:offset:{k}` scatter nodes, matrix powers with compact `linalg:matrix_power:{n}x{n}:power:{p}` IR nodes and exact static-power reverse replay, and static `multi_dot` rank-1/rank-2 matrix-chain composition with compact operand-shape IR nodes and exact chain-rule reverse replay, real-simple `np.linalg.eig` eigenvalue/eigenvector outputs, distinct-spectrum symmetric `np.linalg.eigh` eigenvalue/eigenvector outputs, real-simple `np.linalg.eigvals` eigenvalue spectra with reverse adjoint replay, distinct-spectrum symmetric `np.linalg.eigvalsh` eigenvalue spectra with reverse adjoint replay, distinct-positive `np.linalg.svd(..., compute_uv=False)` singular-value spectra with reverse adjoint replay, constant-full-rank `np.linalg.pinv` pseudoinverse matrices with reverse adjoint replay, transpose, registry-gated static integer/boolean getitem gather semantics, registry-gated `np.take` raise/wrap/clip gather semantics, registry-gated `take_along_axis` semantics, registry-gated static `np.delete` gather semantics, registry-gated static constant `np.pad` scatter semantics, registry-gated static constant `np.insert` scatter semantics, strict-order `np.sort`/`np.median`/`np.quantile`/`np.percentile` order-statistic selection semantics, registry-gated piecewise `where`/`minimum`/`maximum` semantics, static-condition `np.select` folds, callable `np.piecewise` folds, and executed-branch control flow with derivative-carrying values, and rejects derivative-losing operations such as dynamic indices, `float()` conversion, raw ndarray coercion, materialized comprehensions, captured object/dataclass attributes, recursion, async functions, await expressions, async iteration, generator functions, context managers, exception handlers (`try`, in the objective or any helper), decorators, source-unavailable objectives, and unsupported spectral options (`svd` with `compute_uv=True`, `pinv` outside constant-full-rank static-cutoff semantics) without explicit degeneracy/multiplicity/nondifferentiability primitive policies instead of falling back to finite differences. `compile_whole_program_frontend()` returns a `WholeProgramCompilerFrontendReport` with static bytecode instructions, bytecode basic blocks, source AST features, source regions, source-bytecode line maps with source-relative and absolute CPython line coordinates, symbol-scope entries, unsupported-semantics diagnostics with source-relative lines, optional absolute file lines, source-region IDs, and bytecode offsets, source start/end line bounds, deterministic source/bytecode/frontend digests, semantics diagnostics, hard gaps, and a no-execution claim boundary for dashboard/frontend preflight. `whole_program_value_and_grad()` requires that report to be `frontend_ready` before objective execution, rejects hard gaps with the function name, frontend digest, and source/region/bytecode diagnostics, and attaches the accepted report as `WholeProgramADResult.frontend_report`. `WholeProgramSemanticsReport` exposes `accepted_python_semantics` and `unsupported_python_semantics` tuples so source/bytecode audits can distinguish supported calling semantics from fail-closed interpreter constructs. The differentiable-programming benchmark suite includes static concatenate/stack assembly, stack convenience assembly, nested block assembly, static split-family assembly, static triangular-mask assembly, static diagonal gather assembly, static broadcast-arrays assembly, static repeat scatter-add, static tile scatter-add, static atleast-rank promotion, static advanced-indexing, strict-order sort/order-statistic reductions, take raise/wrap/clip, take-along-axis, static delete, and static constant-pad, static constant-insert, and append conformance paths, an elementwise boundary conformance row for builtin `abs`, NumPy absolute value, positive-domain, nonzero-denominator, and inverse-trig contracts, a selection conformance row for `where`, `clip`, `np.select`, and callable `np.piecewise`, plus matrix-heavy static-axis `np.tensordot` and explicit `np.einsum` tensor-contraction coverage and a linalg primitive conformance row for `det`, `inv`, `solve`, `trace`, `diag`, `diagflat`, axis-aware Euclidean/Frobenius `norm`, `matrix_power`, `multi_dot`, `eig`, `eigh`, `eigvals`, `eigvalsh`, `svd`, and `pinv` against closed-form analytic derivatives plus optional JAX external-reference rows for loop-heavy, linalg, and transform-nesting cases when that backend is installed. Broad Rust registry promotion and LLVM/JIT executable whole-program AD lowerings remain blocked until broader polyglot interpreter or compiler backends exist.


The public frontend binds unsupported synchronous objective effects to caller locations and the numerical API refuses them before execution. See [objective effect admission](differentiable_programming.md#objective-effects-before-execution) for the diagnostic categories and accepted helper boundary.

Malformed calls on native list or dictionary storage also receive a located
`external_callback` refusal before objective execution. Known operands after
an unresolved positional expansion count toward the method's limit; keyword
and receiver-family checks remain active. See [native container call signatures](differentiable_programming.md#native-container-call-signatures)
for admission, native read-method and deletion boundaries.

Adjoint access revalidates the result's captured callable and numeric state
without rerunning the objective. Copying and replay apply their resource
controls before this inspection; the metadata getter inherits an active
parent's controls. See [captured-state resource limits](differentiable_programming.md#captured-state-and-adjoint-resource-limits)
for the declared snapshot charges and accounting scope.
The result and attached adjoint share the same live capture binding, retained
by ordinary copies and checked by every adjoint accessor. Imported effects with
unsupported kinds refuse numerical admission; see [imported effect admission](differentiable_programming.md#imported-effect-admission).
Runtime results also bind the primal, numeric buffers, typed and serialised IR,
and attached adjoint to the captured computation. Mismatched content refuses
construction or derivative access; ordinary copies preserve it and restoration
recovers access. Numerical Rust inputs require typed/wire correspondence; see
[runtime IR and derivative correspondence](differentiable_programming.md#runtime-ir-and-derivative-correspondence).

`TraceADScalar` and `TraceADArray` are the public derivative-carrying value
types behind this path. They preserve one trace context, reject cross-context
construction and mutation, and expose fail-closed Python/NumPy operator
protocols rather than permitting derivative-losing coercion. Scalar/vector
`np.dot` and `np.vdot` produce traced scalars (including the zero result for
aligned empty vectors); `np.matmul` supports aligned rank-1/rank-2
vector-vector, matrix-vector, vector-matrix, and matrix-matrix products.
`np.clip` accepts exactly the traced value, lower bound, and upper bound;
positional or keyword output buffers are rejected. Empty square matrices retain
NumPy's determinant, inverse, and matrix-power identity shapes in the eager
Python trace runtime. The compact Rust replay and LLVM lowering contracts remain
non-empty, bounded-shape surfaces, so that empty-shape repair does not promote a
new native or performance claim.

The shared dispatcher keeps today's parameter-shift, finite-difference, and complex-step backends
compatible while leaving room for future reverse-mode, forward-mode, sparse, and
implicit-differentiation implementations behind the same public contract.
`implicit_stationary_sensitivity()` implements the implicit-function theorem for
stationary systems by solving `dx*/dalpha = -H^-1 B` on the trainable
subspace. It validates symmetric positive-definite Hessians, supports damping,
tracks condition number, and preserves hyperparameter provenance.
`implicit_fixed_point_sensitivity()` differentiates converged fixed-point maps
`x* = T(x*, alpha)` by solving `(I - dT/dx) dx*/dalpha = dT/dalpha` on the
trainable subspace. It keeps the nonsymmetric fixed-point operator explicit,
supports damping, rejects singular or ill-conditioned maps, and preserves state
and hyperparameter provenance.
Neither of those two checks that the supplied point is a solution: they take
the Hessian or Jacobian as given. `implicit_root_sensitivity()` and
`implicit_kkt_sensitivity()` do, and raise `ImplicitDerivativeRefusal` with a
typed `reason` instead of returning a derivative:

- `incomplete_solve`: the root residual, or a KKT condition (stationarity,
  primal or dual feasibility, complementarity), exceeds its tolerance;
- `singular`: `dF/dx` or the KKT matrix is singular or ill-conditioned, or the
  active constraint gradients are linearly dependent; `x^2 = p` at `p = 0` is
  refused here;
- `active_set_switch`: a constraint is weakly active (on its bound with a
  near-zero multiplier), so a small change of `p` can change the active set
  and the one-sided derivatives differ. Activity does not depend on how a
  constraint is scaled: it uses the distance to the bound `-g_i / |dg_i/dx|`
  and the multiplier's force `lambda_i |dg_i/dx|`, relative to the largest
  of `max |df/dx|` and every force;
- `not_a_strict_minimum`: the Lagrangian Hessian is not positive definite on
  the null space of the active constraint gradients, so the minimiser is not
  unique or not a minimum.

`implicit_kkt_sensitivity()` takes the Lagrangian Hessian as a matrix or as a
Hessian-vector product, and returns `dx*/dp`, the multiplier derivatives and
`KktSensitivity.step_limit(direction)`, the step along a parameter direction at
which the first-order prediction changes the active set; beyond it the
derivative no longer describes the solution. Both results carry
`kind = "implicit_at_verified_solution"`. They are not the derivative of the
iterations that produced the solution: an unrolled optimiser's derivative
depends on the iteration count and only approaches the implicit one as the
solve converges. `oscillatools.accel.mpc_optimum_parameter_sensitivity()`
and `mpc_plan_energy_gradient()` refuse an unconverged horizon solve before the
pullback: the stationarity residual must not exceed `residual_tolerance`
(default `1e-6`), and the result records the tolerance it was checked against.

Two different objects come from an ODE solve, and they are kept apart:

- `rk4_forward_sensitivity()` returns the *discrete* derivative: the exact
  derivative of the fixed-step RK4 map at one mesh, propagated through every
  stage. For `y' = a y` it equals
  `y0 N R(ah)^(N-1) h R'(ah)`, where `R` is the RK4 amplification factor. It is
  not the continuous `T y0 exp(aT)`.
- `refine_solver_sensitivity()` is the only route to a *continuous* sensitivity.
  It runs at least four doubling meshes. It issues a Richardson-refined value
  only when every consecutive observed order is near four and the error
  estimate is within `tolerance`, which is absolute on every entry. One ratio
  near four is not enough: a kink between mesh points can produce one by
  chance on pre-asymptotic meshes. Otherwise it raises
  `SolverDerivativeRefusal("not_refined")`. Two equal discrete implementations
  are not evidence of convergence.

The following never return a gradient. They raise `SolverDerivativeRefusal`
with reason `"failed_solve"`, or `"event_crossing"` for an event:

- a solve that becomes non-finite or diverges, or whose sensitivity becomes
  non-finite while the state stays finite;
- an event function that is non-finite (`"failed_solve"`), or reaches or
  crosses zero, including exactly at a mesh point;
- for a continuous claim, an event that comes within two one-step changes of
  zero on the finest mesh, since the flow could then cross between mesh
  points.

The event is sampled only at mesh points. A feature of `g` narrower than one
finest step, such as a pulse in time, can cross zero and return between mesh
points without being seen. A continuous claim with an event therefore assumes
that the finest mesh resolves `g`.

Two other solvers ship discrete derivatives, and each has a qualifier for a
continuous claim:

- `kuramoto_dopri_vjp` in oscillatools differentiates the realised adaptive
  Dormand-Prince step sequence with every accept/reject decision held fixed.
  `qualify_adaptive_dopri_gradient()` repeats the forward and adjoint at three
  or more tightening tolerances. It issues the tightest gradient only when
  every change shrinks at least by the square root of the tolerance ratio and
  the last one is within `tolerance`.
- `delayed_phase_sensitivity` in oscillatools is the exact derivative of the
  discrete delayed method-of-steps map. `qualify_delayed_sensitivity()`
  halves the step on four or more meshes, samples a history function on each,
  and refines the frequency and coupling channels. The integrator converges
  at second order in general (lagged values are interpolated) and at fourth
  order where that interpolation is exact. The claim needs every observed order
  to agree with one order in `DELAYED_METHOD_OF_STEPS_ORDERS`.

`SOLVER_DERIVATIVE_SUPPORT` records each solver control decision:

- fixed-step RK4: supported;
- adaptive accept/reject: qualified only by tolerance refinement;
- event time: refused;
- delayed history: qualified only by step refinement;
- failed solve: refused;
- open-system objectives: discrete only (finite differences of the
  time-discretised Lindblad solve and of a seeded MCWF ensemble).
`finite_difference_jacobian()` and `value_and_finite_difference_jacobian()`
support vector-valued diagnostics such as multi-observable residual maps while
requiring stable one-dimensional finite outputs across all perturbations.
`SparseMatrixResult` and the `sparse_*` helpers provide dependency-free
coordinate sparse representations for Jacobians, Hessians, and empirical Fisher
metrics. Sparse conversion validates shapes, duplicate coordinates, trainable
masks, and finite values so large structured derivatives can be stored or passed
between control layers without silently corrupting dense semantics.
`value_and_finite_difference_jvp()` computes directional forward-mode products
without materialising a full Jacobian; `vector_jacobian_product()` and
`finite_difference_vjp()` expose reverse-mode cotangent contractions with the
same trainable-parameter masking used by gradients and solvers.
Batched JVP, VJP, and HVP helpers require explicit two-dimensional tangent or
cotangent batches, returning either stacked numeric products or one provenance
object per row for transform-style workflows.
`finite_difference_hessian()` and `value_and_finite_difference_hessian()`
provide central-difference second-order curvature diagnostics for scalar losses;
non-trainable parameters produce zero Hessian rows and columns.
`value_and_finite_difference_hvp()` computes scalar-objective Hessian-vector
products by differentiating finite-difference gradients along a masked tangent,
which supports Newton-CG and trust-region diagnostics without materialising a
full Hessian.
`natural_gradient()` solves a symmetric positive-definite metric system on the
trainable parameter subspace, with optional non-negative damping and condition
number guarding for Fisher/Fubini-Study style preconditioners.
`NaturalGradientOptimizer.minimize()` composes scalar gradients with an explicit
metric callback into a bounded optimization loop, preserving trainable masks,
box or periodic bounds, natural-step clipping, and convergence provenance.
`empirical_fisher_metric()` builds a validated weighted ``J.T @ W @ J`` metric
from `JacobianResult` or raw Jacobian arrays, with optional non-negative damping
for natural-gradient preconditioning.
`empirical_fisher_vector_product()` computes the same weighted Fisher or
Gauss-Newton metric action matrix-free, applies trainable-parameter masking,
and records the residual-space projection used by conjugate-gradient or
trust-region solvers.
`empirical_fisher_conjugate_gradient()` solves trainable empirical-Fisher linear
systems with matrix-free conjugate gradients, retaining residual-norm history
and explicit convergence provenance for large natural-gradient or
Gauss-Newton solves.
`least_squares_covariance()` inverts the trainable empirical-Fisher block to
estimate residual-fit parameter covariance, standard errors, residual variance,
degrees of freedom, and condition number while zeroing frozen-parameter
uncertainty.
`gauss_newton_gradient()` converts a residual-map `JacobianResult` into the
least-squares gradient ``J.T @ W @ r`` and solves the damped Gauss-Newton
metric system on trainable parameters; subtract the returned
`natural_gradient` component from parameters for a residual-minimising update.
`huber_residual_weights()` computes robust IRLS weights for residual maps,
preserving quadratic behaviour near zero residuals while downweighting outliers
before they enter Fisher, Gauss-Newton, or Levenberg-Marquardt solves.
`soft_l1_residual_weights()` provides a smooth differentiable-friendly robust
weighting curve for residual maps, avoiding the Huber kink while retaining
bounded influence for outliers before empirical-Fisher, Gauss-Newton, or
Levenberg-Marquardt solves.
`LevenbergMarquardtOptimizer.minimize()` composes finite-difference residual
Jacobians, optional IRLS residual weights, box or periodic bounds, bounded
adaptive damping, trust-region acceptance, and explicit convergence provenance
into a complete residual-map optimization loop.
outlier influence control for weighted Gauss-Newton and LM solves.
`levenberg_marquardt_step()` turns that preconditioned residual solve into a
bounded candidate update with optional physical bounds, trainable-step norm
limiting, and predicted quadratic-model reduction for accept/reject policies.
`evaluate_levenberg_marquardt_step()` evaluates the candidate residual map,
computes actual weighted residual reduction, and reports the actual/predicted
reduction ratio used by Levenberg-Marquardt trust-region damping policies.
`update_levenberg_marquardt_damping()` converts an LM trial into a bounded
deterministic damping decision: high-quality accepted steps reduce damping,
marginal accepted steps keep it, and rejected steps increase damping for retry.
`weighted_gradient_sum()` combines compatible `GradientResult` components into a
single scalarised multi-objective gradient while preserving component
provenance, weights, evaluation counts, trainable masks, and parameter names.

PennyLane VQE bridge:

```python
from scpn_quantum_control.hardware.pennylane_adapter import PennyLaneRunner

runner = PennyLaneRunner(K, omega, device="default.qubit")
grad_result = runner.vqe_value_and_grad(params, ansatz_depth=1)
grad_result.method          # "pennylane_autodiff"
```

The adapter trims padded device strings, rejects empty or control-character
device payloads, requires finite-shot counts to be positive integers, and
validates finite physics inputs before device dispatch: `K` must be a square
Kuramoto coupling matrix and `omega` must have matching width. Unknown device
strings still reach `qml.device(...)` so installed PennyLane plugins remain the
source of truth for provider-specific routing.

Claim boundary: this is a native differentiable-programming foundation for
scalar SCPN quantum objectives and QSNN training. It is not yet a full
PyTorch/JAX-style parameter-container system, hardware-shot gradient estimator,
or optimiser suite.

Frontend reports retain nested code provenance without process memory addresses.
Loaded objective filenames must be native strings. Filename subclasses raise
`ValueError` before source caches or path handling can invoke their protocols.

`compile_whole_program_frontend()` retains nested functions' multiline string
contents and absolute source lines. See [objective source extraction](differentiable_programming.md#objective-effects-before-execution)
for the lexical indentation and loaded-function identity contract.
An unreadable or unterminated current definition reports `source_frontend_missing`
and is refused before numerical execution.

Disassembly admits native code names and immutable constants within the existing
4096-node and depth-64 limits. Foreign names, container subclasses and graphs
beyond those limits retain a located source-mismatch diagnostic and are refused
before objective execution, without invoking their formatting, comparison or
container protocols.
See [Frontend report reproducibility](differentiable_programming.md#frontend-report-reproducibility)
for how nested code constants contribute to reproducible reports.

## phase

### `structured_ansatz`

```python
build_structured_ansatz(coupling_matrix, reps=2, entanglement_gate="cz", threshold=1e-6) -> QuantumCircuit
```
Generalized topology-informed ansatz. Places entangling gates only between physically connected qubits.

### `lindblad_engine.LindbladSyncEngine`

```python
engine = LindbladSyncEngine(K, omega, gamma=0.1, max_dense_gib=None)
result = engine.evolve(
    t_max, n_steps=100, method="trajectory", initial_state=None,
    n_traj=20, seed=42, observables=None, max_dense_gib=None,
    density_atol=None, density_rtol=None,
)
```
Excitation-transfer density and statevector trajectory solver. Its finite
non-negative `gamma` is a transfer rate; the amplitude/dephasing channels live
in the separate `LindbladKuramotoSolver` and `tensor_jump` owners.
Lower-level Lindblad Kuramoto solver inputs use the same strict numeric boundary
as the gate-model XY path: coupling, frequency, and damping-rate values must be
explicit real numeric values, not strings, booleans, objects, or complex values
that NumPy could silently coerce before validation.

For `method="density_matrix"`, an explicit `initial_state` must be a finite
float64/complex128 matrix with matching shape, unit trace, Hermiticity and
positive semidefiniteness within absolute `1e-10`. Admission copies the original
values before dense setup and checks the active allowance even with cached
operators. The density route retains its ten-qubit limit; this input/operator
allowance does not bound trajectory ensemble histories.

`density_atol` and `density_rtol` optionally set the density integrator's
positive finite tolerances. Omitted values preserve the original SciPy
defaults. A relative tolerance below SciPy's float64 floor is refused, and
trajectory mode refuses both density controls instead of ignoring them.

`lindblad.LindbladKuramotoSolver.run()` additionally accepts keyword-only
`initial_density_matrix`, `atol` and `rtol`. Its `dt` sets output spacing and its
execution reservation includes the density history. See the
[Lindblad API and analytic reference](lindblad.md#analytic-single-qubit-reference)
for basis ordering, defaults and a same-state comparison.

The original product facade also exposes `materialise_mcwf_ensemble_evidence`
over a validated, explicitly seeded `BoundedOpenSystemObjectiveCase`. This
separate companion records effective amplitude/dephasing rates, ordered child
seeds, complete R histories, sample variance and standard error. At zero
horizon the ensemble has one aligned time sample; a single trajectory has no
estimated sampling uncertainty. See [source-bound sampling evidence](open_system_mcwf_product.md#source-bound-sampling-evidence)
for the estimand, source identity and explicit confidence/time-error limits.

### `xy_kuramoto.QuantumKuramotoSolver`

```python
QuantumKuramotoSolver(
    n_oscillators,
    K_coupling,
    omega_natural,
    trotter_order=None,
    evolution_config=None,
)
    .build_hamiltonian() -> SparsePauliOp
    .evolve(time, trotter_steps=None) -> QuantumCircuit
    .measure_order_parameter(statevector) -> tuple[float, float]  # (R, psi)
    .run(t_max: float, dt: float, trotter_per_step: int | None = None) -> dict  # times, R
```

`TrotterEvolutionConfig` carries the default Trotter order and repetition
counts. `run()` uses exact labelled time boundaries: when `t_max` is not an
integer multiple of `dt`, the final interval is shortened so the state evolution
and returned `times[-1]` both end at `t_max`.

### `trotter_upde.QuantumUPDESolver`

```python
QuantumUPDESolver(n_layers=16, knm=None, omega=None)
    .build_hamiltonian() -> SparsePauliOp
    .step(dt, shots=10000) -> dict  # per_layer_R, global_R
    .run(n_steps, dt, shots=10000) -> dict
```

### `phase_vqe.PhaseVQE`

```python
PhaseVQE(K: np.ndarray, omega: np.ndarray, ansatz_reps: int = 2, threshold: float = 0.01)
    .solve(optimizer="COBYLA", maxiter=200, seed: int | None = None) -> dict
```

### `pulse_shaping` (added April 2026)

PMP-optimal ICI pulse sequences (Liu *et al.* 2023) and the unified
$(\alpha,\beta)$-hypergeometric pulse family (Ventura Meinersen *et al.*,
arXiv:2504.08031). All compute paths are Rust-accelerated:

| Function | Speedup vs Python |
|----------|------------------:|
| `hypergeometric_envelope_batch` (10k points) | 44× |
| `ici_three_level_evolution_batch` (2k points) | 1,665× |
| `ici_mixing_angle_batch` | parity-checked |

```python
from scpn_quantum_control.phase.pulse_shaping import (
    build_ici_pulse,
    build_hypergeometric_pulse,
    ici_three_level_evolution,
    hypergeometric_envelope,
    build_trotter_pulse_schedule,
)

# ICI pulse with Lindblad decay simulation
pulse = build_ici_pulse(t_total=2.0, omega_0=20.0, gamma_decay=0.05, n_points=500)
populations = ici_three_level_evolution(pulse)  # shape (500, 3) — P_g, P_e, P_s

# (α,β)-hypergeometric envelope (STIRAP-optimal: α=β=0.5)
hpulse = build_hypergeometric_pulse(t_total=1.0, omega_0=10.0, alpha=0.5, beta=0.5)

# Build a complete Trotter pulse schedule from a coupling matrix
schedule = build_trotter_pulse_schedule(n_qubits=4, k_matrix=K, t_step=0.1)
```

### `hardware.openpulse_control` (added May 2026)

OpenPulse schedule and calibration workflow surfaces for IBM pulse-level lanes.

```python
from scpn_quantum_control.hardware.openpulse_control import (
    compile_hypergeometric_openpulse_schedule,
    build_rabi_amplitude_calibration_workflow,
    estimate_rabi_pi_amplitude,
)

openpulse_schedule = compile_hypergeometric_openpulse_schedule(
    hpulse,
    qubit=1,
    dt=2.22e-10,
)
workflow = build_rabi_amplitude_calibration_workflow(
    backend_name="ibm_fez",
    qubit=1,
    amplitude_grid=[0.1, 0.2, 0.3, 0.4, 0.5],
    shots=4096,
    dt=2.22e-10,
)
fit = estimate_rabi_pi_amplitude(
    amplitudes=[0.1, 0.2, 0.3, 0.4, 0.5],
    excited_population=[0.05, 0.23, 0.61, 0.92, 0.71],
)
```
These routines are calibration-gated and no-submit by design; they create
reviewable pulse/control artefacts without contacting provider endpoints.

## hardware

### `qubit_mapper.dynq_initial_layout` (added April 2026)

Topology-agnostic qubit placement via Louvain community detection on a
calibration-weighted QPU graph. Implements the DynQ method
(Liu *et al.*, arXiv:2601.19635). Quality scoring is Rust-accelerated.

```python
from scpn_quantum_control.hardware.qubit_mapper import dynq_initial_layout

result = dynq_initial_layout(
    gate_errors={(i, j): error_rate for ...},
    circuit_width=4,
    readout_errors={i: error_rate for ...},
    seed=42,
)
result.initial_layout       # list[int] — physical qubits to use
result.selected_region      # ExecutionRegion — quality_score, connectivity, etc.
```

See [`dynq_qubit_mapping.md`](dynq_qubit_mapping.md) for the full
theory and Qiskit transpiler integration recipe.

## mitigation (highlights — see also `mitigation_api.md`)

### `symmetry_decay` — GUESS (added April 2026)

Physics-informed zero-noise extrapolation using the conserved
$\sum Z_i$ as the guide observable for the XY Hamiltonian. Used as
both the noise calibration and the headline scientific result of the
April 2026 ibm_kingston Phase 1 campaign.

```python
from scpn_quantum_control.mitigation.symmetry_decay import (
    learn_symmetry_decay,
    guess_extrapolate,
    xy_magnetisation_ideal,
)

n = 4
s_ideal = xy_magnetisation_ideal(n, "ground")
model = learn_symmetry_decay(
    ideal_symmetry_value=s_ideal,
    noisy_symmetry_values=[3.92, 3.65, 3.10],   # at noise scales 1, 3, 5
    noise_scales=[1, 3, 5],
)
result = guess_extrapolate(target_noisy_value=0.45,
                            symmetry_noisy_value=3.92,
                            decay_model=model)
result.mitigated_value     # corrected target observable
```

See [`symmetry_decay_guess.md`](symmetry_decay_guess.md) for the full
theory and a worked Phase 1 example.

## control

### `topological_optimizer.TopologicalCouplingOptimizer`

```python
TopologicalCouplingOptimizer(n_qubits, initial_K, omega, learning_rate=0.05, dt=1.0, *, rng=None)
    .step(n_samples=5) -> dict  # K_updated, p_h1_current, gradient_norm
    .optimize(steps=10, n_samples=3) -> list[dict]
```
Rewires graph topology to minimise topological defects ($p_{h1}$)  in the quantum state.
The optimizer owns its random generator (`rng`, a `numpy.random.Generator`). It draws
the perturbation directions and seeds the simulated measurement shots, so a seeded
generator makes a run reproducible. The global NumPy random state is never used.

### `hardware_topological_optimizer.HardwareTopologicalOptimizer`

Hardware-in-the-loop variant using real IBM QPU measurement counts for topological optimization.
It accepts the same keyword-only `rng` for its perturbation directions; shots come from the runner.

### `qaoa_mpc.QAOA_MPC`

```python
QAOA_MPC(B_matrix, target_state, horizon, p_layers=2)
    .build_cost_hamiltonian() -> SparsePauliOp
    .optimize(seed=None, *, max_dense_gib=None) -> np.ndarray  # action sequence
```

`horizon` is the qubit count, so the circuit is simulated as a `2**horizon`
statevector. `optimize()` checks admission once before the optimiser runs — not
inside the cost function COBYLA calls up to two hundred times — and raises
`DenseAllocationError` if the budget cannot hold it. Two objects of the
statevector's size are accounted for: the state is live while the expectation
value, and later `probabilities()`, build a second array of the same dimension.

### `closed_loop_analysis`

```python
analyse_closed_loop_response(response, target, tolerance=0.05)
evaluate_closed_loop_policy(policy, requested_rounds=32, backend=None)
run_closed_loop_control(controller, n_rounds=32, seed=0)
measure_closed_loop_latency_budget(controller, n_rounds=32, budget=ClosedLoopLatencyBudget())
build_closed_loop_publication_package(latency_report=latency_report)
```

The closed-loop analysis route classifies software-in-the-loop feedback
responses, gates hardware requests behind an explicit policy, measures local
per-round latency budgets with replayable samples, and builds a publication
scaffold that keeps software simulation, provider-prepared dynamic circuits,
and live closed-loop QPU evidence separate.

### `vqls_gs.VQLS_GradShafranov`

```python
VQLS_GradShafranov(n_qubits=4, source_width=0.05, imag_tol=0.1)
    .discretize() -> tuple[np.ndarray, np.ndarray]  # (A, b)
    .build_ansatz(reps=2) -> QuantumCircuit
    .solve(
        reps=2,
        maxiter=200,
        seed=None,
        n_restarts=1,
        residual_tol=1e-10,
        allow_classical_refinement=True,
    ) -> np.ndarray  # residual-certified psi profile
    .solve_with_diagnostics(...) -> VQLSGradShafranovResult
```

`solve()` first evaluates the variational VQLS ansatz against the bounded
one-dimensional Poisson/Laplacian proxy system `A x = b`.  The returned vector is
accepted only when its relative residual is within `residual_tol`; otherwise,
for the SPD Laplacian system built by `discretize()`, the default path repairs
the result with `np.linalg.solve(A, b)` and records
`method="direct_spd_residual_repair"` in `last_result`.
Set `allow_classical_refinement=False` to inspect the raw variational failure
through `solve_with_diagnostics()`; `solve()` raises instead of returning an
unverified high-residual profile.

`VQLSGradShafranovResult` exposes the returned solution, relative residual,
residual tolerance, variational candidate, variational residual, convergence
flags, direct-reference error, optimiser metadata, restart count, method label,
condition number, `model_boundary="1d_poisson_laplacian_proxy"`, and
`is_full_grad_shafranov_equilibrium=False`. The class name remains for API
compatibility; this surface is not a full Grad-Shafranov equilibrium solver.

### `qpetri.QuantumPetriNet`

```python
QuantumPetriNet(n_places, n_transitions, W_in, W_out, thresholds=None)
    .encode_marking(marking) -> QuantumCircuit
    .step_report(marking) -> QuantumPetriStepReport
    .step(marking, shots=1000) -> np.ndarray  # new marking
    .run_campaign(markings) -> QuantumPetriCampaignReport
```
Uses Rust kernels from `scpn_quantum_engine` for transition activity,
state-metric evaluation, and finite-shot sampling when the extension is
available; otherwise uses deterministic NumPy fallback paths.

### `q_disruption.QuantumDisruptionClassifier`

```python
QuantumDisruptionClassifier(n_features=11, n_layers=3)
    .predict(features: np.ndarray) -> float  # risk score [0, 1]
    .train(X, y, epochs=10, lr=0.01)
```

### `q_disruption_iter`

```python
ITERFeatureSpec()  # 11 ITER disruption features with min/max ranges
normalize_iter_features(raw: np.ndarray) -> np.ndarray  # min-max to [0, 1]
generate_synthetic_iter_data(n_samples, disruption_fraction=0.3, allow_synthetic=True) -> (X, y)
from_fusion_core_shot(
    shot_data: dict,
    allow_center_defaults=False,
    allow_density_proxy=False,
) -> (features, label, warnings)
DisruptionBenchmark(n_train=100, n_test=50, allow_synthetic=True).run(epochs=10) -> dict
scpn_control_bridge_dependency_contract() -> dict
validate_scpn_control_bridge_dependency_contract(payload: dict) -> dict
```

The bridge dependency contract mirrors the `scpn-control` fail-closed facade
requirements without importing that package. It records the required
`QuantumDisruptionClassifier(seed=...).predict(normalised_iter_features)` API,
the 11-feature ITER ordering, declared centre-default policy, Qiskit core
dependencies, optional provider families, CONTROL report schemas, and the
downstream non-admission policy.

## applications

### `honesty_kits` and packaged-dataset privacy

```python
list_domain_application_honesty_kits() -> tuple[DomainApplicationHonestyKit, ...]
get_domain_application_honesty_kit(kit_id) -> DomainApplicationHonestyKit
get_domain_application_honesty_kit_for_dataset(dataset_id) -> DomainApplicationHonestyKit
audit_application_benchmark_privacy() -> tuple[ApplicationBenchmarkPrivacyAudit, ...]
build_application_honesty_audit_report() -> ApplicationHonestyAuditReport
render_application_honesty_audit_markdown(report) -> str
```

Immutable domain policy records cover power-grid, Josephson, EEG-like, and
ITER-inspired routes. They bind support status, data origin, synthetic-only
policy, allowed uses, caveats, forbidden claims, and simulation-only forecasting tags.
The privacy audit validates only versioned packaged benchmark artifacts and
fails closed on provenance or licence-boundary mismatch. See
[Domain Application Honesty Kits](application_honesty_kits.md) and the
[complete source-derived API reference](api/application_honesty_kits.md).

### `eeg_classification`

```python
eeg_plv_to_vqe(plv_matrix, natural_frequencies, reps=2, threshold=0.1) -> EEGVQEResult
eeg_quantum_kernel(state_a, state_b) -> float
```
EEG state classification pipeline using Phase Locking Value (PLV) matrices and Structured VQE.

### `quantum_reservoir`

```python
reservoir_features(x, K, omega=None, t=1.0, max_weight=2, max_dense_gib=None) -> ReservoirResult
reservoir_feature_matrix(X, K, omega=None, t=1.0, max_weight=2, max_dense_gib=None) -> np.ndarray
reservoir_ridge_regression(X_train, y_train, K, omega=None, alpha=1.0, max_weight=2, t=1.0, max_dense_gib=None)
```

Small-system Kuramoto-XY QRC feature map with ridge readout. See
[Quantum Reservoir Computing](quantum_reservoir.md) for the named capability
boundary.

### `qrc_baseline`

```python
classical_esn_feature_matrix(X, reservoir_size, spectral_radius=0.9, input_scale=0.5, leak_rate=1.0, seed=0) -> np.ndarray
classical_esn_ridge_regression(X_train, y_train, reservoir_size, alpha=1.0, ...) -> ClassicalESNReadoutResult
compare_quantum_reservoir_to_esn(X_train, y_train, K, omega=None, alpha=1.0, max_weight=1, ...) -> QRCBaselineComparison
compare_quantum_reservoir_to_esn_holdout(X_train, y_train, X_validation, y_validation, K, ...) -> QRCHoldoutComparison
```

Deterministic classical ESN baseline and matched-feature QRC comparison. The
legacy comparison reports training-set MSE; the holdout API fits on training
rows and reports disjoint validation metrics without assuming either system
must win.

### `quantum_reservoir_product` and `surrogates`

```python
generate_synthetic_reservoir_task(task_kind, n_train, n_validation, seed) -> SyntheticReservoirDataset
certify_reservoir_training(dataset, K, ...) -> ReservoirTrainingCertificate
ReservoirLinearObjective(K, feature_labels, feature_weights, ...)
fit_gaussian_rbf_surrogate(inputs, targets, config=None) -> GaussianRBFSurrogate
certify_surrogate_fidelity(model, validation_inputs, exact_targets, thresholds=...) -> SurrogateFidelityCertificate
certify_surrogate_gradient(model, validation_inputs, exact_objective, ...) -> SurrogateGradientCertificate
propose_and_validate_surrogate_step(model, current_parameters, exact_objective, fidelity, ...) -> ExactValidatedSurrogateProposal
```

Held-out synthetic reservoir certificates, differentiable Gaussian-RBF classical
surrogate, train/validation leakage rejection, and exact local validation of an
unapplied co-design proposal. See [Quantum Reservoir Computing and Classical
Surrogates](quantum_reservoir.md). No hardware, provider, generalisation,
closed-loop, or advantage claim is implied.

### `forecasting` multimodal partial-observation product

```python
generate_synthetic_multimodal_dataset(config=None) -> SyntheticMultimodalDataset
fit_multimodal_ridge_forecaster(train, ridge=1.0, max_dense_gib=0.25) -> MultimodalRidgeForecaster
evaluate_point_forecast(forecast, batch) -> ForecastAccuracyCertificate
evaluate_partial_observation_batch(forecast, batch, observation_mask, weights=None) -> PartialObservationBatchCertificate
fit_residual_interval_calibrator(model, forecast, calibration, alpha=0.10) -> ResidualIntervalCalibrator
certify_interval_coverage(model, calibrator, interval, test) -> IntervalCoverageCertificate
plan_forecast_active_sensing(interval, batch, ...) -> ForecastActiveSensingBridge
forecast_to_controller_initialisation(interval, ...) -> ForecastControllerInitialisation
```

The multimodal forecasting package exposes digest-bound train/calibration/test custody, a missingness-aware
linear reference, partial-target scoring with complete known simulator
couplings, empirical split residual intervals, a no-submit active-sensing port,
and an unapplied controller proposal. See [Multimodal forecasting under partial
observation](multimodal_forecasting.md). Domain tags are stylised simulations;
no real-domain, inference, provider, hardware, control, safety, or deployment
claim is implied.

## mitigation

### `compound_mitigation`

```python
compound_mitigate_pipeline(target_circuit, target_counts, run_on_backend, expected_parity, ...)
```
Combines CPDR with Z2 Symmetry Verification for order-of-magnitude noise reduction.

### `zne`

```python
zne_extrapolate(noise_scales: list[int], expectation_values: list[float], order: int = 1) -> ZNEResult
```
Richardson extrapolation to zero noise.

### `dd`

```python
insert_dd_sequence(circuit: QuantumCircuit, idle_qubits: list[int], sequence: DDSequence = DDSequence.XY4) -> QuantumCircuit
```

## hardware

### `fast_classical`

```python
fast_sparse_evolution(K, omega, t_total, n_steps, initial_state=None, delta=0.0) -> dict
```
High-performance sparse evolution engine. Bypasses circuit overhead; supports N=20 systems.

For the XY model (`delta == 0.0`), the function uses the optional Rust
`build_sparse_xy_hamiltonian` backend when the extension is importable at module
load time. When the extension is absent, or when nonzero XXZ anisotropy is
requested, it deterministically falls back to the Python/Qiskit
`knm_to_xxz_hamiltonian` sparse path. Runtime dispatch uses explicit
`None` checks rather than optimisation-sensitive assertions, so the fallback
contract is the same under normal and optimised Python execution.

### `runner.HardwareRunner`

```python
HardwareRunner(...)
    .connect()
    .transpile(circuit) -> QuantumCircuit
    .run_sampler(circuits, shots=10000, name="experiment") -> list[JobResult]
```

The default IBM instance CRN is read via `SCPNConfig.ibm_instance`
(see `config` below) when the `[config]` extra is installed, falling
back to `SCPN_IBM_CRN` and then the legacy `SCPN_IBM_INSTANCE`
environment variable otherwise.

### `backends` — plugin registry

```python
from scpn_quantum_control.hardware import (
    describe_backend, describe_hal_backend_profile, get_backend, list_backends,
    list_hal_backend_descriptors, list_quantum_backends,
    register_backend, discover_backends,
)

list_backends()                         # ['qiskit_ibm', 'pennylane', ...]
backend = get_backend("qiskit_ibm")     # BackendProtocol instance
backend.name                            # 'qiskit_ibm'
backend.is_available()                  # True iff installed + importable

descriptor = describe_backend("qiskit_ibm")
descriptor.provider                     # 'ibm_quantum'
descriptor.can_submit                   # True
descriptor.submit_requires_approval     # True
list_quantum_backends()                 # sorted QuantumBackendDescriptor list

hal_route = describe_hal_backend_profile("quera_bloqade")
hal_route.execution_mode                # 'cloud_neutral_atom_analog'
hal_route.adapter_module                # concrete HAL adapter owner
list_hal_backend_descriptors()          # every built-in HAL route profile

# Third-party plugin — register via entry_points in pyproject.toml
# [project.entry-points."scpn_quantum_control.backends"]
# acme_trapped_ion = "acme_plugin:AcmeBackend"
discover_backends()                     # scan entry_points group
```

Every registered backend exposes `name: str` and `is_available() ->
bool`. Discovery is lazy; one broken plugin never blocks the rest.
The HAL descriptor helpers are metadata-only: they do not import provider
SDKs, authenticate, inspect queues, or submit jobs.

### `hal` — provider-neutral execution contract

```python
from scpn_quantum_control.hardware import (
    BackendProfile,
    AzureQuantumHALAdapter,
    BraketLocalHALAdapter,
    CirqLocalHALAdapter,
    DWaveLeapHALAdapter,
    HardwareAbstractionLayer,
    IonQCloudHALAdapter,
    IQMHALAdapter,
    OQCHALAdapter,
    PasqalPulserHALAdapter,
    PennyLaneDeviceHALAdapter,
    QbraidRuntimeHALAdapter,
    QuandelaPercevalHALAdapter,
    QuEraBloqadeHALAdapter,
    QuantinuumCloudHALAdapter,
    RigettiQCSHALAdapter,
    QiskitAerHALAdapter,
    QuantumBackend,
    QuantumWorkload,
    azure_openqasm3_to_workload,
    braket_circuit_to_workload,
    bloqade_ahs_workload,
    built_in_backend_profiles,
    cirq_circuit_workload,
    dwave_bqm_workload,
    ionq_qis_workload,
    iqm_qiskit_workload,
    oqc_openqasm3_workload,
    pulser_sequence_workload,
    pennylane_gate_workload,
    provider_optional_dependency_matrix,
    qbraid_program_to_workload,
    quandela_perceval_workload,
    quantinuum_tket_workload,
    rigetti_quil_workload,
    qiskit_circuit_to_workload,
)

profiles = built_in_backend_profiles()
hal = HardwareAbstractionLayer(profiles)
```

`BackendProfile` records the provider, broker, modality, SDK package,
accepted IR formats, cloud/submission policy, and capability limits. The HAL
validates workload IR, qubit count, shots, backend registration, and explicit
approval before delegating to an injected `QuantumBackend`.

Qiskit adapters are concrete HAL implementations. `qiskit_circuit_to_workload`
uses QPY encoded as base64 for high-fidelity Qiskit circuit transfer, while
`qiskit_circuit_to_qasm3_workload` is available for OpenQASM 3 routes when
`qiskit-qasm3-import` is installed.

```python
from qiskit import QuantumCircuit

qc = QuantumCircuit(1, 1)
qc.x(0)
qc.measure(0, 0)

hal = HardwareAbstractionLayer.with_builtin_profiles()
hal.register_backend(QiskitAerHALAdapter(hal.profile("local_qiskit_aer")))
job = hal.submit("local_qiskit_aer", qiskit_circuit_to_workload(qc, workload_id="x", shots=128))
counts = hal.result(job).counts
```

Braket adapters cover the local SDK simulators and AWS Braket device submission
surface. `BraketLocalHALAdapter` runs local SV/DM simulators; `BraketAwsHALAdapter`
requires an injected device or device ARN and still passes through HAL approval
gating. Both AWS Braket and IBM Runtime cloud adapters can opt into a paired
no-submit capability probe and calibration age limit. That probe is called at
submission time and checks the configured target and requested resources before
provider `run()`; without it, approval does not qualify calibration freshness.

```python
from braket.circuits import Circuit

circuit = Circuit().h(0).cnot(0, 1)
hal = HardwareAbstractionLayer.with_builtin_profiles()
hal.register_backend(BraketLocalHALAdapter(hal.profile("local_braket_sv")))
result = hal.result(
    hal.submit(
        "local_braket_sv",
        braket_circuit_to_workload(circuit, workload_id="bell", shots=128),
    )
)
```

Azure Quantum adapters use injected `Target` objects or explicit target
factories. They do not create workspaces or read credentials during HAL
construction.

```python
hal = HardwareAbstractionLayer.with_builtin_profiles()
hal.register_backend(
    AzureQuantumHALAdapter(
        hal.profile("azure_quantum_ionq_simulator"),
        target=target,
    )
)
job = hal.submit(
    "azure_quantum_ionq_simulator",
    azure_openqasm3_to_workload(
        "OPENQASM 3.0;\nqubit[1] q;\nbit[1] c;\nh q[0];",
        workload_id="azure_h",
        n_qubits=1,
        shots=128,
    ),
    approval_id="approved-run",
)
```

The local Cirq adapter layer provides `CirqLocalHALAdapter` and
`cirq_circuit_workload()`. It executes through an injected Cirq simulator or
simulator factory, normalises measurement histograms into HAL counts, and keeps
local execution on the same lifecycle surface as the cloud adapters.

```python
hal = HardwareAbstractionLayer.with_builtin_profiles()
hal.register_backend(
    CirqLocalHALAdapter(
        hal.profile("local_cirq"),
        circuit_factory=cirq_circuit_factory,
        simulator_factory=cirq_simulator_factory,
    )
)
job = hal.submit(
    "local_cirq",
    cirq_circuit_workload(cirq_payload, workload_id="cirq_bell", n_qubits=2, shots=128),
)
```

The direct OQC adapter layer provides `OQCHALAdapter` and
`oqc_openqasm3_workload()`. It consumes OpenQASM 3 programs, validates the
program header, submits through an injected QCAAS-style client or client
factory, and normalises provider counts into HAL counts. Remote execution
remains approval-gated.

`snapshot_from_oqc_target()` provides the matching no-submit readiness path for
injected OQC target metadata or metadata JSON. It records target name, qubit
count, declared OpenQASM/QIR support, native gate set, shot and circuit limits,
queue depth, online state, simulator flag, topology, and calibration timestamp
without calling QCAAS submission APIs.

```python
hal = HardwareAbstractionLayer.with_builtin_profiles()
hal.register_backend(
    OQCHALAdapter(
        hal.profile("oqc_cloud"),
        client_factory=calibrated_oqc_client_factory,
        target="Lucy",
    )
)
job = hal.submit(
    "oqc_cloud",
    oqc_openqasm3_workload(openqasm3_program, workload_id="oqc_bell", n_qubits=2, shots=128),
    approval_id="approved-run",
)
```

`provider_optional_dependency_matrix()` reports the optional import names and
missing import names for every built-in HAL route without importing SDKs or
touching provider networks.

The `scpn-provider-smoke` command exposes the same no-network matrix for
operator preflight checks after installing provider extras. The portable
`[providers]` extra covers routes whose SDKs resolve cleanly together; D-Wave,
IQM, and QuEra remain dedicated extras for isolated runner environments.
Use `--backend` or `--sdk-package` to turn the command into a narrow preflight
gate, and use `--plan-isolated` to print deterministic virtual-environment
lanes for `dwave_leap`, `iqm_cloud`, and `quera_bloqade`.

The direct Quandela adapter layer provides `QuandelaPercevalHALAdapter` and
`quandela_perceval_workload()`. It consumes `scpn.quandela.perceval.v1`
photonic plans, validates modes, input occupations, optical components, and
postselection bounds, and executes through an injected Perceval processor or
sampler factory. Remote execution remains approval-gated.

```python
hal = HardwareAbstractionLayer.with_builtin_profiles()
hal.register_backend(
    QuandelaPercevalHALAdapter(
        hal.profile("quandela_cloud"),
        processor_factory=calibrated_quandela_processor_factory,
        sampler_factory=calibrated_perceval_sampler_factory,
    )
)
job = hal.submit(
    "quandela_cloud",
    quandela_perceval_workload(photonic_plan, workload_id="quandela_pair", n_modes=2, shots=128),
    approval_id="approved-run",
)
```

`snapshot_from_quandela_processor()` provides the matching no-submit readiness
path for injected Quandela processor metadata or metadata JSON. It records
processor name, mode count, declared Perceval/OpenQASM/MLIR support, optical
component set, photonic feature flags, shot and circuit limits, queue depth,
online state, simulator flag, topology, and calibration timestamp without
calling processor or sampler APIs.

The direct D-Wave Leap adapter layer provides `DWaveLeapHALAdapter` and
`dwave_bqm_workload()`. It consumes `scpn.dwave.bqm.v1`, validates binary
quadratic model structure, submits through an injected D-Wave sampler or
caller-supplied sampler factory, and normalises sample-set occurrences into HAL
counts. Remote Leap execution remains approval-gated.

```python
hal = HardwareAbstractionLayer.with_builtin_profiles()
hal.register_backend(
    DWaveLeapHALAdapter(
        hal.profile("dwave_leap"),
        sampler_factory=calibrated_dwave_sampler_factory,
    )
)
job = hal.submit(
    "dwave_leap",
    dwave_bqm_workload(
        linear={"0": -1.0, "1": 0.5},
        quadratic={("0", "1"): -0.25},
        workload_id="dwave_pair",
        n_variables=2,
        reads=128,
    ),
    approval_id="approved-run",
)
```

`snapshot_from_dwave_solver()` provides the matching no-submit readiness path
for injected D-Wave solver metadata or metadata JSON. It records solver name,
qubit count, declared BQM/Ising/QUBO/MLIR support, annealing topology, read
limits, queue/load estimate, online state, simulator flag, category, and last
update timestamp without calling sampler APIs.

The direct IonQ adapter uses the IonQ Quantum Cloud API v0.4 job lifecycle:
`POST /jobs`, `GET /jobs/{id}`, `GET /jobs/{id}/results/probabilities`, and
`PUT /jobs/{id}/status/cancel`. It accepts IonQ QIS JSON payloads through
`ionq_qis_workload()`, keeps API keys outside the workload, and still requires
HAL approval before submission.

```python
hal = HardwareAbstractionLayer.with_builtin_profiles()
hal.register_backend(
    IonQCloudHALAdapter(
        hal.profile("ionq_cloud"),
        api_key=ionq_api_key,
        backend="simulator",
    )
)
job = hal.submit(
    "ionq_cloud",
    ionq_qis_workload(
        [{"gate": "h", "target": 0}, {"gate": "cnot", "control": 0, "target": 1}],
        workload_id="ionq_bell",
        n_qubits=2,
        shots=128,
    ),
    approval_id="approved-run",
)
```

The direct IQM adapter layer provides `IQMHALAdapter` and
`iqm_qiskit_workload()`. It uses the IQM Qiskit provider path lazily, accepts
injected backend objects for tests or calibrated execution routes, encodes
circuits as QPY-backed `qiskit_qpy` workloads, and preserves HAL approval
gating for remote submission.
`snapshot_from_iqm_backend()` provides the matching no-submit readiness path for
injected IQM backend metadata or metadata JSON. It records target name, qubit
count, declared QPY/Qiskit/OpenQASM support, native gate set, shot and circuit
limits, queue depth, online state, simulator flag, architecture name, and
calibration timestamp without running a circuit.

```python
hal = HardwareAbstractionLayer.with_builtin_profiles()
hal.register_backend(
    IQMHALAdapter(
        hal.profile("iqm_cloud"),
        server_url=iqm_server_url,
        quantum_computer="garnet",
    )
)
job = hal.submit(
    "iqm_cloud",
    iqm_qiskit_workload(qiskit_circuit, workload_id="iqm_bell", shots=128),
    approval_id="approved-run",
)
```

The direct Pasqal adapter layer provides `PasqalPulserHALAdapter` and
`pulser_sequence_workload()`. It consumes the repository's
`pulser_sequence_plan_v1` neutral-atom export schema, validates register
coordinates, Rabi envelope points, detuning terms, interaction terms, and FIM
feedback terms, then submits through an injected Pasqal client or
caller-supplied client factory. Automatic client construction is
calibration-gated.

```python
hal = HardwareAbstractionLayer.with_builtin_profiles()
hal.register_backend(
    PasqalPulserHALAdapter(
        hal.profile("pasqal_cloud"),
        client_factory=calibrated_pasqal_client_factory,
        target="FRESNEL",
    )
)
job = hal.submit(
    "pasqal_cloud",
    pulser_sequence_workload(pulser_plan, workload_id="pasqal_pair", n_qubits=2, shots=128),
    approval_id="approved-run",
)
```

`snapshot_from_pasqal_target()` provides the matching no-submit readiness path
for injected Pasqal target metadata or metadata JSON. It records target name,
atom count, declared Pulser/Pasqal IR/OpenQASM/MLIR support, supported bases,
channel declarations, shot and sequence limits, queue depth, online state,
simulator flag, lattice geometry, and calibration timestamp without calling
Pasqal submission APIs.

PennyLane, qBraid, and Strangeworks adapters are concrete HAL routes, not registry aliases.
`PennyLaneDeviceHALAdapter` executes strict native-gate payloads on a local
PennyLane device and fails closed on unsupported gates, wrong gate arity,
non-integer or duplicate wires, wrong rotation-parameter counts, boolean
parameters, and non-finite rotation parameters before plugin loading. Its local
device name is trimmed and rejected when empty or when it contains control
characters before PennyLane plugin dispatch, and `device_kwargs` are forwarded
unchanged to `qml.device(...)`. This preserves installed PennyLane plugin
breadth without claiming provider hardware execution. `QbraidRuntimeHALAdapter`
uses injected qBraid devices or providers and still requires the HAL approval
token for cloud submission. `snapshot_from_qbraid_device()` also normalises
qBraid catalogue `program_specs` into HAL IR tokens and records the resolved
broker route without submitting work. `StrangeworksComputeHALAdapter` follows
the same dynamic-catalog contract for injected Strangeworks backends or
workspaces. `snapshot_from_strangeworks_backend()` normalises Strangeworks
catalogue program declarations such as `available_programs` into HAL IR tokens,
records the resolved broker route, and treats backend `state`/`availability`
metadata as no-submit readiness evidence.

```python
hal = HardwareAbstractionLayer.with_builtin_profiles()
hal.register_backend(PennyLaneDeviceHALAdapter(hal.profile("local_pennylane")))
pl_result = hal.result(
    hal.submit(
        "local_pennylane",
        pennylane_gate_workload(
            [{"gate": "h", "wires": [0]}, {"gate": "cnot", "wires": [0, 1]}],
            workload_id="pl_bell",
            n_qubits=2,
            shots=128,
        ),
    )
)

hal.register_backend(QbraidRuntimeHALAdapter(hal.profile("qbraid_ionq"), device=qbraid_device))
qbraid_job = hal.submit(
    "qbraid_ionq",
    qbraid_program_to_workload(
        "OPENQASM 3.0;\nqubit[1] q;\nbit[1] c;\nh q[0];",
        workload_id="qbraid_h",
        ir_format="openqasm3",
        n_qubits=1,
        shots=128,
    ),
    approval_id="approved-run",
)
```

```python
hal.register_backend(
    StrangeworksComputeHALAdapter(
        hal.profile("strangeworks_compute"),
        workspace=strangeworks_workspace,
        backend_id="ionq.simulator",
    )
)
sw_job = hal.submit(
    "strangeworks_compute",
    strangeworks_program_to_workload(
        "OPENQASM 3.0;",
        workload_id="sw_openqasm",
        ir_format="openqasm3",
        n_qubits=1,
        shots=128,
    ),
    approval_id="approved-run",
)
```

The direct QuEra/Bloqade adapter layer provides `QuEraBloqadeHALAdapter` and
`bloqade_ahs_workload()`. It consumes the repository's `bloqade_ahs_plan_v1`
neutral-atom export schema, validates atom geometry and piecewise schedules,
runs an injected Bloqade local or remote routine with `run(shots=..., name=...)`,
normalises `fetch()`/`report()` bitstrings or count mappings into HAL counts,
and cancels batches that expose `cancel()`. Automatic provider-object
construction remains calibration-gated; production callers inject the calibrated
Bloqade routine or a routine factory.
`snapshot_from_quera_bloqade()` provides the matching no-submit readiness path
for injected Bloqade routine metadata or metadata JSON. It records target name,
atom count, declared Bloqade/Braket AHS/MLIR support, native analogue
operations, shot and circuit limits, queue depth, online state, simulator flag,
lattice geometry, and calibration timestamp without running a routine.

```python
hal = HardwareAbstractionLayer.with_builtin_profiles()
hal.register_backend(
    QuEraBloqadeHALAdapter(
        hal.profile("quera_bloqade"),
        routine=calibrated_bloqade_routine,
        routine_name="aquila-approved-route",
    )
)
job = hal.submit(
    "quera_bloqade",
    bloqade_ahs_workload(
        bloqade_ahs_plan,
        workload_id="quera_rydberg_pair",
        n_qubits=2,
        shots=128,
    ),
    approval_id="approved-run",
)
```

The direct Quantinuum adapter layer provides `QuantinuumCloudHALAdapter` and
`quantinuum_tket_workload()`. It follows the pytket-quantinuum execution path:
construct a pytket `Circuit`, compile it with
`QuantinuumBackend.get_compiled_circuit(...)`, submit with
`process_circuit(..., n_shots=...)`, inspect `circuit_status(...)`, retrieve
`get_result(...).get_counts()`, and cancel through `QuantinuumBackend.cancel`.
The direct route is tket-native; OpenQASM 3, QIR, or MLIR must be translated
before submission.

```python
quantinuum_machine = "H1-1E"
hal = HardwareAbstractionLayer.with_builtin_profiles()
hal.register_backend(
    QuantinuumCloudHALAdapter(
        hal.profile("quantinuum_cloud"),
        machine=quantinuum_machine,
    )
)
job = hal.submit(
    "quantinuum_cloud",
    quantinuum_tket_workload(
        {"name": "h_sample", "qubits": 1},
        workload_id="quantinuum_h",
        n_qubits=1,
        shots=128,
    ),
    approval_id="approved-run",
)
```

The direct Rigetti adapter layer provides `RigettiQCSHALAdapter` and
`rigetti_quil_workload()`. It follows the pyQuil `QuantumComputer` execution
path: construct a Quil `Program`, wrap it in a shot loop, compile it with the
selected QCS quantum computer, run the compiled executable, and normalise the
`ro` readout register into HAL counts. The route is still approval-gated by
HAL, and direct execution accepts Quil workloads only; OpenQASM or MLIR must be
translated before submission.
`snapshot_from_rigetti_qcs()` provides the matching no-submit readiness path
for injected Rigetti QCS `QuantumComputer` metadata or metadata JSON. It records
target name, qubit count, declared Quil/OpenQASM support, native gate set, shot
and queue limits, online state, simulator flag, compiler versions, and
calibration timestamp without compiling or running a program.

```python
rigetti_qc_name = "9q-square-qvm"
hal = HardwareAbstractionLayer.with_builtin_profiles()
hal.register_backend(
    RigettiQCSHALAdapter(
        hal.profile("rigetti_qcs"),
        quantum_computer_name=rigetti_qc_name,
    )
)
job = hal.submit(
    "rigetti_qcs",
    rigetti_quil_workload(
        "DECLARE ro BIT[1]\nH 0\nMEASURE 0 ro[0]",
        workload_id="rigetti_h",
        n_qubits=1,
        shots=128,
    ),
    approval_id="approved-run",
)
```

### `async_runner.AsyncHardwareRunner`

```python
import asyncio
from scpn_quantum_control.hardware import AsyncHardwareRunner

async def main():
    async_runner = AsyncHardwareRunner([runner_a, runner_b], max_concurrent=2)
    handles = await async_runner.submit_batch_async(
        [circuits_a, circuits_b], shots=4096, name="dla_parity",
    )
    results = await async_runner.wait_all_async(handles)

asyncio.run(main())
```

Fans out `sampler.run(...)` calls across one or more
`HardwareRunner` instances via `asyncio.to_thread`. Bounded by an
`asyncio.Semaphore`; round-robin across runners. Legacy sync
`HardwareRunner` remains unchanged.

For an already-approved connected runner, use a durable journal when the batch
must survive a process restart. This explicit helper preserves the original
circuits and requested shots:

```python
from pathlib import Path
from uuid import uuid4
from qiskit import QuantumCircuit
from scpn_quantum_control.hardware.async_runner import AsyncHardwareRunner
from scpn_quantum_control.hardware.runner import HardwareRunner, JobResult
from scpn_quantum_control.hardware.provider_job_journal import ProviderJobJournal

attempt_id = str(uuid4())

async def run_durable_batch(
    runner: HardwareRunner, circuits: list[QuantumCircuit], journal_root: Path,
    attempt_id: str,
) -> list[JobResult]:
    """Run an approved batch under the caller-retained attempt UUID."""
    journal = ProviderJobJournal(journal_root)
    async_runner = AsyncHardwareRunner(runner)
    handle = await async_runner.submit_one_async(
        circuits, shots=4096, journal=journal, attempt_id=attempt_id,
    )
    return await async_runner.wait_for_job_async(handle)
```

Keep the attempt UUID and operator-owned journal directory. A cold caller can
use `recover_job(journal, attempt_id)` to retrieve the bound original handle.
If dispatch lost its response, supply an operator-identified existing
`provider_job_id`; recovery verifies its native payload, target and shots.
`observe_job_async` is read-only, while `cancel_job_async` records intent and
checks the native status. Neither performs another submission. A cancellation
acknowledgement does not establish cancellation or a zero debit. Native and
partial evidence remains available; see the
[recoverable batch contract](hardware_guide.md#recoverable-asynchronous-batches).

### `provenance.capture_provenance`

```python
from scpn_quantum_control.hardware.provenance import capture_provenance

prov = capture_provenance()             # returns a JSON-serialisable dict
# prov["git"]["commit"], prov["runtime"]["python"], etc.
```

Records git commit + branch + dirty flag, Python / package /
`scpn_quantum_engine` versions, hostname (hashed when
`SCPN_ANONYMOUS_HOSTNAME=1`, also available via
`SCPNConfig.anonymous_hostname`), and UTC timestamp.

The git fields describe the checkout that tracks this package. For an installed
copy, or without Git, they are `"unknown"` and `dirty` is `None`.

## qec

### `biological_surface_code.BiologicalSurfaceCode`

```python
BiologicalSurfaceCode(K, threshold=1e-5)
    .verify_css_commutation() -> bool
    .estimate_logical_qubits() -> int
    .code_summary() -> dict[str, int | bool]
    .x_syndrome_from_z_errors(z_errors) -> np.ndarray
    .apply_z_correction(z_errors, correction) -> np.ndarray
```
Native topological error correction code mapped directly to the hierarchical SCPN coupling graph.
`K` must be a finite square symmetric zero-diagonal coupling matrix.
`threshold` must be finite and non-negative; edges with
`abs(K[i, j]) >= threshold` are data qubits.

### `biological_surface_code.BiologicalMWPMDecoder`

```python
BiologicalMWPMDecoder(code)
    .decode_z_errors(syndrome_x) -> np.ndarray
    .decode_and_apply(z_errors) -> tuple[np.ndarray, np.ndarray]
    .last_decoder_backend -> str
```
Minimum Weight Perfect Matching decoder using biological coupling strengths as distance metrics.
`syndrome_x` must be a one-dimensional binary vector with length equal
to the number of X stabilizers. Because this graph decoder does not
model rough boundaries, every connected component must have even
syndrome parity; odd component parity raises `ValueError` instead of
silently discarding an unmatched defect.
When Rust acceleration is installed, exact MWPM is used for defect sets
up to the current exact solver limit; larger defect sets automatically
fallback to the Python NetworkX decoder and expose the selected path via
`last_decoder_backend`.

### `biological_diagnostics.BiologicalSurfaceDiagnostics`

```python
analyse_biological_surface_code(code, node_domains=None, metadata=None)
    -> BiologicalSurfaceDiagnostics
```
Biology-oriented diagnostics over the coupling graph used by the biological
surface code. Reports weighted-degree and betweenness criticality, cycle-basis
burden, community modularity, and optional inter-domain coupling aggregates.

### `biological_pipeline.BiologicalQecExecution`

```python
run_biological_qec_execution(
    K,
    z_errors,
    threshold=1e-5,
    node_domains=None,
    metadata=None,
) -> BiologicalQecExecution
```
Campaign-facing end-to-end helper that constructs the biological code,
computes diagnostics, executes decode/correction, and emits JSON-serialisable
payloads via `BiologicalQecExecution.to_payload()`.

Batch lane:
```python
run_biological_qec_batch_execution(
    K,
    z_error_matrix,
    threshold=1e-5,
    node_domains=None,
    metadata=None,
) -> BiologicalQecBatchExecution
```
Aggregates multi-pattern campaign runs with decode-backend counts, success
rate, and mean syndrome/correction/residual metrics.

CLI entry point:
```bash
scpn-biological-qec-report --k K.npy --z-errors z.npy --output report.json
```
`--z-errors` accepts either a one-dimensional vector (single run) or a
two-dimensional matrix (batch campaign).

### `control_qec.ControlQEC`

```python
ControlQEC(distance=3, knm_weights=None)
    .simulate_errors(p_error, rng=None) -> tuple[np.ndarray, np.ndarray]
    .get_syndrome(err_x, err_z) -> tuple[np.ndarray, np.ndarray]
    .decode_and_correct(err_x, err_z) -> bool
```

Toric surface-code wrapper using the NetworkX MWPM decoder from
`control_qec.MWPMDecoder`. It supports optional K_nm-weighted matching and
rejects uncleared syndromes or non-trivial toric homology cycles. See the
[QEC decoder boundary](qec_decoder_boundary.md) for the shipped decoder scope
and explicit non-claims.

For dimension `d`, X/Z error and correction vectors have `2*d**2` binary
entries and each syndrome has `d**2` entries. `simulate_errors` samples the X
and Z channels independently; `decode_and_correct` succeeds only after both
residual syndromes and both toric winding parities are clear. K_nm weights alter
integer matching costs, not the selected primal/dual Manhattan path geometry.

## config — unified runtime configuration

Available via the `[config]` extra (pydantic-settings).

### `SCPNConfig`

```python
from scpn_quantum_control.config import SCPNConfig, get_config, reload_config

cfg = get_config()                  # process-wide singleton
cfg.anonymous_hostname              # bool — SCPN_ANONYMOUS_HOSTNAME
cfg.ibm_instance                    # str  — SCPN_IBM_CRN, fallback SCPN_IBM_INSTANCE
cfg.ibm_backend                     # str  — SCPN_IBM_BACKEND
cfg.ibm_channel                     # str  — "ibm_cloud" | "ibm_quantum"
cfg.ibm_shots                       # int  — default shot count
cfg.gpu_enable                      # bool — SCPN_GPU_ENABLE
cfg.jax_disable                     # bool — SCPN_JAX_DISABLE
cfg.result_dir                      # Path — results directory
cfg.figure_dir                      # Path — figure output directory
cfg.log_level                       # "DEBUG"|"INFO"|"WARNING"|"ERROR"|"CRITICAL"
cfg.log_format                      # "console" | "json"

# Tests that mutate os.environ must call reload_config():
monkeypatch.setenv("SCPN_IBM_SHOTS", "1024")
cfg = reload_config()               # discards cached instance
```

Layered sources, highest priority first:

1. Explicit kwargs: `SCPNConfig(ibm_shots=8192)`.
2. `SCPN_*`-prefixed environment variables.
3. A `.env` file in the current working directory.
4. Pydantic-declared defaults.

## logging_setup — structlog bootstrap

Available via the `[logging]` extra (structlog).

```python
from scpn_quantum_control.logging_setup import configure_logging, get_logger

configure_logging()                 # once, at application start
log = get_logger(__name__)
log.info("submitted_job", backend="ibm_kingston", shots=4096)
```

`configure_logging(level=None, format=None, force=False)`:

* `level` defaults to `SCPNConfig.log_level`.
* `format` defaults to `SCPNConfig.log_format`; non-TTY stderr
  auto-downgrades `console` → `json`.
* `force=True` reconfigures even if the same arguments have been
  applied before.

Stdlib `logging.getLogger(...).info(...)` calls route through the
same structlog processor chain — ISO-UTC timestamps, log-level tag,
stack info, context-var merging.

## structured_log_fallback — kwarg-tolerant fallback

Installed with the core package (no extra). Library modules obtain their
logger through this helper so structlog-style call sites stay valid when
the `[logging]` extra is absent:

```python
from scpn_quantum_control.structured_log_fallback import get_structured_logger

log = get_structured_logger(__name__)
log.warning("aer_unavailable", reason="boom", fallback="basic_simulator")
```

With structlog installed this returns the `logging_setup` logger; without
it, a `KwargTolerantLoggerAdapter` folds event kwargs into the message
(`aer_unavailable fallback='basic_simulator' reason='boom'`) instead of
raising `TypeError` from the stdlib logger — a minimal install previously
crashed on the first logged event (fixed 2026-07-16). Native stdlib
kwargs (`exc_info`, `stack_info`, `stacklevel`, `extra`) pass through
unchanged.

## accel — multi-language dispatcher

The `accel/` package exposes compute functions through a
Rust → Julia → Python chain. Rust is the default when the optional
`scpn-quantum-engine` wheel is installed. Julia kicks in via the
`[julia]` extra. Python is the always-available correctness floor.

```python
from scpn_quantum_control.accel import (
    order_parameter, last_tier_used, available_tiers,
    MultiLangDispatcher, dispatch,
)

r = order_parameter(theta)          # Rust (default) → Julia → Python
last_tier_used()                    # 'rust' | 'julia' | 'python' | None
available_tiers()                   # ['rust', 'julia'] on a full install

# Generic name-based dispatch
r = dispatch("order_parameter", theta)
```

Custom chain for a new compute function:

```python
from scpn_quantum_control.accel import MultiLangDispatcher

disp = MultiLangDispatcher([
    ("rust",   _rust_impl),         # ImportError falls through
    ("julia",  _julia_impl),        # RuntimeError falls through
    ("python", _python_impl),       # floor — MUST be last
])
result = disp(arg)
disp.last_tier                      # which tier served the call
```

See `docs/pipeline_performance.md` §"Multi-language accel chain" for
wall-time measurements and `docs/language_policy.md` for the
ordering rules.

Captured snapshot byte copies use actual UTF-8 payload size and remaining-budget
admission before allocation. Unsupported captured class attributes are refused
by actual receiver identity, including conventional-name aliases; genuine
supported NumPy immutable metadata remains available. See
[captured storage and class identity admission](differentiable_programming.md#captured-storage-and-class-identity-admission)
for reservation recovery and the remaining workspace and concurrency limits.

Whole-program AD accessors prospectively admit declared captured-state
traversal tables and references under the enclosing memory reservation.
Cancellation and insufficient allowance release child charges before later
valid access recovers. The [workspace admission contract](differentiable_programming.md#captured-traversal-workspace-admission)
states the supported scope and its remaining allocation and concurrency limits.

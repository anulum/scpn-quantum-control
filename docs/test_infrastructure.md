# Test Infrastructure

## Overview

scpn-quantum-control has a CI-gated test suite with a 99.05% aggregate **line**
coverage requirement. CI now collects branch arcs in the same run and requires
real branch opportunity data, but the branch percentage remains observational
until consecutive remote runs establish a stable baseline. The active test
count is intentionally left to CI summaries and release notes because the suite
changes frequently. The test suite verifies correctness, pipeline wiring, Rust
acceleration parity, and performance benchmarks.

```
tests/
  conftest.py              # Shared fixtures: knm_Nq, coupling_variant, hypothesis strategies
  test_pipeline_wiring_performance.py  # every __all__ export verified functional
                                       # (now includes TestGUESSPipeline, TestDynQPipeline,
                                       # TestPulseShapingPipeline)
  test_rust_path_benchmarks.py         # Rust path parity and benchmark coverage
  test_symmetry_decay.py               # 20 multi-angle tests — GUESS (April 2026)
  test_qubit_mapper.py                 # 17 multi-angle tests — DynQ (April 2026)
  test_pulse_shaping.py                # 25 multi-angle tests — ICI + (α,β)-hypergeometric (April 2026)
  test_*.py                            # module-specific tests
```

## Running Tests

```bash
# Local module-specific run
pytest tests/test_xy_kuramoto.py -v --tb=short

# Local realtime-runtime cohort
pytest tests/test_realtime_runtime.py tests/test_realtime_runtime_branches.py \
  tests/test_sub_us_tracker.py -q --tb=short

# CI-only full suite (do not run locally)
pytest tests/ -v --tb=short -m "not slow"

# CI-only whole-package coverage with branch telemetry
pytest tests/ --cov=src/scpn_quantum_control --cov-branch --cov-report=html -m "not slow"
```

## Quality-gate coverage databases

Each `tools/*_quality_gates.py` builder runs its focused coverage cohort against
an isolated coverage database, then reports from that database. Locally, through
`tools/preflight.py` or a direct import, every database lives in one private
directory per process, given by `tools/quality_coverage_paths.py`. The directory
is created with `tempfile.mkdtemp` (random name, owner-only permissions) and
removed when the process exits. Two local runs of the same gate therefore never
share a database, and no other user can create one in their place. The hosted
workflows keep their literal `/tmp/<name>.coverage` paths, because every job runs
on a fresh single-tenant runner. Each gate's contract test checks that the
database lies in the private directory and that the workflow uses the same file
name.

A cohort that runs scripts or modules in processes of their own uses
`tools/child_process.coveragerc` for its run. Each process then writes its own
file beside the database, and the report combines them before it applies the
threshold. Tests start such processes with `tests/_script_process.py`: a script
gets real arguments, streams, import path and exit status, and nothing in the
test process is replaced. `tests/test_child_process_recording.py` checks on a
small real script that the lines only a child process executes count with this
configuration and do not count without it.

## Advanced-witnesses quality gate

The Krylov, OTOC, classical-shadow, and harmonic-order-parameter product has a
single descriptively named permanent gate. Its four-file static cohort enforces
strict MyPy and NumPy docstrings; its owner test executes every statement and
branch, including fail-closed subprocess and registry-integrity paths:

```bash
quality_paths=(
  src/scpn_quantum_control/advanced_witnesses_product.py
  tests/test_advanced_witnesses_product.py
  tools/advanced_witnesses_quality_gates.py
  tests/test_advanced_witnesses_quality_gate.py
)
python -m mypy --strict --explicit-package-bases "${quality_paths[@]}"
python -m ruff check --isolated --select D,D413 \
  --config 'lint.pydocstyle.convention = "numpy"' "${quality_paths[@]}"
python -m coverage run --rcfile=/dev/null \
  --data-file=.coverage.advanced-witnesses-quality --branch \
  -m pytest -q tests/test_advanced_witnesses_product.py
python -m coverage report --rcfile=/dev/null \
  --data-file=.coverage.advanced-witnesses-quality --precision=2 \
  --fail-under=100 --include='*/advanced_witnesses_product.py'
```

## Coverage-frontier quality gate

The Studio coverage-frontier owner has one descriptively named permanent gate.
Its four-file static cohort enforces strict MyPy and NumPy docstrings; its owner
test exercises every statement and branch in the runtime module. The same
helper-defined commands are wired byte-for-byte into local preflight and the
required `coverage-frontier-quality` CI job:

```bash
quality_paths=(
  src/scpn_quantum_control/studio/coverage_frontier.py
  tests/test_coverage_frontier.py
  tools/coverage_frontier_quality_gates.py
  tests/test_studio_claim_frontier_quality_gate.py
)
python -m mypy --strict --explicit-package-bases "${quality_paths[@]}"
python -m ruff check --isolated --select D,D413 \
  --config 'lint.pydocstyle.convention = "numpy"' "${quality_paths[@]}"
python -m coverage run --rcfile=/dev/null \
  --data-file=.coverage.coverage-frontier-quality --branch \
  -m pytest -q tests/test_coverage_frontier.py
python -m coverage report --rcfile=/dev/null \
  --data-file=.coverage.coverage-frontier-quality --precision=2 \
  --fail-under=100 --include='*/studio/coverage_frontier.py'
```

## Test typing ratchet

Production Python uses repository-wide strict mypy. Test enrolment is governed
by [the machine-readable policy](https://github.com/anulum/scpn-quantum-control/blob/main/tools/test_typing_policy.json), not by a
hand-maintained count or a claim that every test is covered.

| Enforced cohort | Responsibility |
| --- | --- |
| `repository_policy` | Repository policy, release, coverage and build guard tests. |
| `claim_release_contracts` | Claim/release evidence and isolated-host readiness contracts. |
| `hardware_provider_boundaries` | Provider, HAL, approval, budget and result-custody tests. |
| `scientific_runtime_contracts` | Differentiable, phase and other scientific runtime contracts, including shared fixtures. |
| `completed_test_surface` | Additional explicitly enrolled test paths; the name does not certify runtime or documentation completeness. |
| `public_package_import_contracts` | Original public object identity, ordinary import counts, resolution failures and child-module import order. |

The policy supplies each cohort's status and exact paths. New test files are
not enrolled merely because they share a directory or filename prefix.
`tools/audit_test_typing_policy.py` checks tracked paths and, by default, runs
strict mypy on the enforced set. Enrolment is not evidence that runtime tests
passed, that assertions are sufficient, or that every docstring is complete.
The dated baseline in the policy records historical debt, not current failures.

Inspect the current inventory without running mypy:

```bash
python tools/audit_test_typing_policy.py --validate-only --json
```

CI executes the enforced typing check with:

```bash
python tools/audit_test_typing_policy.py
```

Migration follows the policy's ordering and per-change limit. New enrolments
require focused runtime tests, strict typing, lint and formatting evidence.
Intentional invalid-input tests retain narrowly justified error-code
suppressions; an increased enrolled count does not establish semantic coverage.

### Program AD facade parity

`tests/test_diff_namespace.py` freezes the complete `program_ad_*` import set of
the compatibility `differentiable` facade and verifies exact object identity
against every owning leaf module. Adding, removing, or rebinding a Program AD
facade import requires an intentional contract-digest update; an extraction
cannot silently drop a public or private compatibility export.

### Studio: static types and runtime dependencies

The `scpn_studio_platform.*` mypy override currently uses
`ignore_missing_imports = true` and `follow_imports = "skip"`. Platform-derived
expressions can therefore remain `Any` even when the package is installed.
A strict pass does not establish type safety across that skipped interface.

Runtime dependency availability is a separate question.
`ci-application-domain.yml`'s `studio-program-ad-quality` job explicitly installs
the hash-locked `requirements-ci-studio-platform.txt` overlay and runs the Studio
executive and Program-AD owners. Other environments may lack that optional
dependency and skip dependency-gated tests. Record the actual environment,
executed tests and skips; neither enrolment nor workflow configuration proves
that a hosted run passed.

### FRC calibration with the published solver

The lane `fusion-core-frc-bridge-quality` installs `requirements-integration-scpn-fusion.txt`
beside its environment and names the folder in `SCPN_FUSION_SOURCE`. The tests in
`tests/test_fusion_core_frc_solver.py` pass it to the bridge as `repo_src`. Without the
variable they are skipped, and the exact coverage of the bridge is then not reached. For a
local run:

```bash
python -m pip install --no-deps --require-hashes --target build/scpn-fusion \
  -r requirements-integration-scpn-fusion.txt
SCPN_FUSION_SOURCE=build/scpn-fusion python -m pytest tests/test_fusion_core_frc_solver.py
```

## Realtime runtime quality ratchet

The runtime source and its two direct test owners form a fixed three-file
quality cohort. CI and the local static-gate definition execute these exact
commands and ordered paths, so a future edit cannot silently fall back to the
repository's transitional docstring exclusions or non-strict test typing:

```bash
python -m mypy --strict --explicit-package-bases \
  src/scpn_quantum_control/control/realtime_runtime.py \
  tests/test_realtime_runtime.py \
  tests/test_realtime_runtime_branches.py

python -m ruff check --isolated --select D,D413 \
  --config 'lint.pydocstyle.convention = "numpy"' \
  src/scpn_quantum_control/control/realtime_runtime.py \
  tests/test_realtime_runtime.py \
  tests/test_realtime_runtime_branches.py
```

Focused behaviour runs add `tests/test_sub_us_tracker.py` because it owns the
Rust/NumPy numerical parity and batch-throughput contract. It is intentionally
outside the strict three-file ratchet until its pre-existing typing debt is
migrated as its own owner.

## Phase-QNode affinity quality ratchet

The benchmark evidence source, ordinary-import CLI, and their two public-path test
owners form one ordered four-file quality cohort. CI and the local gate
definition enforce strict typing and NumPy docstrings over exactly those files:

```bash
quality_paths=(
  src/scpn_quantum_control/phase/qnode_affinity_benchmark.py
  tools/run_phase_qnode_affinity_benchmark.py
  tests/test_phase_qnode_affinity_benchmark.py
  tests/test_run_phase_qnode_affinity_benchmark.py
)
python -m mypy --strict --explicit-package-bases "${quality_paths[@]}"
python -m ruff check --isolated --select D,D413 \
  --config 'lint.pydocstyle.convention = "numpy"' "${quality_paths[@]}"
```

The required `phase-qnode-affinity-quality` CI job and the default local gate
definition run the same two test owners with isolated branch data, then report
only `qnode_affinity_benchmark.py` at an exact 100% threshold:

```bash
python -m coverage run --rcfile=tools/child_process.coveragerc \
  --data-file=.coverage.phase-qnode-affinity --branch \
  -m pytest -q tests/test_phase_qnode_affinity_benchmark.py \
  tests/test_run_phase_qnode_affinity_benchmark.py
python -m coverage report --rcfile=/dev/null \
  --data-file=.coverage.phase-qnode-affinity --precision=2 \
  --fail-under=100 --include='*/qnode_affinity_benchmark.py'
```

## Studio Program-AD replay quality ratchet

The Studio Program-AD replay is gated as one polyglot owner. Python emission and validation
must remain strict-MyPy clean, fully NumPy-documented, and exactly covered. The
test cohort uses strict JSON files and a separate module subprocess. In the
aggregate Python matrix, where the compiled engine is intentionally absent, a
test-only deterministic replay seam implements the native export's exact JSON
contract in both the pytest process and that subprocess; this prevents
optional-dependency collection from masking the Python owner. The same
integration assertion exercises the seam in aggregate mode and the real export
in required mode, so neither execution contains a skip. The dedicated owner
command below requires the installed current Rust engine:

```bash
quality_paths=(
  src/scpn_quantum_control/studio/program_ad_replay_artifact.py
  tests/test_studio_program_ad_replay_artifact.py
  tools/program_ad_quality_gates.py
  tests/test_studio_program_ad_quality_gate.py
)
python -m mypy --strict --explicit-package-bases "${quality_paths[@]}"
python -m ruff check --isolated --select D,D413 \
  --config 'lint.pydocstyle.convention = "numpy"' "${quality_paths[@]}"
SCPN_PROGRAM_AD_REQUIRE_NATIVE=1 python -m coverage run \
  --rcfile=tools/child_process.coveragerc \
  --data-file=.coverage.studio-program-ad --branch \
  -m pytest -q tests/test_studio_program_ad_replay_artifact.py
python -m coverage report --rcfile=/dev/null \
  --data-file=.coverage.studio-program-ad --precision=2 \
  --fail-under=100 --include='*/program_ad_replay_artifact.py'
```

The same local default lane runs the Rust crate tests, rebuilds the release
`wasm32-unknown-unknown` kernel, type-checks the Studio workspace, and enforces
exact statement, branch, function, and line coverage over the browser verifier
and React card. CI builds and installs the current PyO3 wheel before Python
coverage and sets `SCPN_PROGRAM_AD_REQUIRE_NATIVE=1`. A missing module, nested
engine dependency failure, or absent replay export therefore fails hard rather
than selecting the aggregate seam or producing a skip. The Studio web job
executes the browser cohort against the freshly built WASM:

```bash
cargo test --locked \
  --manifest-path scpn_quantum_engine/studio_program_ad_wasm/Cargo.toml
cargo build --release --locked --target wasm32-unknown-unknown \
  --manifest-path scpn_quantum_engine/studio_program_ad_wasm/Cargo.toml
pnpm --dir studio-web typecheck
pnpm --dir studio-web exec vitest run \
  src/panel/programAd.test.ts src/panel/ProgramADReplayCard.test.tsx \
  src/panel/useUnitBoundRun.test.tsx \
  --coverage \
  --coverage.include=src/panel/programAd.ts \
  --coverage.include=src/panel/ProgramADReplayCard.tsx \
  --coverage.include=src/panel/useUnitBoundRun.ts \
  --coverage.thresholds.statements=100 \
  --coverage.thresholds.branches=100 \
  --coverage.thresholds.functions=100 \
  --coverage.thresholds.lines=100
```

## MLIR leaf quality ratchet

The four implementation leaves behind `compiler.mlir` have an exact focused
quality lane. The static cohort contains those four sources, the shared typed
native-compilation helper, and 14 responsibility-specific test owners. CI and
the local gate definition keep the ordered lists identical; policy tests fail
if either side drifts. Strict MyPy intentionally omits
`--explicit-package-bases` because the native-compilation tests import their
top-level shared helper by its installed test-module name.

```bash
quality_paths=(
  src/scpn_quantum_control/compiler/mlir_enzyme_audit.py
  src/scpn_quantum_control/compiler/mlir_phase_qnode_runtime.py
  src/scpn_quantum_control/compiler/mlir_transform_plan_assembly.py
  src/scpn_quantum_control/compiler/mlir_workload_compilation.py
  tests/_mlir_native_compilation_test_helpers.py
  tests/test_mlir_enzyme_audit.py
  tests/test_mlir_toolchain_probe_hardening.py
  tests/test_mlir_phase_qnode_runtime.py
  tests/test_phase_qnode_compiler_lowering.py
  tests/test_mlir_transform_plan.py
  tests/test_mlir_transform_plan_assembly.py
  tests/test_mlir_workload_compilation.py
  tests/test_mlir_executable_batching_integration.py
  tests/test_mlir_native_compilation_integration.py
  tests/test_mlir_scalar_native_compilation_integration.py
  tests/test_mlir_vector_native_compilation_integration.py
  tests/test_mlir_matrix_native_compilation_integration.py
  tests/test_mlir_matrix_2x2_native_compilation_integration.py
  tests/test_mlir_symmetric_native_compilation_integration.py
)
python -m mypy --strict "${quality_paths[@]}"
python -m ruff check --isolated --select D,D413 \
  --config 'lint.pydocstyle.convention = "numpy"' "${quality_paths[@]}"
```

The executable cohort is the same list without the helper or four production
paths. It exercises public Enzyme audit, toolchain, Phase-QNode, transform-plan,
custom-rule, batching, and native scalar/vector/matrix/symmetric compiler
routes. Coverage is isolated to the four leaf targets and fails below exact
statement and branch coverage:

```bash
coverage_tests=("${quality_paths[@]:5}")
python -m coverage run --rcfile=/dev/null \
  --data-file=.coverage.mlir-leaf-quality --branch \
  --source=src/scpn_quantum_control/compiler \
  -m pytest -q "${coverage_tests[@]}"
python -m coverage report --rcfile=/dev/null \
  --data-file=.coverage.mlir-leaf-quality \
  --include='*/mlir_enzyme_audit.py,*/mlir_phase_qnode_runtime.py,*/mlir_transform_plan_assembly.py,*/mlir_workload_compilation.py' \
  --fail-under=100 --show-missing
```

The contract currently covers 414 statements and 138 branches with no missing
or partial paths. Its tests use real public compiler/runtime execution: mock,
monkeypatch, frozen-record mutation, and private-helper coverage shortcuts are
outside this lane's evidence model.

## Phase-QNode JAX quality ratchet

The registered Phase-QNode JAX execution leaf has a dedicated public-path
quality lane. Static checks cover the two production consumers, both shared
test helpers, seven public-route test owners, and the extracted gate policy and
its direct test. Keeping the ordered policy in
`tools/phase_jax_qnode_quality_gates.py` prevents `tools/preflight.py` from
crossing the GodFile threshold while CI and the permitted local focused gates
consume one definition. CI executes the owner coverage inside the
`differentiable-parity` job after that job installs and verifies its CPU JAX
overlay. A dedicated import and device probe then proves that the real JAX
runtime is usable before any optional-dependency skip can enter the coverage
cohort; the base hash-locked CI environment intentionally does not claim an
optional JAX runtime.

```bash
quality_paths=(
  src/scpn_quantum_control/phase/jax_qnode_transforms.py
  src/scpn_quantum_control/phase/jax_compatibility.py
  tests/_phase_jax_bridge_test_helpers.py
  tests/_phase_jax_qnode_test_helpers.py
  tests/test_phase_jax_bridge_aot_export.py
  tests/test_phase_jax_qnode_transforms.py
  tests/test_phase_jax_qnode_transforms_integration.py
  tests/test_phase_jax_qnode_input_validation.py
  tests/test_phase_jax_qnode_pytree_validation.py
  tests/test_phase_jax_qnode_aot_validation.py
  tests/test_phase_jax_qnode_statevector_edges.py
  tools/phase_jax_qnode_quality_gates.py
  tests/test_phase_jax_qnode_quality_gate.py
)
python -m mypy --strict --explicit-package-bases "${quality_paths[@]}"
python -m ruff check --isolated --select D,D413 \
  --config 'lint.pydocstyle.convention = "numpy"' "${quality_paths[@]}"
```

The executable cohort comprises the seven `test_phase_jax_*` owners above,
including the AOT/export owner. Coverage records branch data under the phase
source root but reports only the registered-QNode leaf:

```bash
coverage_tests=(
  tests/test_phase_jax_qnode_transforms.py
  tests/test_phase_jax_qnode_transforms_integration.py
  tests/test_phase_jax_bridge_aot_export.py
  tests/test_phase_jax_qnode_input_validation.py
  tests/test_phase_jax_qnode_pytree_validation.py
  tests/test_phase_jax_qnode_aot_validation.py
  tests/test_phase_jax_qnode_statevector_edges.py
)
python -m coverage run --rcfile=/dev/null \
  --data-file=.coverage.phase-jax-qnode --branch \
  --source=src/scpn_quantum_control/phase \
  -m pytest -q "${coverage_tests[@]}"
python -m coverage report --rcfile=/dev/null \
  --data-file=.coverage.phase-jax-qnode \
  --include='*/jax_qnode_transforms.py' --fail-under=100 --show-missing
```

The current contract is 546 statements and 198 branches with no missing or
partial paths. Positive value, transform, PyTree, sharding, and AOT/export
cases execute the installed JAX runtime through public APIs. Controlled loader
doubles exercise missing-capability and malformed-result refusal contracts
through the same public facades; they do not replace the installed-runtime
parity cases. Private production-helper calls, coverage exclusions, provider
jobs, and benchmark claims are outside this evidence lane.

## Test Categories

### 1. Pipeline Wiring Tests (`test_pipeline_wiring_performance.py`)

These tests verify every symbol in `scpn_quantum_control.__all__` is importable,
callable, and produces valid output when wired into a data pipeline.

Each test follows the pattern:
1. Build inputs from canonical SCPN parameters (build_knm_paper27, OMEGA_N_16)
2. Call the function/class under test
3. Assert output has correct type, shape, and physical bounds
4. Print wall-time telemetry labelled `functional_non_isolated`; shared-host
   timing never decides whether a functional wiring test passes

Because no assertion reads a timing, the module carries no `performance`
marker and runs in every default Python test shard. The marker, which the
default filter excludes, is kept for `tests/test_perf_regression.py`, whose
speed-up floors depend on the host. A policy test fails if a timing assertion
returns to the wiring module.

```python
class TestTopLevelExports:
    @pytest.mark.parametrize("name", sqc.__all__)
    def test_export_exists(self, name):
        obj = getattr(sqc, name, None)
        assert obj is not None, f"{name} is None — not wired"
```

Subsystems tested end-to-end include:
- Bridge (Knm→H, Knm→Ansatz)
- Phase Solvers (VQE, UPDE, Kuramoto)
- Hardware (Runner, Noise Model)
- Mitigation (ZNE, PEC)
- QEC (ControlQEC, SurfaceCodeUPDE)
- QSNN (Synapse, LIF, STDP)
- Identity (Attractor, Fingerprint)
- Crypto (Key Hierarchy, QKD)
- Analysis (FSS, H1, OTOC, XXZ)
- SSGF (Quantum Loop)
- Orchestrator (Adapter Roundtrip)
- Cutting (24-oscillator Partitioned Simulation)
- Control (VQLS, QAOA-MPC, QPetriNet)
- Benchmarks (Scaling)
- Applications (Reservoir, Kernel, Disruption)
- Multi-scale QEC
- Free Energy Principle
- Psi-field lattice simulation
- GUESS symmetry-decay mitigation
- DynQ qubit mapping
- Pulse shaping

### 2. Rust Path Benchmarks (`test_rust_path_benchmarks.py`)

Rust path tests cover parity and benchmark surfaces in `scpn_quantum_engine`
(PyO3 + rayon). The current exported binding count is generated in
`docs/_generated/capability_snapshot.md`.

Each Rust function is tested for:
- **Correctness:** Output shape, dtype, physical bounds
- **Parity:** Exact match with Python fallback (where applicable)
- **Performance:** Wall-time measurement with `time.perf_counter()`

```python
class TestBuildKnm:
    def test_parity_with_python_paper27(self):
        K_rust = np.array(eng.build_knm(16, 0.45, 0.3))
        K_py = build_knm_paper27(L=16)
        np.testing.assert_allclose(K_rust, K_py, atol=1e-12)
```

Measured speedups:

| Function | Speedup |
|----------|---------|
| `build_knm` | 4.7× |
| `kuramoto_euler` | 33.1× |
| `pec_coefficients` | exact parity |
| `build_xy_hamiltonian_dense` | exact parity with Qiskit |

#### ML-DSA native key-custody gate

`MLDSASigner.generate(...)` is the production honesty-seal constructor. It
requires the current compiled engine and creates `MlDsaSigningKey`, whose
expanded 4,032-byte secret key stays in a Rust `Zeroizing<Vec<u8>>`; signing
does not export that key to Python. `destroy()` and the signer context manager
drop the guarded allocation, and every later signing attempt fails closed.
Missing and pre-feature engine builds also fail closed instead of silently
returning to immutable Python secret bytes.

The caller-provided seed remains an ordinary caller-owned Python object. The
raw `crypto.ml_dsa` functions and direct `MLDSASigner(keypair=...)`
construction remain bit-true reference/compatibility surfaces and explicitly
cannot promise memory wiping. Native custody is memory-lifetime hardening only:
it is not a constant-time, side-channel-resistance, FIPS-140, hardware, or
production-key-management claim.

The focused gate combines FIPS-202 SHAKE vectors in the Rust crate with NIST
ACVP key-generation/signature parity, explicit destruction, stale/missing
engine refusal, and end-to-end seal verification:

```bash
cargo test --locked ml_dsa --lib
python -m pytest -q tests/test_ml_dsa_pqc.py tests/test_ml_dsa_seal.py
```

### 3. Module-Specific Tests (217 files)

Each test file covers one source module with multi-angle tests:

**Physical invariants** — Hermiticity, unitarity, trace, bounds:
```python
def test_hamiltonian_hermitian():
    H = knm_to_hamiltonian(K, omega)
    mat = H.to_matrix()
    np.testing.assert_allclose(mat, mat.conj().T, atol=1e-12)
```

**Pipeline wiring** — Data flows end-to-end, not decorative:
```python
def test_pipeline_knm_to_spectrum():
    K = build_knm_paper27(L=4)
    H = knm_to_dense_matrix(K, omega)
    eigvals = np.linalg.eigvalsh(H)
    assert eigvals[0] < 0
    print(f"\n  PIPELINE Knm→H→spectrum (4q): {dt:.1f} ms")
```

**Rust path parity** — Python and Rust produce identical results:
```python
def test_rust_dense_matrix_parity():
    H_py = knm_to_dense_matrix(K, omega)
    H_rust = np.array(eng.build_xy_hamiltonian_dense(K_flat, omega, n))
    np.testing.assert_allclose(H_rust, H_py, atol=1e-10)
```

**Edge cases** — Zero input, boundary values, degenerate systems:
```python
def test_zero_coupling_decoupled():
    K = np.zeros((n, n))
    H = knm_to_dense_matrix(K, omega)
    eigvals = np.linalg.eigvalsh(H)
    np.testing.assert_allclose(eigvals[0], -np.sum(np.abs(omega)), atol=1e-10)
```

**Performance benchmarks** — Wall-time printed for regression tracking:
```python
def test_pipeline_full_kuramoto_evolution():
    t0 = time.perf_counter()
    result = solver.run(t_max=0.3, dt=0.1, trotter_per_step=5)
    dt = (time.perf_counter() - t0) * 1000
    print(f"\n  PIPELINE Knm→KuramotoSolver→R(t) (4q): {dt:.1f} ms")
```

### 4. Property-Based Tests (Hypothesis)

Several files use `hypothesis` for randomised property testing:

```python
@given(n=st.integers(min_value=2, max_value=6))
@settings(max_examples=10, deadline=30000)
def test_hamiltonian_hermitian(n: int) -> None:
    K = rng.uniform(0, 0.5, (n, n))
    K = (K + K.T) / 2
    H = knm_to_hamiltonian(K, omega)
    mat = H.to_matrix()
    assert np.allclose(mat, mat.conj().T, atol=1e-12)
```

Both test trees load the Hypothesis profile `shared-host` from their
`conftest.py`. It sets no per-example deadline and suppresses the `too_slow`
health check, so host load never decides a property test: on a loaded
workstation a single input draw has taken about two seconds and a trivial
example about 360 ms, while no assertion failed. The profile leaves the example
count alone, so `max_examples` stays with each test, and a test that sets its
own `deadline` keeps it. `test_hypothesis_shared_host_profile.py` in each tree
checks that the profile is active.

Files using hypothesis:
- `test_knm_properties.py` — Hermiticity, eigenvalues, ansatz params
- `test_qec_properties.py` — Zero-error syndrome, correction shapes
- `test_crypto_properties.py` — Key hierarchy determinism, HMAC roundtrip
- `test_new_module_properties.py` — Cross-module property tests

## Shared Fixtures (`conftest.py`)

```python
# System sizes
SMALL_SIZES = [2, 3, 4]
MEDIUM_SIZES = [2, 3, 4, 6]
ALL_SIZES = [2, 3, 4, 6, 8]

# Coupling matrices
@pytest.fixture
def knm_4q():
    return build_knm_paper27(L=4), OMEGA_N_16[:4]

# Coupling variants
@pytest.fixture(params=["paper27", "ring", "zero", "identity"])
def coupling_variant_4q(request): ...

# Hardware runner
@pytest.fixture
def sim_runner(tmp_path):
    runner = HardwareRunner(use_simulator=True, results_dir=str(tmp_path))
    runner.connect()
    return runner

# Hypothesis strategies
@st.composite
def st_coupling_matrix(draw, n=None): ...

@st.composite
def st_statevector(draw, n_qubits=None): ...
```

## Markers

```ini
# pyproject.toml
[tool.pytest.ini_options]
markers = ["slow: marks tests as slow (18-qubit, OOM on CI)"]
```

The `@pytest.mark.slow` marker is applied to tests that:
- Create 18-qubit systems (2^18 = 262,144 Hilbert space dimension)
- Require > 7 GB RAM (GitHub Actions runner limit)
- Take > 60 seconds

CI skips slow tests: `pytest -m "not slow"`.

## CI Integration

```yaml
# .github/workflows/ci.yml
- name: Run tests
  run: pytest tests/ -v --tb=short -x -m "not slow" --ignore=tests/test_hardware_runner.py
```

Test matrix: Python 3.12, 3.13, 3.15.
Coverage target: 99.05% line coverage on the primary Python 3.15 lane, enforced by
`tools/audit_coverage_policy.py` from branch-enabled `coverage.xml`. Branch data
is mandatory but observational until the policy records an evidence-backed
branch threshold. The recorded remote baseline is 117,560 / 118,676 executable
lines (99.0596%) and 39,259 / 40,146 branches (97.7906%) at origin `a3759aa3`
(successful CI run `40837529560`). The 99.05% gate leaves eleven covered lines
of margin at this measured inventory size. Threshold comparisons use the exact
counts rather than the XML report's rounded rates. The `coverage-gap-audit-3.15`
artifact is uploaded once the job's last required check has passed and before
the Codecov step, so it holds the exact `coverage.xml` the gate read. The Codecov
upload sends that file alone and runs none of the uploader's report plugins,
which would otherwise rewrite it over tests and tools. Before the policy audit,
the 3.15 lane appends the exact-commit coverage databases of the focused gates
that run elsewhere: the native transform and NQS ansatz runs, every run of
the differentiable parity job that is held at 100% there, including
Phase-QNode framework parity with the real JAX, PyTorch and PennyLane installs
and the public package initialisers, the classical baseline run of the
tensor-network job, which executes the quimb TEBD route with the pinned quimb
install and holds `benchmarks/classical_baselines.py` at 100%, the
`topology-extra-coverage` run on Python 3.13, which installs the `[topology]`
extra from `requirements-ci-topology-py313-linux.txt` (resolved
against the 3.13 lock and audited in the job) and holds the four ripser
modules at 100%, the `enzyme-execution-coverage` run, which builds the
Enzyme plugin from its pinned source against LLVM 18, differentiates real C
kernels with it and holds `compiler/mlir_enzyme_execution_runner.py` at 100%,
and the `fusion-core-frc-bridge-quality` run, which solves real FRC equilibria
with the pinned `scpn-fusion` solver and holds `bridge/fusion_core_frc.py` and
`control/qaoa_pulsed_cost.py` at 100%.
Workflow tests refuse an exact-gated parity run, the quimb baseline run, the
ripser topology run, the Enzyme run or the FRC solver run that is not uploaded
and combined.
Coverage recovery must stay module-specific; coverage-bucket tests remain
forbidden.

The `cross-validation-extra` job runs on Python 3.12. It installs the
`[xvalidate]` extra from `requirements-ci-xvalidate-py312-linux.txt`
(dynamiqs 0.3.7, resolved against the 3.12 lock and audited in the job), runs
`tests/test_cross_validation_qutip_dynamiqs.py` and fails if any case skips.
No other lock installs dynamiqs, so before this job the dynamiqs cases skipped
in every hosted run. The job uploads no coverage database: the QuTiP cases of
the same file already run in the main lanes.

The `oscillatools-jax-torch-tiers` job runs on Python 3.15. It installs the
3.15 lock, then the JAX and torch-cpu layers
(`requirements-ci-jax-py315-linux.txt`, `requirements-ci-torch-cpu-py315-linux.txt`).
From the `oscillatools` directory it runs every oscillatools test file that
skips without JAX or torch, and fails if such a case still skips; a workflow
contract test derives that file list from the `importorskip` calls. oscillatools
CI keeps both tiers optional and omits their modules from coverage, so this job
records no coverage either; it exists so the tier tests run with the
frameworks somewhere hosted.

The separate 100% recovery register is
`data/coverage/coverage_debt_register.json`. It is generated and audited by
`tools/audit_coverage_debt.py` under `tools/coverage_debt_policy.json`; it does
not replace the separate aggregate line gate. Its retained debt baseline derives
from exact-head Python 3.15 CI run `44308863941`, honours the justified
exclusions ledger, and records absent optional-dependency paths as unmeasured.
Debt is ordered first by public claim-ledger ownership, then explicit runtime
hot paths, unmeasured paths, large known line debt, and remaining measured
gaps. CI rejects new unregistered debt or increased missing-line counts on
previously measured rows while accepting improvements and first measurements
of explicitly unmeasured rows. Refresh only from a downloaded CI artifact:

```bash
python tools/audit_coverage_debt.py \
  --coverage-audit /path/to/coverage-gap-audit.json \
  --write-register
```

If that immutable baseline artifact has expired, refresh only the live claim,
policy, ordering, and source-inventory metadata while retaining every tracked
numerical debt budget:

```bash
python tools/audit_coverage_debt.py --refresh-metadata
```

### Rust engine format gate

The complete `scpn_quantum_engine` crate is checked with the repository
toolchain's canonical formatter in both local preflight and the CI `rust-audit`
job:

```bash
cargo fmt --manifest-path scpn_quantum_engine/Cargo.toml --all -- --check
```

Formatting drift fails before Rust tests or advisory conclusions are accepted.
The gate is crate-wide so a touched module cannot leave adjacent Rust owners in
an uncheckable state.

### Differentiable external-validation manifests

The external-validation environment lock, the dependency map and the artefact
bundle are checked before the Python test matrix. The environment pair pins the
lockfiles and `pyproject.toml`; the dependency map pins the environment pair,
`docs/differentiable_api.md` and further sources; the bundle pins the map. Run
the typed gate in read-only mode to detect stale file digests, sizes, line
counts, bundle membership, or a committed map that differs from the live one:

```bash
python tools/check_differentiable_external_validation.py
```

When a pinned input changes intentionally, refresh the environment JSON and
Markdown first, then the dependency map, then the bundle that hashes both, with:

```bash
python tools/check_differentiable_external_validation.py --write
```

`--root` names another checkout to check or refresh; the default is the one that
holds the tool. A refresh gives a changed Markdown document the current year and
keeps the year of an unchanged one.

CI, local preflight and the `differentiable-external-validation` commit hook
execute the read-only form. The hook uses the standard library only and runs on
every commit, so a commit that changes a pinned file without its manifests is
refused before it lands, and an unrelated matrix job is never the first place
where manifest drift is discovered.

### Lock-faithful CI build environment

The parent and standalone oscillatools projects both build through
`hatchling.build`. Their real-wheel regression deliberately invokes
`python -m build --wheel --no-isolation`: release validation must exercise the
environment that the CI matrix and reproduction Docker image actually install,
not an unpinned backend downloaded into a temporary isolation environment.

`requirements-dev.txt` is the authoritative input for that environment. It
pins the build frontend (`build==1.6.1`) and backend (`hatchling==1.33.0`), and
all Python 3.12, 3.13, and 3.15 CI locks carry those exact releases, their two
PyPI-published SHA-256 hashes, and the direct `requirements-dev.txt` ownership
record. Regenerate each lock with its matching interpreter and the repository's
current generator version, pip-tools 7.6.2. pip-tools 7.5.3 with pip 25.2
resolves identical pins and hashes but writes `--no-index` into the header.

```bash
python3.12 -m piptools compile --allow-unsafe --generate-hashes \
  --output-file=requirements-ci-py312-linux.txt requirements-dev.txt
python3.13 -m piptools compile --allow-unsafe --generate-hashes \
  --output-file=requirements-ci-py313-linux.txt requirements-dev.txt
python3.15 -m piptools compile --allow-unsafe --generate-hashes \
  --output-file=requirements-ci-py315-linux.txt requirements-dev.txt
```

The security job audits every committed requirements file against the Python
advisory database. `tools/write_lock_audit_inputs.py` first writes each lock as
`name==version` lines: `pip-audit` cannot look up a wheel named by its address
or a local version such as `2.16.0+cpu`. An entry that has no such form, an
advisory and an unreachable database each fail the job. The provider SDK locks
have a job of their own.

An advisory without a fixed release, or whose repair another locked package
refuses, needs a named exception in `tools/audit_exceptions.py`, also when only
the repository of the package names it. It holds for one release of one package until a
stated day; after that day every audit of a lock that still pins this release
fails. The workflows name no advisory themselves.

`tools/audit_ci_build_environment.py` fails closed on project metadata, root
developer-extra, direct-pin, interpreter-provenance, distribution-hash,
pip-compile-owner, CI-matrix, Docker-install, real-wheel-fixture, installed
version, backend-import, or security-job import-path drift. The security job
exposes both source trees through `PYTHONPATH` before its focused pytest
coverage gate imports the repository-wide `tests/conftest.py`; it does not rely
on an undeclared editable install. The CI lint job enforces strict MyPy, Ruff,
NumPy docstrings, Bandit, and exact statement/branch coverage for this audit
before the three-version test matrix can start. Any intentional build-tool
upgrade therefore requires one coherent source-pin, three-lock, generated
external-validation, documentation, and audit-constant refresh.

The Docker reproduction context also carries the root `Dockerfile` and the
`oscillatools/README.md` declared by the standalone package metadata. The audit
requires each canonical `COPY` instruction as exactly one normalized Dockerfile
line; comments, longer destinations, and duplicate copies cannot satisfy the
contract. Consequently the live build-environment audit can read its own
Docker consumer inside the image, and the no-isolation oscillatools wheel can
resolve every metadata file without reaching outside the curated context.

### Docker image — reproduction/CI only

The root `Dockerfile` (built and exercised by
`.github/workflows/docker.yml`) is a **reproduction / CI test image, not a
production runtime**. Its default `CMD` is the pytest suite, and the
workflow builds the image and runs the tests inside it — the image is never
pushed to a registry. It deliberately ships `tests/`, `docs/`, `paper/`,
`notebooks/`, `data/`, and CI fixtures. A digest-pinned Maturin builder stage
compiles the locked `scpn_quantum_engine` crate and the final image installs
that wheel, so native lifecycle, custody, and parity tests exercise the real
extension. The reproduction image also carries the pinned Rust toolchain and
cached WASM dependencies so build-tool tests compile the original kernel
offline. It is intentionally not slimmed — slimming would defeat its only purpose. For a production deployment, install the published wheel
(`pip install scpn-quantum-control`) into your own base image rather than
reusing this one.

Repository-policy tests resolve tracked paths through Git. The image therefore
creates a synthetic index over only the curated files copied into the build;
the host `.git` directory, history, remotes, objects, and credentials remain
excluded by `.dockerignore`. This preserves the same tracked-file contract
without widening the reproduction image's trust boundary. The copied
`.gitignore` keeps ignored fixtures readable without admitting them to policy
audits. Recursive Rust
`target/` build products are also excluded from the context because the image
copies source and fixtures only. Local backup archives and ignored campaign-run
logs are excluded for the same reason; committed root `results/` fixtures remain
part of the reproduction surface.

The image now carries `Dockerfile` so the live build-environment audit can
validate its exact reproduction consumer. The joint credential-free-index
assertion over `Dockerfile` and `.dockerignore` still runs on the host and skips
inside the image because `.dockerignore` is not part of the curated runtime
context. The Rustfmt preflight contract likewise checks an absolute Cargo
executable when the Rust toolchain is installed and the explicit `cargo`
fallback when it is absent; the manifest-scoped command arguments remain
mandatory in both environments.

### Coverage-exclusions ledger

Every file omitted from the line gate (`[tool.coverage.run].omit` and
`[tool.coverage.report].omit` in `pyproject.toml`) MUST carry exactly one
row in `docs/release_coverage_exclusions.json`, stating why it is omitted
and the CI lane that exercises it instead (or an explicit tracked gap).
`tests/test_exclusions_ledger_drift.py` is the drift gate: it fails the
build the moment an omit glob has no ledger row, or a ledger row matches
no live omit glob — the coverage analogue of the
no-`pragma: no cover`-without-issue rule, so the aggregate percentage can never
hide a silent, unjustified hole.

## Test Quality Standards

New or changed behavior must reach 100% statement and branch coverage where
reachable, using meaningful public/runtime contract tests under Tier 0 rules.
Any unreachable branch needs a source-specific invariant, reachability proof,
platform/toolchain evidence and review recorded under the exclusions policy.
Missing dependencies or credentials do not establish unreachability. Coverage
padding, silent exclusions, skips and lowered thresholds do not satisfy this
requirement.

Every test file must have:
1. **11+ test functions** (no exceptions)
2. **Physical invariant checks** (Hermiticity, bounds, conservation laws)
3. **Pipeline wiring test** proving data flows end-to-end
4. **Performance benchmark** with wall-time output
5. **Rust path verification** where `scpn_quantum_engine` function exists
6. **Edge cases** (zero input, boundary, degenerate)
7. **SPDX 7-line header**

## File Naming Convention

```
tests/test_{module_name}.py           # Primary module test
tests/test_{module_name}_edge_cases.py # Edge case / error path focus
tests/test_{module_name}_properties.py # Property-based (hypothesis)
tests/test_coverage_100_{area}.py      # Coverage-push tests
tests/test_e2e_{pipeline}.py           # End-to-end integration
```

## Performance Regression

Pipeline benchmark values are printed to stdout during test execution.
To capture a performance baseline:

```bash
pytest tests/test_pipeline_wiring_performance.py -v -s 2>&1 | grep "PIPELINE" > benchmarks.txt
pytest tests/test_rust_path_benchmarks.py -v -s 2>&1 | grep "RUST" >> benchmarks.txt
```

Key regression indicators:
- Kuramoto solver (4q): should be < 50 ms
- VQE solve (2q): should be < 300 ms
- Rust kuramoto_euler: should show > 20× speedup
- Pipeline wiring: all 155 tests should pass in < 10 s total

## Dependencies

Test-only dependencies (in `[dev]` extras):
- `pytest >= 8.0`
- `pytest-cov >= 7.0`
- `hypothesis >= 6.100`
- `qiskit-aer >= 0.17`

Optional (for full test coverage):
- `scpn-quantum-engine >= 0.2.0` (Rust acceleration tests)
- `quimb >= 1.8` (MPS/DMRG tests — `importorskip`)
- `sc-neurocore >= 3.14` (optional SNN bridge E2E tests — `skipif`)
- `pennylane >= 0.40` (PennyLane adapter tests — `skipif`)

### Extras required for a clean full collection

A handful of modules import an optional-extra package at module scope rather
than behind an `importorskip`/`skipif` guard, so `pytest --collect-only` on the
base `[dev]` install alone raises collection errors for them (not skips). Install
these three extras for a clean full collection:

- `[config]` — `pydantic-settings` (+ `pydantic`). `scpn_quantum_control.config`
  imports `pydantic`/`pydantic_settings` at module scope; any test that reaches
  the typed configuration path needs it.
- `[logging]` — `structlog`. The runtime carries a graceful no-`structlog`
  fallback, but the tests that exercise the real structured-logging path import
  `structlog` directly (e.g. `tests/test_logging_setup.py`).
- `[braket]` — `amazon-braket-sdk`. `tests/test_hardware_hal_braket_adapters.py`
  imports `braket.circuits` at module scope.

One command covers all three (plus the runtime and dev tools):

```bash
pip install -e '.[dev,config,logging,braket]'
```

CI installs the full extra matrix, so this only bites a minimal local `[dev]`
checkout. The alternative remediation — making these imports lazy — is tracked
but deferred; documenting the extras is the supported path for now.

### Single-process memory

The whole suite in one process peaks above 4 GB (the 18-qubit `slow`-marked
cases dominate; see the `slow` marker note above). On a memory-constrained
machine, exclude the heavy lane with `-m 'not slow'`, or run in shards by path
(`pytest tests/<subset>`), rather than running the entire suite single-process.
`pytest-xdist` is not a declared dependency; install it separately if you want
`-n auto` process sharding.

### Complete CI partitions

CI runs four workers for each Python 3.12, 3.13 and 3.15 profile. Each worker
installs its original hash-locked dependencies and the same-run Rust wheel for
its interpreter ABI. Normal pytest collection and marker filtering finish
before `tools/pytest_ci_shard.py` partitions the admitted item identities.
Every admitted item belongs to exactly one worker. Exhaustive execution stays
in hosted CI; local verification uses a module-specific cohort.

All workers share one immutable timing snapshot for the run. Without history,
sorted identities are distributed round-robin. With history, longest measured
items go to the least-loaded worker. New items enter discovery automatically
and receive the median observed duration; removed items cannot be restored by
old hints. Invalid or nonfinite hints fail validation before coverage starts.
Timings affect scheduling only.

Workers record the source they test as the workflow commit. A checkout without
a commit, such as the container image's synthetic Git index, is recorded by its
index tree instead, so the same tooling tests run inside the image.

The existing `native-integration / test` profile checks remain mandatory.
`tools/ci_test_shards.py` verifies all four indexed execution manifests against
the source commit, workflow attempt and interpreter. It rejects unsuccessful,
collection-only, unsealed or incomplete execution, different inventories,
duplicates, omissions, and missing or damaged branch data. The Python 3.12
union then includes all five original native/framework coverage producers
before the existing critical-owner 100% checks, **99.05% line gate**, branch
observation and frozen coverage-debt audit. The canonical coverage artifact is
published after these mandatory checks and the existing CLI smoke test pass.

The public Rust replay-admission tests run as an independent mandatory job.
Their Cargo cache contains rebuildable products; Cargo still checks current
source and the tests execute on every run. Native wheels remain shared once
per compatible ABI.

Studio retains its original browser journeys and exact owner coverage checks.
The eight runtime-refusal and editor/workflow modules use two isolated pytest
processes through `tools/run_ci_test_shards.sh`. Workers have separate browser
contexts, result directories and coverage databases. The complete verified
union is appended to the existing browser coverage only after both workers
succeed. Actual case timings and indexed evidence accompany browser acceptance
artifacts; no concurrent writes share a coverage database.

Elapsed time and runner minutes must be compared between complete successful
runs at identified commits. Queueing, setup, cold or warm caches and an
indivisible long test can limit the benefit of additional workers.

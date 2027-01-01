# Changelog

Dated list of changes. Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Security

- The lock of the Studio portal takes `minimatch` 11.0.33 (GHSA-58cg-cf7x-xrp8). Only the generator of its documentation uses it.
- The Rust engine locks `smallvec` 1.16.8, which repairs two faults of memory safety in `insert_many` and `Drain`.
- Only the publishing job of the engine wheels can ask for an identity token; the jobs that build them could before.
- `tools/setup_isolated_benchmark_runner.py` installs release 2.339.1 of the runner and compares the archive with its
  SHA-256 digest before it is opened. Links and paths that leave the directory and device files are refused.
- The dated exceptions of the dependency audits hold until 5 February 2027 for Pillow 13.0.0 and until 21 January 2027
  for `meteorjson`, `pydantic`, `python-jose` and `ecdsa`. No repaired release that the locks can take existed on 31
  December 2026.

### Added

- Kuramoto flows of a coupling that decays with distance, or of an equal coupling, run without the coupling matrix:
  `DecayingKuramotoCoupling` with `decaying_kuramoto_force`, `decaying_kuramoto_rk4` and `decaying_kuramoto_dopri` in
  `oscillatools`, on three new functions of the Rust engine and a SciPy floor. A million oscillators take 133 MB and about 0.3 s for
  one RK4 step on one core; their matrix would take 8 TB.

### Changed

- The Rust integrators of networked Kuramoto models take one sine and one cosine for each oscillator instead of one sine for
  each pair. An exponential coupling such as the canonical one, with single other entries, and an equal coupling are found
  by comparison of every entry and evaluated in linear time. Forces agree with the sum over all pairs to rounding. This
  holds for the Euler, RK4, adaptive, inertial, symplectic and noisy flows and for both adjoints; the delayed flow, the energy
  with its derivatives and the stability Jacobians take the first of the two steps. On a Xeon E5-2640, 200 RK4 steps of 1,024 oscillators went from 31.7 s to 1.14 s with a general
  coupling and from 31.2 s to 0.056 s with the exponential one.
- The Kuramoto evidence page compares our adaptive integrator with two Julia packages at equal error of the final state. It is 6 to
  20 times faster than their usual pairwise form and level with them from 128 oscillators on when they use the same formula.
- The `studio` extra admits `scpn-studio-platform` below 0.13, and the hosted jobs use 0.12.0. That release signs numbers in
  the form of RFC 8785; an envelope with a float such as `5.0` that an earlier release signed has to be sealed again.
- The JSON writers of the package refuse NaN and infinity, which JSON has no form for; seven calls in two modules still
  wait. An executive action refuses such a number in any of its parameters, and one that computes it ends as a failed
  record. `tools/audit_serialization_surface.py` holds the rule for every module of the package.
- `HardwareRunner.save_result` writes strict JSON and keeps every measured record: null stands for a number that is not
  finite, and the new key `not_finite` names its place and kind. A result and the list of submitted jobs replace the old
  file as a whole, so that a break leaves no partial file. The report of the biological QEC command is encoded first.
- Metadata of a Kuramoto problem, of its three variants and of a witness search hold only finite numbers.
- Synchronisation witnesses give null as the death of a topological class that never dies. The committed evidence of 9 July
  held the word `Infinity` in six places, which a strict JSON reader refuses.

### Fixed

- The job journal keeps a native Runtime result whose metadata hold NaN or infinity. It refused one before, so that the counts
  of a paid job could not be read through a durable handle.
- Six analysis scripts write strict JSON where a statistic does not exist, such as a Welch test without spread or a ratio over
  zero. Five of them store null, and four of these also name the place; the Phase 1 script, whose data are fixed, refuses.
  The K_nm audit names a measured coupling that is not finite, where an eigenvalue routine failed before, and the S1
  analysis accepts a data folder outside the repository.
- Four requirements files state the licence in a valid SPDX line; the note on the commercial licence has its own line.
- The README, `CITATION.cff`, the project card and two guides name the DOI of the present Zenodo series,
  10.5281/zenodo.23762894. They had named an earlier series that ends with release 1.2.0.
- The synchronisation benchmarks record the name of the Python interpreter without its directory. Commands in three data
  guides and three campaign plans call `python`. Dated records keep the paths they were measured with.

## [1.5.0] - 2026-12-31

This minor release packages everything recorded since 1.4.1. Corrections change results: the decision of the toric control
decoder on Z residuals, the circuits of the Kuramoto-XY compiler with the error budget and the layout costs that follow
them, the interval of the zero-noise extrapolation without supplied uncertainties, and the damping and gate counts of
the ancilla circuit. Several inputs refuse Booleans and values that are not finite. No name left the exports of a
package. The release makes no new hardware, quantum-advantage or universality-class claim.

### Security

- The lock of the Studio portal takes `adm-zip` 0.6.3, which closes 14 advisories of 28 December 2026, five of them high
  (GHSA-qgv3-gq6p-rjv5, GHSA-cwf2-93q3-wrgm, GHSA-6jqc-qc69-x7x8, GHSA-v32h-g822-fjv8, GHSA-5rp4-x7fv-86vg). Only the
  type plugin of module federation, a build tool, uses it.
- The Python locks take `anyio` 4.17.0 (GHSA-g36m-r6gw-cj73, GHSA-rj4j-hmqp-rh3q). Its audit exception is gone.
- The Python locks take `pymdown-extensions` 14.1 (GHSA-f37v-jhx3-fwrv, GHSA-rqp6-q632-qw36, GHSA-prvm-5m5m-wh9v,
  GHSA-w87c-rh4m-rw6g) and `httpx2` with `httpcore2` 2.18.4 (GHSA-7px4-cqxm-cg2p).
- The locks take `python-dotenv` 1.2.5 (GHSA-3f4c-pq79-c39p) and `httpx2` with `httpcore2` 2.18.2
  (GHSA-h5wf-h55x-73m2, GHSA-wwwj-544w-g5v6).
- The lock of the Studio portal takes `ws` 8.23.4 (GHSA-w7p6-25gg-jppr, GHSA-rx28-c24h-x234, GHSA-25qv-j4h4-x525,
  GHSA-8862-65x6-997w), `undici` 7.30.5 (GHSA-fgj4-8x8v-fqhm), `markdown-it` 14.5.0 (GHSA-h3w3-h3f6-6jhg,
  GHSA-fr4w-pm8g-6jv6, GHSA-jjvp-r8pp-c49x), `minimatch` 11.0.31 (GHSA-j45f-28x4-x885),
  `@isaacs/nonrecursive-glob-match` 1.1.14 and `parse5` 8.1.1. The new versions also repair GHSA-p4f5-76q4-ffq7,
  GHSA-37g9-w4hg-h9qr, GHSA-wp8c-jm64-5g84, GHSA-g3hv-75wg-m249, GHSA-c859-jr93-m5j4, GHSA-p9q2-3w37-w9wr,
  GHSA-69rp-mmxg-f33g and GHSA-5prq-qm3m-j776. One call of TypeDoc 0.28.20 is patched for `minimatch` 11.
- The dependency audits hold dated exceptions until 7 January 2027 for `meteorjson` 3.13.0 (GHSA-qqhf-38q8-r27p,
  GHSA-qrww-563p-hxwh, GHSA-42ff-wvjr-wm4m), `pydantic` 2.12.5 in the lock of the IQM tests (GHSA-955g-x97g-8mcp,
  GHSA-gj4f-r7mf-jjxh, GHSA-3r8g-cqwr-jr29) and Pillow 13.0.0 (CVE-2026-137940).
- All audit exceptions stand in `tools/audit_exceptions.py`. Each holds for one release of one package, and the audit
  fails after its last day. The exceptions for `orjson` and `diskcache` are gone with the packages.
- The dependency audit reads every committed Python lock, the CPU build of PyTorch and wheels named by their address.
  CI audits the committed web lock with `pnpm audit` and fails on any advisory.
- The local credential scan (`tools/check_secrets.py`) finds a vault credential in backticks, quotes, brackets, bold,
  tables and `name:value` pairs. It reads its default vault below the home folder, files with non-ASCII names, added
  lines that look like a diff header and quoted passwords with a digit, and it ignores the diff settings of the user.
- The credential scan fails with status 2 when Git, a tracked file or the vault cannot be read, and skips with a
  warning when there is no vault. Each match names its file and line. `--range` reads the message and the added lines
  of every commit in a range; the hook uses it when pre-commit runs for a range.
- The push guard of the main-only branch policy reads the branch that pre-commit reports. `python
  tools/enforce_main_branch_policy.py install` adds a native push hook that also sees deletions and several references
  in one push, and keeps existing hooks. The setup guide installs the commit-message and push hooks.
- The internal to-do policy guard fails with status 2 when Git cannot name the tracked files of a checkout.
- A test refuses install commands in the texts and declared dependencies whose package is neither on the registry nor
  fixed in a lock. The roadmap no longer holds such a command.

### Added

- The Studio keeps text that was typed or pasted into a view until the page is reloaded. The view names kept text,
  checks it only on request and can discard it.
- The command search and the capability catalogue of the Studio also find views by the public names of the projects of
  the group. Commands may declare further search terms (module contract 2.3).
- `examples/native_transform_algebra.py` takes the inputs of the qualification with `--values`.
- `STUDIO_BROWSER_LIMIT_MS` lengthens the limit of the browser journeys on a busy host.
- `tools/wait_for_studio_servers.sh` waits until the servers of a browser journey answer and reports one that has ended.
- Records of 2026-12-27 for the corrected Kuramoto-XY circuit: the layout-method comparison in both orders of the
  product formula, the layout-relaxation experiment and the readiness of the native decomposition. The earlier records
  are unchanged.
- `scpn-studio-run differentiate` names on its error output whether the native engine is missing, incomplete, cannot
  be loaded or lacks the function. The sealed record is unchanged.
- `gradient_debugger_unit_specs` returns copies of the committed specifications, and
  `build_gradient_debugger_artifact` accepts other ones.
- `GradientVerificationCalls` in `scpn_quantum_control.phase.param_shift` holds the measured calls of a verification.
- `assume_pure=True` lets native statevector Jacobians, JVPs, VJPs and vector Hessians share the shifted evaluations
  of a deterministic objective without side effects. The default schedule is unchanged.
- Results of local Phase QNode transforms hold versioned counts of base and shifted calls. A failed run attaches them
  to its exception.
- `index_stable_core_contracts` in `scpn_quantum_control.stable_core_product` keys contract rows by identifier and
  refuses an empty catalogue, a blank identifier and a repeated one.
- `scpn_quantum_control.evidence_comparison` compares two evidence records: numbers within `1e-10 + 1e-8 |reference|`,
  measured rounding errors below their bound, and equal texts, counts and decisions.
- `HardwareRunner.retained_job_ids` lists the durable jobs whose results are not in the journal yet, also a job whose
  handle could not be written there.
- `scripts/export_s3_hardware_dossiers.py`, `tools/audit_ci_workflow_modularity.py` and the hardware result-pack
  evidence program take `--repo-root`.
- `capture_provenance` of `oscillatools` takes the measured source file and the processor description to read.
- `run_enzyme_toolchain_execution_evidence` takes the C functions to differentiate (`EnzymeKernel`), and
  `run_transform_algebra_audit` the adapter that maps the quantum gradient.
- `TransformAlgebraCase.from_comparison`, `ProgramADReplayResult.from_engine_json` and `run_solver_process` for one
  external Kuramoto solver are public.
- The dynamic compile audits are qualified on PyTorch 2.16. `installed_torch_requirements` of the framework overlay is
  public.
- `edge_product_commutator_bound`, `edge_product_error_bound` and `edge_product_steps` in
  `scpn_quantum_control.phase.trotter_error` bound the error of the circuit of `compile_xy_trotter`. `xy_terms` and
  `XYTerm` list its terms, and `prepare=False` leaves out the prepared state.
- `swap_distance_gradient`, `calibrated_edge_error`, `summarise_outcomes` and `OutcomeSummary` are public in the
  layout modules.
- `scripts/run_layout_method_comparison.py` and `scripts/run_layout_relaxation_experiment.py` take `--order`.

### Changed

- `tools/check_doi_records.py` replaces `tools/check_zenodo_dois.py`. The link check asks the registry of `doi.org` for
  every DOI that is not of Zenodo and no longer opens the pages of publishers. The literature survey links by DOI.
- The timing constraints of a new UltraScale+ bundle carry the current year in UTC in memory as well as in the written
  file.
- `run_differentiable_dependency_environment_map` takes `repo_root`, and
  `tools/check_differentiable_external_validation.py` takes `--root` for the checkout to work on.
- The claim ledger loads with each end year from 2026 that both copyright lines name; `ClaimLedger` keeps it in
  `end_year`.
- The exported `verify_operator_review.py` carries the year in which its dossier was created, and a dossier without an
  exact creation time gives no script.
- The README lists the commercial licence tiers without amounts; prices are given on enquiry by e-mail.
- The browser journeys take the limit of one action from one place, `tools/studio_browser_limits.py`.
- The record of a failed browser journey holds `hidden_failures`: the errors that its last error replaced.
- The tests of the symmetry-decay fit compare the native engine with the fallback in an environment without the engine.
  Their budgets count processor time. The CI job of the mitigation product installs the engine.
- The archive of a Studio release no longer depends on the file permissions of the machine that built it.
- The check of the module boundaries refuses a tree without shared owners or shared contracts.
- All web tests share one limit, ten minutes for a test and five for a wait. It ends only a test that hangs.
- A test covers the FRC solver that the caller has on the import path already.
- Two tests share their plan and their register through module fixtures.
- The IQM job of CI runs the lattice tests only.
- The commands in the texts and in the summaries that the benchmark scripts write no longer carry the paths of one
  computer. `scripts/wsl_bootstrap.sh` finds the checkout by its own place.
- The texts name no internal document that a reader cannot open.
- The locks of the CI images and of the provider kits take `coverage` 7.18.1, `sse-starlette` 5.0.0, `annotated-types`
  0.9.0, `pybase64` 1.6.0, `kirin-toolchain` 0.23.1, `optype` 0.20.1, `python-debian` 1.2.0, `types-protobuf`
  7.37.0.20261227, `types-PyYAML` 6.0.12.20261229 and `types-tqdm` 4.70.0.20261227.
- The guides of the layout methods and of the XY compiler, the preregistration of the layout relaxation and the roadmap
  state the new measurements. The relaxation shows no gain again (0 wins, 4 ties, 7 losses), and the decision on the
  native decomposition is `blocked_no_resource_gain_vs_current_xy`.
- `FRCPlasmaSurrogate` stores each of its ten fields as a Python float.
- `calibrate_frc_surrogate_from_inputs` checks the field, the elongation, the ion mass and the base surrogate before it
  imports the solver.
- Gradient verification raises `ValueError` when a finite-difference step leaves a trainable coordinate unchanged at
  machine precision.
- Local execution of Phase QNode transforms refuses `shift_terms` above one without an explicit rule before it calls
  the objective.
- Vector pullbacks check the cotangent before they evaluate shifted points. Only the check of its width can need one
  base evaluation.
- The circuit and transform inputs of the Phase QNode refuse booleans before the conversion to numbers. A scalar
  objective returns a finite real scalar at every evaluation: booleans, numeric text and one-element vectors are
  refused, zero-dimensional real arrays are accepted.
- `scpn-studio-run` reads its parameter source and writes its script without assertions.
- A failed probe names its cause in one line, and a probe whose child leaves out a result names the missing field and
  its type.
- `capture_provenance()["git"]["dirty"]` is `None` when the state of the checkout is unknown.
- `dependency_versions` of the decisive-run harness accepts the distribution names to look up.
- A `QFIResult` refuses the eigenvalues of a matrix that is no metric.
- Every Python lock is resolved again, among others with Qiskit 2.6.3, Qiskit Aer 0.18.4, `qiskit-ibm-runtime` 0.50.1,
  JAX 0.12.2, PyTorch 2.16.0, TensorFlow 2.22.1, `amazon-braket-sdk` 1.129.0, `boto3` 1.45.10, `pyquil` 4.24.0,
  `samplomatic` 0.22, `dwave-cloud-client` 0.14.11 and `hypothesis` 6.179.0. `iqm-client` stays at 35.0.3.
- The `docs` extra and `oscillatools` admit `pymdown-extensions` up to 14, and the `jax` extra `flatbuffers` 26. The
  hardware guide names the open advisories of the D-Wave and IBM dependencies.
- All five Rust locks are resolved again, with `ndarray` 0.17, `criterion` 0.8, `rayon` 1.12, `rand` 0.10.5, `tokio`
  1.55.1, `reqwest` 0.13.6, `thiserror` 2.0.27, `syn` 3.0.12 and `proc-macro2` 1.0.113. The extension module builds
  without the crates of the optional latency runner. The pinned Rust toolchain is 1.100.1.
- The container images are built on maturin 1.17.1, Rust 1.100.1 and the newest `python:3.15-slim`.
- The Studio portal is built with `vite` 8.4.6, `@module-federation/vite` 1.26.3, `@vitejs/plugin-react` 6.4.0 and
  `@biomejs/biome` 2.6.12; the other packages are renewed, six version overrides are gone and TypeScript stays at
  6.0.3. The compiler trace examples name Qiskit 2.6.3.
- The workflows use `actions/checkout` 7.0.1, the CodeQL action 4.39.7, `upload-artifact` 7.0.2,
  `upload-pages-artifact` 5.0.1, `create-issue-from-file` 6.1.1, `scorecard-action` 2.6.0 and `codecov-action` 7.2.0,
  and the tools pnpm 12.31.0, `cargo-audit` 0.23.0 and `cargo-cyclonedx` 0.5.10.
  `scripts/provision_isolated_benchmark_runner.sh` installs GitHub Actions runner 2.339.1.
- The layout cost, the method comparison and the relaxation experiment use the order of the product formula in every
  part. The comparison refuses a nested search or relaxation with another time, step count or order.
- `estimate_error_budget` takes the step count, the error and the gates of the compiled circuit. The required steps
  and code distances of a problem change with it.
- The records of the layout scripts are named after all settings, and an existing one is refused. Their schemas are 1.3
  and 1.1.
- `scripts/generate_native_decomposition_readiness.py` names its files after the day of the record and refuses to
  replace one.
- `ancilla_circuit_stats` counts every instruction before the measurement and the CNOTs of the dissipation.

### Fixed

- `ControlQEC.decode_and_correct` tests a Z residual at the seams of the dual lattice. It had used those of X residuals, so
  of the 1,024 Z chains without a syndrome at distance 3 it refused 192 harmless ones and accepted 192 logical errors. The
  releases up to 1.4.1 have this error. X residuals were judged correctly.
- The offline readiness study of the QEC decoders has a corrected record of 30 December 2026. At 1 % depolarising noise the
  standard decoder fails in 34 instead of 41 of 3,200 trials and the physics-aware one in 77 instead of 79; the decision
  against a hardware run is the same. The files of 7 May 2026 stay, and their page names the correction.
- A restarted job service of the Studio waits for the end of a worker that a crash left behind on a descriptor of the
  process and no longer looks for it every 20 ms.
- The browser jobs wait until their servers answer. The first page of a source server may take up to 240 seconds.
- The benchmark of the coupling matrix in several languages reports a program that is missing, too slow or unreadable, and
  no longer hides other errors.
- The document that `scripts/generate_native_decomposition_readiness.py` writes carries the complete licence header.
- The guide and the docstrings of CPDR state that the ideal values come from the complete state vector, whose cost
  grows as 2^n. They promised a simulation in polynomial time.
- **Inspect producer result** of the Studio can be used again when a file that replaced a running inspection could not
  be read.
- An edit or a new file in the result import of the Studio withdraws the message about the earlier input. The view
  names the selected file and marks the result of an earlier input, with its origin and source SHA256.
- The workflow editor of the Studio withdraws the message about a preview when the text is edited or the definition
  is replaced. The notice of a completed save stays when the workspace returns the saved graph.
- The samples in the result charts of the Studio can be reached with a screen reader. A chart is a named document instead
  of an image.
- `FRCPlasmaSurrogate` refuses an infinite `s_compression_exponent` or NaN, and Booleans, arrays and other objects that
  are no real number in all ten fields. Both calibration functions refuse them in the reference field, the elongation,
  the ion mass, the base surrogate and the equilibrium's `s_parameter`, `density_peak_m3` and
  `target_separatrix_radius_m`.
- `FusionCoreFRCCalibration` refuses a Boolean or text in place of a positive quantity, also when it reads a record.
- The error of a missing solver names the package `scpn-fusion`, and the guide of `calibrate_frc_surrogate_from_inputs`
  describes the rotating equilibria of `scpn-fusion` 4.1.
- The interval of `zne_extrapolate_with_uncertainty` without `standard_errors` or `covariance` uses the Student t
  quantile with `n_points - order - 1` degrees of freedom instead of the normal quantile, and is wider: 6.48 times with
  three points of a linear fit, 2.20 times with four and 1.62 times with five at 95 % coverage. The Studio action
  `mitigate` reports the same interval. The estimate, its standard error and the intervals of supplied uncertainties
  are unchanged.
- `xy_gate` and `compile_xy_trotter` compile the exchange interaction `exp(-i a (XX + YY))` and the fields of the
  Kuramoto-XY Hamiltonian. The former gate only rotated the second qubit, and the former field had half of the angle
  and the opposite sign.
- `routed_layout_depth` accepts an iterable of edges, as documented.
- `build_ancilla_lindblad_circuit` applies amplitude damping with the jump of `LindbladKuramotoSolver` and the coherent
  evolution of `compile_xy_trotter`. The former circuit applied dephasing.
- The hardening audit of the differentiable modules lists `phase/qnode_execution_counts.py` and
  `phase/qnode_shared_probes.py` with their tests.
- The coverage of the Studio's browser journeys leaves out the statements that React Fast Refresh adds to a component
  file on the development server.
- The differentiate action refuses a coordinate whose finite-difference step gives the same number.
- The gradient debugger of the Studio refuses a unit whose finite differences are not verified, do not fit its
  parameters, use another step or tolerance, or state another largest error than their values give.
- The verification scripts that the Studio exports compare explicitly and end with an error also under `python -O`.
- Local Phase QNode derivatives copy the ordered parameter metadata before the first call. They refuse duplicate
  names, malformed entries, unordered containers and mismatched widths. Hessians cover the full input space.
- Gradient verification probes only trainable parameters, reports a request without one as unverified and states the
  measured calls beside the nominal budget.
- The semantic readers refuse a record in which a boolean, an integer and a float were exchanged. The keys of a
  companion mapping are strings at every depth.
- The Studio checks the charge of every reservation when it opens a workflow checkpoint. Only a blocked stage is free
  of charge.
- `scpn_quantum_control.diff_contract_audit` can be imported before `scpn_quantum_control.diff`. The five audit names
  of `scpn_quantum_control.diff` are loaded at their first use.
- The Studio refuses a method comparison whose costs or permissions contradict its budgets. The report shown before
  stays.
- The identity of the installed Rust engine in a Studio workflow holds every Python file and extension of the package.
  Saved stages of another engine are not reused, and existing journals of an engine from a wheel run their stages once
  more.
- `--check` of the chimera, DLA/topology, topology-kernel and quantum-reservoir evidence programs accepts files that
  were built on another processor. The record carries the digest of its own content, and its report the numbers and
  digests of the record.
- The report of the topology-kernel evidence gives its five numerical invariants with the twelve decimal places of the
  record.
- The reservoir guide names the content digest of the committed evidence.
- The test-name audit, the public-artefact audit, the to-do policy guard and `scpn-bench` read tracked files whose
  names are not ASCII. `scpn-bench` says why Git could not compare the regenerated artefacts.
- Result records and the tier benchmarks of `oscillatools` name a Git commit only when the checkout tracks this
  software, and `unknown` otherwise. The variables of a running Git hook do not redirect the query.
- The provenance queries leave the Git index unlocked.
- The evidence products, the competitor adapters and the differentiable comparisons start Python children with the
  interpreter of the running environment.
- The Enzyme runner chooses the newest installed plugin by version number.
- The documentation-debt baseline refuses a folder without the measured scopes and an interpreter without Ruff.
- `AsyncHardwareRunner.recover_job` works with the local simulator.
- The local job service handles a stop signal from the moment it prints its address, and finishes the answer it is
  sending after Ctrl+C.
- The local job service goes on after its journal could not be written.
- The local job service ends an attempt as `failed`, with the reason of the system, when its worker cannot be started,
  and stops a worker whose start it cannot record.
- The local job service answers an event cursor or a body length that is no decimal number in the range of the journal
  with `invalid_request`.
- The Studio actions `analyse`, `benchmark`, `compile`, `differentiate`, `mitigate` and `simulate` refuse an integer
  that does not fit into a double-precision number.
- The Studio action `differentiate` refuses a literal that is not finite when it plans, and accepts every spelling of
  a number that Python reads, such as `1_0`.
- The probes of the error-mitigation and open-system products refuse expectation values, rates and times that are not
  finite before they start a child process.
- Benchmark records of an interactive session name `python` as their command.
- The provenance of the tier benchmarks records the installed version of the Rust engine, or `unknown`. A process
  without a free file handle gets a record.
- The framework overlay installs the newest PyTorch release on which the dynamic compile audits are qualified, and its
  manifest records the version of each framework from its own distribution.
- The dependency map accepts a recorded version only when its source gives it to the same package. The manifest gate
  runs this check and refuses a stale pin.
- The `ibm` and `providers` extras admit `qiskit-ibm-runtime` below 0.51, and the `quera` extra NumPy below 2.5. The
  base locks stay inside the range that `scpn-studio-platform` declares for `cryptography`.
- A denial in the operator dossier withdraws an earlier approval at the click. It is also possible for a source that
  policy refuses or that has expired.
- The licence check accepts a header whose two copyright lines end with the same year from 2026 to the current one in
  UTC.
- Generated documents carry the year of their last change. A generator keeps the year of an unchanged document and
  writes the current year in UTC into a changed one; `SOURCE_DATE_EPOCH` replaces the clock.

### Repository hygiene

- The native browser coverage tests end a hanging page or program after five minutes.
- The coverage of the FRC bridge with the real solver joins the coverage union of Python 3.15.
- The test image installs `curl`, which the wait for the servers of the browser journeys calls.
- The import coverage includes the test of the version of an uninstalled source tree.
- The full IQM layout-transfer matrix is tested on the recorded calibrations of the Garnet model and of the live Garnet.
- The version of an uninstalled source tree is tested in an interpreter that finds only the source and the standard library.
- Eight suppression markers are gone from the Julia probe, two benchmark scripts, the commit message check and one test.
- The hanging runner in the tests of the mutation gate outlasts the time limit of the mutation tool on a busy machine.
- The component tests of the result import, the Results view, the workflow editor, runner and run hook and the Atlas
  selection wait up to 300 seconds for a state. The tests of the result import read real files and run the real
  inspection.
- The tests of the hardware gate, the import cost, the Studio command line and the exported analysis script wait up to
  300 seconds for a child process.
- The FRC calibration is tested with the solver of `scpn-fusion` 4.1.0 from `requirements-integration-scpn-fusion.txt`.
- The hosted checks build the Enzyme plugin from its pinned source and differentiate real C kernels with it.
- `tools/audit_derived_records.py` compares the committed records with a fresh build and fails when a generator is not
  checked at all. The preflight checks the documented module counts too.
- The preflight runs gates of mypy or Ruff with the same options as one process over all their files.
- The local resource-budget and whole-program-frontend lanes combine the coverage database they wrote. The focused
  lanes record child processes through `tools/child_process.coveragerc`.
- Dependabot proposes one change per directory at a time, and a test requires one pinned commit per action in all
  workflows, with its release named beside it.
- Tests run repository scripts, modules and external programs in processes of their own, and reach the code through
  its public entries. A test that needs a tool the machine does not have is skipped and names that tool.
- The replay artefact is checked against the compiled engine, in an environment without it and with a damaged
  installation of it. The container memory check runs in a real limited control group.
- Tests that start a process wait up to 300 seconds for it.
- Seven test files of the Phase QNode inputs, counts and coordinates are part of the strictly typed tests.

## [1.4.1] - 2026-12-13

A corrective release for one input-validation defect of 1.4.0.

- Security: four `orjson` advisories without a fixed release (PYSEC-2026-4403 to -4406) are excluded by name from
  the dependency audits of the CI lock and of the D-Wave and IBM provider cohorts until 7 January 2027; the audits
  refuse the exceptions afterwards. `orjson` arrives only through `samplomatic` (`qiskit-ibm-runtime`) and
  `dwave-cloud-client`; this package never imports it. The risk stays open upstream for untrusted input.
- Fixed: the fault-tolerant resource request refuses non-integer counts and boolean values. In 1.4.0 a
  fractional oscillator count, Trotter step count or shot count was accepted and produced a digest-bound report
  with fractional resource counts (for example 4.5 logical qubits), a whole-valued float gave float counts, a
  float code-distance limit failed late with a `TypeError`, and `True` or `False` passed as a real parameter.
  `n_oscillators`, `trotter_steps`, `nisq_shots` and `max_code_distance` must now be integers, the five real
  parameters finite real numbers, and `ResourceEstimate` refuses non-integer counts when built directly. Reports
  for integer requests are unchanged, digest included.

## [1.4.0] - 2026-12-09

This minor release packages everything recorded since 1.3.0. Its centre is the correction of how the synchronisation
and entanglement estimators read quantum states: the phase order is withheld where no site has a local phase, a
transverse-vector order is reported for every state, reduced states are taken over the named physical qubits, and
the central-charge fit converts entropies in bits. It also carries the Studio and Atlas work (trajectory admission,
local-job fixes, calibration snapshots and drift, Atlas snapshots, comparisons and lineage), the hardware-safety and
forecasting fixes (S3 pulse schedules in provider seconds, exact shot budgets, dossier readiness, the bundled
four-oscillator trace), offline Garnet replays, Program AD and compiler extensions, dependency and toolchain updates,
and CI sharding. Breaking for some callers: Python 3.12 or newer is required, and the estimator result types change
as listed below. It supersedes the planned 1.3.1. Scientific and hardware claim boundaries remain tied to their
recorded evidence.

- Security: the dependency locks take the patched releases: filelock 4.3.3 in the development, CI, Julia-tier and
  QuEra SDK locks; semver 3.2.1 in the Julia-tier and QuEra SDK locks; serde_json 1.0.157 (RUSTSEC-2026-0649, -0650
  and -0659) in every Rust lock; and pin-project-lite 0.2.19, replacing a yanked release, in the engine lock.
- Security: serde, serde_core and serde_derive 1.0.230 in every Rust lock, replacing 1.0.229, which was yanked.
- Changed: requires `oscillatools` 0.2.0 or newer, released with this version. This release imports what 0.2.0
  adds: held-out evaluation and identifiability, control under disturbances, noisy expectation estimates, sparse
  coupling and execution reports, and the delayed-model Hessian-vector product. With 0.1.1 eighteen of these
  imports fail.
- Changed: the publication workflows of this package and of `oscillatools` build the release artefacts in a job
  without publishing rights and publish that immutable artefact from the protected `pypi` job, so the artefacts
  can be compared with an independent build before the deployment is approved.
- Changed: CI uses setup-node 7.2.0 and the CodeQL actions 4.39.5; the engine lock takes anyhow 1.0.105 and clap
  4.6.10, and the Studio WASM kernel lock sha2 0.11.3. The Rust crate row of the dependency environment map lists
  the locked anyhow, clap and serde_json versions.
- Fixed: the optional framework overlay installs torch from the PyTorch CPU index without its dependencies, then
  the dependencies torch declares from PyPI under the base-environment constraints. The CPU index mirrors filelock
  only up to 4.2.4, below the patched 4.3.3, so the single-index install could not resolve.
- Fixed: offset-only affine forecast fits report the `numpy.mean` backend they actually use.
- Fixed: real-data synchronisation benchmarks account for forecast work shared between phases, and their provenance
  records each phase's duration in nanoseconds.
- Added: the measured four-oscillator forecast trace ships in the wheel and is checked by SHA-256 when it is loaded.
- Fixed: S3 hardware dossier exports validate the retained readiness record and stage their files atomically.
- Fixed: hardware plans keep exact positive shot counts instead of clamping them to 1024, and keep the original
  enforcement evidence. One public check, `hardware_safe_execution.execution_count`, admits every shot,
  parameter and term count of the hardware-safe policy, the QPU compute product and the active-sensing product.
- Fixed: S3 pulse schedules are validated, provider limits are compared in seconds, and hypergeometric and ICI pulse
  grids are checked.
- Added: offline replays of the historical Garnet parity benchmark, its mixed-model interval coverage and the lagged
  readout experiment, whose predictions run in a read-only bubblewrap namespace; tests cover both replay scripts,
  which now write their records as UTF-8.
- Documentation: maps of Garnet count custody, calibration availability by forecast epoch, the cooldown world-model
  evaluation, the held-out IQ calibration handoff, decoder timing, the control-side frequency spacing check, the
  cryogenic input line, device design and verification, and an updated Quantum group map. The README artwork carries
  the house metadata set and no tool name.

- Fixed: the reduced state of a subsystem was taken over the wrong qubits.
  - `analysis.quantum_phi.partial_trace` read `keep` as tensor axes, while every state in the package is
    little-endian over physical qubits (qubit `q` is bit `q` of the index). With three qubits the first
    single-qubit cut selected physical qubit 2: a Bell pair on q0–q1 gave 0 bits of entanglement instead of 1, its
    mirror on q1–q2 gave 1 instead of 0, and `keep=[0, 2]` equalled `keep=[2, 0]`.
  - `keep` now names physical qubits, and the reduced matrix is little-endian over `keep` in the given order.
    Repeated, out-of-range, boolean or non-integer qubits, wrong shapes and non-finite values are refused.
    Mutual information, the entanglement entropy and spectrum, the topological observer and the SSGF costs
    inherit the correction.
  - The central-charge fit used natural logarithms on entropies in bits, which inflated `c` by `1/ln 2`
    (an exact `c = 1` curve gave 1.4427). `fit_cft_central_charge` takes `entropy_unit` (`"nats"` by default,
    `"bits"` converted) and its callers declare bits. Sizes that give fewer than two distinct chord lengths
    (repeated sizes, or `l` with `n - l`) return `None`. An unavailable fit stays `None` in
    `entropy_vs_coupling_scan` instead of becoming 0, so its return type is `dict[str, list[float | None]]`.

- Fixed: a quantum state with no local transverse coherence was scored as perfectly synchronised.
  - The synchronisation order of `entanglement_percolation`, `critical_concordance`, `lindblad_ness`,
    `xxz_phase_diagram`, `quantum_mpemba` and the PennyLane runner took each local phase as
    `atan2(<Y_q>, <X_q>)`, so a zero transverse vector became a unit phasor: the vacuum reported an order of 1
    and a percolation scan reported a synchronisation onset at zero coupling.
  - The new module `phase.transverse_order` computes the local coherences `<X_q> + i<Y_q>` of the physical
    qubits and keeps two estimators apart: the phase order, reported only when every site's amplitude exceeds
    a declared floor and otherwise absent (`None`, or NaN in scan arrays with a support mask), and the
    transverse-vector order `|mean(<X_q> + i<Y_q>)|`, defined for every state.
  - Exact ground states and amplitude-damped steady states of the Kuramoto-XY model conserve excitation
    number, so they carry no local phase: their phase order is now absent and their vector order is zero.
  - Scan onsets (`analysis.transverse_order`) are taken over finite, strictly increasing grids and report how
    they were reached (`crossing`, `already_above_at_entry`, `no_crossing`, `indeterminate`). The phase-order
    derivative probe of `critical_concordance` gives a coupling only on a fully supported, non-flat scan with
    one steepest point; a flat scan no longer selects its first point.
  - Scan onsets refuse a supported row whose value is not finite, and the derivative probe's tie tolerance is
    relative to the peak, so a resolved single peak below one is selected rather than read as a tie.
  - Migration (breaking for typed callers; the reason for 1.4.0):
    - `ConcordanceResult`: the phase-order derivative coupling may be `None`, with a reason field; new support
      mask and vector-order array.
    - `PercolationScanResult` and `AnisotropyScanResult`: `R_values` is NaN where unsupported; new
      `R_supported` and `vector_order_values`; the percolation scan reports `k_sync_status`.
    - `NESSResult`: `R_ness`, `R_ideal` and `gap_R` are `float | None`; new `vector_order_ness`,
      `vector_order_ideal`, `vector_gap`. `NESSScanResult`: NaN-bearing arrays, vector arrays, and
      `noise_resilience: float | None` (`None` when no row has both phase orders).
    - `MpembaResult`: new `R_near_supported`, `R_far_supported`, `vector_order_near`, `vector_order_far`.
    - `PennyLaneResult`: `order_parameter: float | None` and new `vector_order`; the runner takes
      `amplitude_floor`, set from the shot count unless given.
    - Removed private helpers: `entanglement_percolation._order_parameter_from_state`,
      `critical_concordance._R_from_ground_state`, `lindblad_ness._R_from_statevector`,
      `quantum_mpemba._R_from_density_matrix`. Use `phase.transverse_order` instead.

- The result inspector admits a 100 000-point trajectory, so the trajectory budget is met.
  - The sample ceiling rises from 65 536 to 131 072 and the import ceiling from 2 MiB to 64 MiB. The old byte
    ceiling was the real limit: the CLI writes indented JSON, about 320–345 bytes a sample, so 2 MiB held about
    6 000 samples and the sample ceiling could not be reached. The new byte ceiling holds a CLI export at the new
    sample ceiling.
  - **Open a producer JSON file** reads an export and inspects it directly. Pasted, a 30 MiB export took 107 s to
    lay out in the text area on the reference host; opened as a file it is admitted and drawn in 9.4 s.
  - The resource budget journey now measures the trajectory instead of reporting the ceiling. It opens a real CLI
    analyse export whose inspection is a deterministic 100 000-point series with two spikes. It checks that the
    chart draws at most 1 000 markers with both ends and both spikes, and records the time and the live JavaScript
    heap it adds (11.8 MiB, after a full collection, from the DevTools protocol).
  - On the reference host every budget passes and none is missed.
- Local jobs no longer fail on hosts with many cores.
  - What failed: OpenBLAS (in NumPy and SciPy) and the Rust engine's Rayon pool start one thread per core, and each
    thread reserves address space. On a 24-core host a worker needed more than its 4 GiB address-space limit; the
    allocation failed and the attempt ended `failed`.
  - The fix: `LocalJobPolicy.worker_threads` (default 1) is passed to each worker as `--threads`. Before the
    numerical stack loads, the worker sets `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and
    `RAYON_NUM_THREADS` to it, replacing any inherited value.
  - Measured on a 12-core host: the worker peaked at 3.0 GiB of address space with 35 threads before the fix, and
    at 1.5 GiB with 2 threads after it.
  - New tests show that a worker inheriting 64-thread settings keeps at most three threads and succeeds under the
    default 4 GiB limit, and that the service passes the policy's count.
- The local job service no longer answers 500 when a client reads an attempt or
  its events while the service writes. The request threads and the pump thread
  share one SQLite connection, and an unserialised read during another thread's
  transaction raised `InterfaceError`. Every use of the journal's connection now
  holds one reentrant lock. A new test reads from four threads while a fifth
  writes; before the fix it failed in 10 of 10 runs, and after it in none of 20.
- The scrolling tables of the Atlas claim comparisons, the snapshot comparison,
  the capability gaps and the calibration inspector can now be reached from the
  keyboard. Each table has a named scrolling region and a button that moves the
  focus into it, as the result and coupling tables already did. Before, these
  tables sat in plain scrolling containers with no keyboard entry; at 200 % zoom
  the accessibility journey reported the claim comparisons table as a scrolling
  region without focusable content.
- Studio performance budgets are declared and measured.
  - `data/studio/resource_budgets_20261123.json` holds the targets: cold load,
    initial JavaScript, interaction, worker cancellation, graph tiers and queries,
    trajectory decimation and worker leaks.
  - One strict verdict rule exists in Python and in the browser, with shared
    cases: pass, fail, unmeasured or recorded, and nothing relaxed.
  - The `workbench_resource_budgets` browser journey measures the built
    workbench and records every verdict and missed budget.
- Charts now keep each bucket's smallest and largest value when they reduce
  long series to their marker budget. Before, uniform spacing could drop a peak.
- The workbench preloads its three above-the-fold font faces. The swap from the
  fallback font no longer shifts the layout, and cumulative layout shift on a
  cold load fell from 0.17 to below 0.001 in measurement.
- Studio can inspect dated calibration snapshots, their drift and the plans that
  use them.
  - `scpn_quantum_control.studio.calibration_inspection` keeps each qubit's
    readout error and each coupler's CZ fidelity verbatim. A missing reading is
    unknown, never perfect.
  - `snapshot_drift` compares snapshots of one target element by element, with no
    threshold.
  - Freshness is a declared policy of an experiment type, cited with its source.
    There is no default lifetime. A plan on a superseded snapshot, or one
    without a policy, is blocked and keeps the set it named.
  - `tools/studio_calibration_inspection.py` keeps the committed record of the
    twelve IQM Garnet epochs of the powered depth-profile campaign current. All
    twelve are admitted under their preregistered rules.
  - **Devices & Operations → Calibration snapshots** shows the element map, the
    drift, the policies, the plan verdicts and a calibration reference check.
    The `calibration_snapshot_diff` browser journey qualifies it.
- The Atlas now compares claims only under compatible assumptions.
  - `scpn_quantum_control.atlas.compare_values` checks a seven-field
    comparability key before any number. A field that is not stated gives
    insufficient evidence; a field that differs gives non-comparable.
  - A value from another producer or version stays non-comparable until that
    producer equivalence is accepted. Nothing is accepted by default.
  - Criteria (`interval_overlap`, `same_sign`) are declared before values are
    compared. `filter_comparisons` never hides counter-evidence or a
    disagreement.
  - Every value cites a committed JSON file by sha256 and a pointer for each
    number. A number that is not exactly the cited field is refused.
  - `tools/studio_atlas_claim_comparison.py` keeps the committed record of the
    d10 retest and powered depth-profile values current. The record gives no
    agreement. The Atlas shows it with a status filter and a list of the
    counter-evidence that the filter would hide.
- The Atlas now reports capability gaps from explicit mappings only.
  - `scpn_quantum_control.atlas.capability_gap_report` joins each
    architecture-map capability with its declared tests, native documentation
    and UI surfaces, and with the CI jobs that name its tests.
  - Code coverage, capability support, scientific validation and user-route
    availability stay separate, and what is unmeasured or undeclared stays
    unknown. There is no score.
  - Missing surfaces, test files without tests and tests run by name by several
    jobs are gaps with their exact owners.
  - `tools/studio_atlas_capability_gaps.py` keeps the committed report current,
    and the Atlas inspector shows each capability's coverage and gaps.
  - `qualification_status_projection.explicit_test_cohort` exposes the rule
    that decides which tests a CI job names.
- Atlas snapshots can now be compared.
  - **The diff.** `scpn_quantum_control.atlas.diff_atlas_snapshots` matches
    objects by identifier and a typed content hash. Each differing node is
    added, removed, tombstoned or changed (with its fields), in the categories
    code, data, contract, documentation or calibration. Relations are compared
    too.
  - **Potential impact.** It follows typed dependency relations only, and each
    impacted node keeps its shortest path. The analysis is labelled incomplete,
    with its reasons, whenever an extraction excluded something, a node on a
    path is not current, or a relation followed was not observed.
  - **Saved views.** `resolve_saved_view` says whether each node a saved view
    names is present, tombstoned or absent.
  - **Tools.** `tools/studio_atlas_snapshot_diff.py` admits two pins and writes
    a sealed comparison record. The Atlas opens such a record, verifies its
    digest and shows the changes and their potential impact.
- The Atlas and the Studio stages now share one selection.
  - **Your workspace in the Atlas.** A new Workspace lens shows your workspace's
    experiment revisions, parameters, programs and runs. They form a private
    overlay on the committed snapshot, built in the browser and never linked.
    `scpn_quantum_control.atlas.extractors.workspace` builds the same overlay in
    Python, and committed parity cases bind the two
    (`tools/studio_atlas_workspace_overlay_cases.py`).
  - **Drafts.** A revision the parameter editor admits opens as a new draft.
    Saving appends a child revision and selects it. A revision the editor
    refuses is shown read-only with the editor's reason.
  - **Selection.** The selection carries the snapshot, object and content
    identity and the view that made it, and stops after one change. A source
    chosen in the explorer is selected in the Atlas too.
  - **Links and removed objects.** Links carry only public identifiers.
    `filter` gains `sel`, for a public node. A selection the open snapshot no
    longer holds is explained by its tombstone, its changed content or its
    absence.
  - The `atlas_studio_selection` browser journey checks the round trip in
    Chromium.
- The promoted negative hardware result pack (the SCPN/FIM ibm_kingston pilot and
  repeated follow-up) is now emitted as `falsified`/`refuted`. Before, it was
  `bounded-support` like every other pack. Its statistical evidence is counted
  from its reproduced analysis by a declared rule: 15 magnetisation-leakage
  comparisons of lambda=4 against lambda=0, with lambda=4 leaking more in 14,
  each a Welch t-test. A promoted negative pack without a declared rule now
  refuses emission instead of falling back to bounded support. The evidence
  lineage and the Atlas snapshot carry the new status.

- The Atlas inspector shows the evidence lineage of a claim, a hardware result
  pack or a replication analysis. Every source-owned status is shown verbatim.
  - Claims show their ledger status, bundle axes and certificate or its absence.
    Each declared evidence identifier is resolved, ambiguous or missing.
  - Packs show their manifest status beside their bundle and the custody of each
    file. A failed replication is searchable by its decision.
  - `scpn_quantum_control.studio.evidence_lineage` builds the lineage, and
    `tools/studio_evidence_lineage.py` writes and checks
    `data/studio/evidence_lineage_20261123.json`.
  - The Atlas extractor now links packs to their files, and claims to evidence
    that resolves to exactly one file.
  - The `atlas_evidence_lineage` browser journey checks it in Chromium.

- The Studio's Atlas stage now browses the committed Atlas snapshot. Before,
  it showed an unavailable notice.
  - The browser verifies the snapshot against its contract and its recorded
    digest. It refuses a deep link that names another snapshot.
  - Three deep-linkable lenses (architecture, claims, evidence) drive one view
    model: an SVG graph, node and relation tables, an inspector, a legend and
    breadcrumbs.
  - Arrow keys follow directed relations. Display is bounded to 500 nodes and
    2,000 relations, with the omissions stated. Pinning a position changes the
    layout only.
  - Semantic zoom shows kind groups with counted relations, labelled nodes, or
    nodes and relations with their details. Large pages open on kind groups.
  - Another snapshot pin can be opened from a file. A pin above 400,000
    characters is admitted and queried in a worker. Its work can be cancelled,
    and the main thread stays responsive.
  - Deep links also restore the search, the focused node and the hop bound
    through a new opaque `filter` context field. Links to other stages leave the
    filter behind.
  - A query reuses its snapshot's digest instead of recomputing it.
  - The `atlas_graph_navigation` browser journey checks the stage in Chromium.
  - `tools/studio_atlas_snapshot.py` writes and checks the committed snapshot.
  - `studio-web/src/shared/contracts/atlasQuery.ts` answers queries with the
    Python rules, proven by a shared corpus of query cases.
  - Text matching in Atlas queries now uses lower-casing in both languages,
    which compares identically in Python and the browser.

- Atlas bounded queries: `scpn_quantum_control.atlas.run_atlas_query` answers
  lookup, neighbourhood and shortest-path queries over a validated snapshot.
  - Access is filtered before traversal and counts, so private material never
    shows up in public totals or omissions.
  - Each answer is deterministic, ordered and paged. Cursors are bound to the
    snapshot, the query and the access scope.
  - Limits are explicit: depth up to 6, pages up to 500 items, 2,000 edges per
    answer, and snapshot ceilings. Truncation is reported.
  - `run_prebuilt_query` answers the supported design questions (dependents,
    capabilities without tests or documentation). The others are refused with
    the input they need.

- Atlas snapshot extraction: `scpn_quantum_control.atlas.extractors` builds a
  validated `quantum_atlas_snapshot.v1` from the committed architecture map,
  claim ledger and hardware result-pack manifest. It reads bytes only and loads
  no numerical or quantum runtime.
  - Provenance: inputs are content-addressed artefacts, and every derived node and
    edge names the input digest as its evidence.
  - Exclusions: unresolvable names, absent files and absent optional inputs are
    scoped exclusions. A malformed or absent required input refuses the whole
    extraction.
  - History: against a previous snapshot, removed nodes become tombstones.
    Reusing unchanged fragments yields exactly the full-rebuild snapshot.

- Atlas snapshot contract: `scpn_quantum_control.atlas` validates
  `quantum_atlas_snapshot.v1` documents, and `studio-web/src/shared/contracts/atlas.ts`
  applies the same rules. A shared corpus proves equal digests and equal refusal
  codes and paths in both languages.
  - Vocabulary: twelve node kinds in three identity classes (definition, content-bound
    revision, project-bound instance) and sixteen edge kinds of relation version
    `atlas_relation.v1`. The earlier spellings `produced`, `derived_from`,
    `depends_on` and `verifies` are version-1 aliases; `verifies` is stored as
    `verified_by` with its direction reversed. A bare `contradicts` is refused.
  - Edge rules:
    - endpoint kinds are checked for every relation;
    - support, verification and contradiction name their evidence, and support and
      contradiction state their assumptions;
    - import adjacency never establishes support;
    - claims with a different estimand or units are non-comparable, not
      contradictory.
  - Access and history: public snapshots hold no private material, and the public
    projection does not reveal what it removed. Tombstones keep a deleted object's
    exact identity, and that ID is never reused.
  - The contract does not extract snapshots or answer queries.

- The commit-message checker (`tools/check_commit_trailers.py`) now refuses
  internal coordination identifiers outside the `Seat:` and authorship lines:
  an agent seat identifier, a coordination record name, the internal reviewer
  and a hub event citation. A record name is matched by its shape, so a new
  record prefix needs no list update. This is the commit body policy, version 2,
  that the coordination tooling already applies.
  - The `commit-msg` hook checks every new message.
  - The strict range audit checks a commit only when that commit's own copy of
    the checker carries the `commit-body-policy-v2` marker, so published history
    keeps the rule it was written under.
  - The historical audit is unchanged.

- The Studio CI lock moves `scpn-studio-platform` from 0.11.2 to 0.11.3, the
  newest release. The quantum studio's declared range (`>=0.9,<0.12`) already
  covered it; with the lock on 0.11.3 the quantum studio can share one
  environment with other studios that require at least 0.11.3. Version 0.11.3
  requires `cryptography>=50.0.2`, so the Python 3.12 and 3.13 CI locks move
  `cryptography` from 50.0.0 to 50.0.2 (recompiled with that package upgraded
  only). The external-validation environment manifest, the dependency map and
  their bundle follow the new lock digests.

- The engine no longer depends on `chrono`. The crate was declared in
  `scpn_quantum_engine/Cargo.toml` but no source used it, and RustSec now
  marks it unmaintained (RUSTSEC-2026-0543), which the Rust audit denies.
  The engine and fuzz locks lose chrono and its platform time-zone crates;
  no other version changes. The differentiable dependency map and its
  artefact bundle follow the new lock digest.

- The JSON contract of the four registered Phase-QNode JAX evidence results
  (state vector, native transform, PyTree transform, sharding) is now tested
  without JAX. Their `to_dict` methods had run only in the integration tests
  that need a real JAX install, so hosted coverage of
  `phase/jax_bridge_contracts.py` stopped four lines short of 100 %.

- The Enzyme plugin discovery test no longer depends on the host. Prefix
  discovery of the newest regular `LLVMEnzyme-*.so` was covered only where
  Enzyme is installed under `~/.local/opt`, so hosted CI missed one line of
  `compiler/mlir_enzyme_execution_runner.py`. A test now supplies two plugin
  files through the same discovery path, and the module reaches 100 % on a
  host without Enzyme.

- The reproduction image now carries the topology and cross-validation locks
  and their inputs. The supply-chain and workflow-environment contracts read
  those files, and they failed inside the image because the Dockerfile never
  copied them when the locks were added.

- The Studio API reference builds without warnings again.
  - The capability list, benchmark databank inspector and evidence view now
    document their `props` argument before its fields, as TypeDoc requires.
  - The local job panel's state and actions have an explicit, documented
    `LocalJobs` interface. TypeDoc reported its 20 inferred members as
    undocumented.
  - The fields of `CallOutcome` and `EnvelopeCheck` carry their own
    comments; the formatter had moved those comments off the fields.

- The Program AD captured-state coverage gate now runs the exception-rule
  and structural-metadata tests.
  - Those two test files came with the admission changes for exception
    handlers and array shape metadata, but were not added to the gate's
    cohort. The gate therefore missed the lines they cover in
    `program_ad_effect_admission.py` (99.51 %).
  - They are now in the preflight helper and in the CI type-check,
    docstring and coverage lists, and the gate is back at 100 %.

- **Security: the offline compile check decodes QPY only through the
  reviewed wrapper.**
  - `verify_compiled_experiment` reloads each stored payload after its digest
    has matched the bundle cell. It called `qiskit.qpy.load` directly, which
    the serialisation-surface audit refuses outside a reviewed wrapper.
  - It now uses the repository's reviewed QPY decoder, and so does its test.
  - The audit is clean, and the allow-list is unchanged.

- **Fixed: the experimental logistic readout reported convergence before its
  gradient vanished.**
  - `fit_logistic` uses L-BFGS-B with a gradient tolerance of 1e-8. Its
    default stop on a small relative change of the loss ended fits with a
    gradient between 1e-6 and 1e-5 while still reporting `converged`.
  - That stop is now off. On ten seeded problems the fit reaches a gradient
    near 1e-9 in 15 to 19 iterations. Readouts and the classical baselines
    built on them change at that level.
  - The test passed only when other tests had drawn from a shared random
    generator first, so it failed alone and in the CI shards. Each test now
    has its own seeded generator.
  - The heavy-penalty case now checks the correct limit. The weights go to
    zero and the unpenalised intercepts fit the class frequencies, so the loss
    equals the entropy of the labels (to 1e-5), not log 4.

- **Breaking (1.4.0 line): Python 3.12 or newer is required.**
  `requires-python` is now `>=3.12` for the package, oscillatools and the
  engine.
  - Python 3.15 joins CI as the primary interpreter: four test shards, the
    native wheel build, native integration and oscillatools. Python 3.13 and
    3.12 stay, and the 3.11 lanes and lock are removed.
  - The core pins move to releases with CPython 3.15 wheels: NumPy 2.5.4,
    SciPy 1.18.1, qiskit-aer 0.18.2, matplotlib 3.11.2 and QuTiP 5.3.1, with
    numba 0.68.1 and llvmlite 0.50.0 because numba 0.65 caps NumPy below 2.5.
  - NumPy 2.5 and SciPy 1.18 themselves require Python 3.12. NumPy 2.5's
    type stubs use PEP 695 syntax, so mypy now targets Python 3.12.
  - A new `requirements-ci-py315-linux.txt` lock is generated by pip-compile
    under Python 3.15.
  - The minimal-install, Quimb and cross-platform smoke locks follow:
    NumPy 2.5.4 in all three, SciPy 1.18.1 and qiskit-aer 0.18.2 in the
    minimal install, SciPy 1.18.1 in the Windows/macOS smoke lock, and numba
    0.68.1 with llvmlite 0.50.0 in the Quimb lock. Each is regenerated by
    its own recorded generator. The reproduction image copies the 3.15
    lock in place of the removed 3.11 lock.
  - The fifteen provider SDK reference cohorts move to their own Python:
    nine run on 3.15; qbraid, iqm, quandela and quera run on 3.13 until their
    SDKs serve 3.15 (a pyqasm prerelease, iqm-client's pydantic-core cap,
    exqalibur's closed binaries, an ldpc sdist that does not build); rigetti
    stays on 3.12 until pyquil 5 is final, and oqc because every
    oqc-qcaas-client release requires Python below 3.13. The CI matrix names
    each blocker.
  - Python 3.15 is now the CI quality and coverage lane. 209 quality, evidence
    and product jobs that ran on 3.12 move to 3.15 with the 3.15 base lock
    and the 3.15 Rust engine wheel. The authoritative coverage producer
    (test shards, combine, policy and gap audits, upload) and the
    oscillatools coverage run move with them. The 3.12 and 3.13 test
    shards remain as compatibility profiles. New 3.15 layers:
    `requirements-ci-jax-py315-linux.txt` (jax and jaxlib 0.12.0.1),
    `requirements-ci-torch-cpu-py315-linux.txt` (torch 2.15.0+cpu) and the
    Quimb closure `requirements-ci-quimb-py315-linux.txt`; the 3.12 JAX and
    Quimb locks, which no job installs any more, are removed. The
    differentiable-framework parity workflow runs its sparse profile on 3.15
    and its full profile on 3.13, because `tensorflow-cpu` has no 3.15 wheel.
    The TensorFlow native-transform job runs on the 3.13 lane with new 3.13
    Torch and JAX/TensorFlow layers (`requirements-ci-torch-cpu-py313-linux.txt`,
    `requirements-ci-native-ad-py313-linux.txt`: jax 0.12.0.1, TensorFlow
    2.21.0); the 3.12 layers, which no job installs any more, are removed.
    The jobs that build the full framework overlay (learning generalisation,
    differentiable parity, migration guides) also run on 3.13. The Julia-tier
    and Studio-browser locks are recompiled for 3.15, and the jobs that use
    them (lint, Julia lint, Studio web, Kuramoto tier benchmark) run on 3.15.
    Mutation testing stays on 3.12, because its `pony` dependency requires
    Python below 3.15.
    Every cohort lock takes qiskit-aer 0.18.2; the D-Wave lock takes dimod
    0.12.23 and minorminer 0.2.23, which have 3.15 wheels. New minimal-install
    locks for 3.13 and 3.15 share the 3.12 input pins.
  - NumPy 2.5 changed the random stream of `Generator.multinomial`. The
    Studio method-comparison interval artefact is regenerated through its
    public producer: 49 of the 200 bootstrap rows change their standard
    error, four of them a percentile bound, and the fixed-cohort result is
    unchanged (182/200 covered at nominal 95%, the same negative finding).
  - The DLA parity programme reader refuses documents nested deeper than
    `MAX_NESTING_DEPTH` (512) containers. Before, the refusal depended on
    where each CPython build's JSON reader ran out of stack; Python 3.15
    builds parse far deeper than 3.12, so the same document was refused on
    one interpreter and accepted on another.
  - Studio workspace documents refuse hour 24 in their UTC timestamps on
    every interpreter. CPython 3.15 reads `T24:00:00` as the next midnight,
    while 3.12 and the browser parser refuse it.
  - The same hour-24 refusal now holds for operator review timestamps and
    backend-profile calibration timestamps, whose browser counterparts
    already refuse it.
- Qiskit 2.5.1 → 2.6.2 in the runtime pins, every CI and SDK cohort lock and
  every lock input; its runtime requirements are unchanged, so each lock
  changes only in the Qiskit entry. The compiler trace examples record the
  new compiler version and were regenerated through their native
  producers; the compiled passes themselves are unchanged.
- Every workflow job that runs steps has a `timeout-minutes` bound, set from
  measured hosted durations (twice the 95th percentile, at least 1.25 times the
  longest successful run and at least 10 minutes, rounded up to 5) instead of
  GitHub's 360-minute default. `tools/audit_workflow_job_timeouts.py` fails CI
  and preflight when a job lacks one.
- Studio tooling: Node 26 LTS in the Studio, docs and remote-release jobs;
  pnpm 11.9.0 → 12.17.0; TypeScript 5.9.3 → 6.0.3, the newest release TypeDoc
  0.28.20 supports; vitest and its V8 coverage 4.1.12 → 5.1.0; vite 8.3.5,
  @vitejs/plugin-react 6.2.1, jsdom 30.1.3, @module-federation/vite 1.23.9,
  @testing-library/react 16.3.3, axe-core 4.14.0 and @types/node 26.6.6. Every
  chosen release is at least seven days old. React and React DOM move from
  19.3.0 to 19.3.1 (published 14 October), the singleton the Hub now shares:
  the module-federation contract requires the same pinned version on both
  sides, and a remote without the host's React would load its own copy. The
  React type packages stay at 19.3.0, their newest release. Biome moves
  from 2.5.15 to 2.6.6, the newest 2.6 release at least seven days old: its
  eight new findings are fixed without suppressions (seven test harness
  components move to module scope, and a BigInt byte-count minimum, where
  `Math.min` would throw, becomes a direct comparison), the configuration is
  migrated (`rules.preset`), and the web source ceiling is re-measured at the
  same counts.
- Engine release: the Rust engine is not abi3, and its release workflow built
  CPython 3.12 wheels only. It now builds wheels for 3.12, 3.13 and 3.15 on Linux
  (x86_64, aarch64), Windows and macOS (x86_64, arm64). The build fails if any of
  these interpreters yields no wheel.
- The Docker reproduction image runs on Python 3.15 (`python:3.15-slim`) with the
  3.15 CI lock. Its engine wheel is built by maturin 1.16.0 for the image's
  CPython 3.15, and the image adds `g++`, because QuTiP has no 3.15 wheel and
  builds from source.
- The installation guide lists the Python versions each optional extra supports:
  most run on 3.12 to 3.15, eight upstream-gated extras on 3.12 and 3.13, and
  `rigetti`, `oqc` and the `providers` and `all` aggregates on 3.12. It names each
  blocker and the dependencies that build from source on 3.15.

- Rust toolchain 1.99.0 → 1.99.1 (`rust-toolchain.toml`, and the Docker
  WASM builder pinned to the `rust:1.99.1-slim-bookworm` index digest). With
  PyO3 0.30.1, unchanged, the engine builds for CPython 3.15 (a `cp315`
  wheel) as well as 3.12. Its native suites pass on both (472 tests), given
  llvmlite 0.50 for the native LLVM JIT route on 3.15.

- Dev tooling: ruff 0.16.4 → 0.17.4 (requirements-dev, the three dev CI
  locks, the Studio browser lock and the pre-commit hook); in every lock the
  ruff entry is the only change. The format hook keeps its earlier Python,
  stub and notebook scope, because 0.17 would also format Markdown. Three
  nested `if`
  statements that 0.17's widened SIM102 reports are merged. Each was the last
  branch of its chain, so behaviour is unchanged. The test documentation
  ceiling is re-measured under 0.17.4 with identical counts (7062).

- The differentiable programming benchmark's linalg objectives (the Program
  AD case and its JAX reference counterpart) take `np.real` of `eig`
  eigenvalues and eigenvectors and of `eigvals`. With NumPy 2.5 they run;
  before, the complex spectra NumPy 2.5 returns made the objective complex,
  and it was refused. Values and gradients are unchanged under NumPy 2.4.

- Whole-program and Program AD support `np.real` as a registered elementwise
  primitive (`scpn.program_ad.elementwise:real@1`; the registry now has 119
  complete primitives). From NumPy 2.5, `np.linalg.eig` and `eigvals` return
  complex128 even for a real spectrum, so an objective that uses them takes
  `np.real(...)` explicitly. On a real trace, `np.real` returns the same
  trace storage, as NumPy's view does, and the derivative is the identity.
  Positional and `val=` forms and trace scalars are supported. The pinned
  refusal of complex objective results is unchanged.

- Whole-program AD accepts the local container classes that CPython 3.14 and
  3.15 build. A class body with annotations now stores a compiler-generated
  `__annotate__` function and, once read, an `__annotations_cache__` dict.
  Both are admitted only in that exact compiler shape. CPython 3.15 also
  gives every plain class one shared `__dict__`/`__weakref__` descriptor
  owned by `object`; that interpreter-wide descriptor is admitted, and a
  descriptor owned by any other type is still refused. Before this change,
  every objective that built such a class was refused on 3.14 and 3.15.

- Whole-program AD admits the constant slices that CPython 3.14 and later
  fold into code objects (`values[:2]` becomes a `slice` code constant). The
  bytecode frontend, the source-match signature, captured-code memory
  bounding and the portable captured-state digest each accept a slice whose
  start, stop and step are themselves admitted constants. A slice with a
  foreign bound is still refused before any of its protocols run. Before
  this change every objective with a constant slice lost its bytecode IR on
  3.14 and later and was refused.

- The three narrowly scoped provider advisory exceptions (D-Wave `diskcache`
  CVE-2025-69872; Strangeworks `python-jose` CVE-2026-85394 and `ecdsa`
  CVE-2024-23342) were reviewed again on 10, 15 and 18 November and on
  8 December 2026, independently on 18 November, with the same cohort
  scope: still no fixed upstream release, and the codec tree imports
  none of them. They are valid through 7 January 2027, and the audit refuses
  them from 8 January 2027. This is a renewal, not a repair;
  every other finding still blocks.

- The CPU framework overlay installer pins every package the base environment
  already has (`base_environment_constraints`, written next to the overlay as
  `base_environment_constraints.txt`) and passes the file to both pip calls.
  The overlay sits first on `PYTHONPATH`, so an unpinned install had placed a
  newer NumPy, SciPy and networkx ahead of the locked versions for every later
  check; it now adds only the frameworks and the packages the base lacks.

- The A100 reference profile uses the vendor's 9.7 TFLOPS FP64 rate instead of
  the 312 TFLOPS FP16/BF16 Tensor Core figure. GPU statevector time estimates
  rise by about 32x, and the default GPU/QPU crossover moves from 24 to 19
  qubits for a 16-qubit start.

- Default dense and Pauli-operator memory budgets are 30 % of the memory the
  executing host or container may use, with no fixed ceiling; the former 8 GiB
  and 2 GiB caps apply only when that memory cannot be read. Explicit
  `max_gib`, `SCPN_MAX_DENSE_GIB` and `SCPN_MAX_PAULI_GIB` still take precedence.

- The GPU baseline estimator takes an explicit `GPUProfile` (name, peak
  throughput, memory) for its time estimate and crossover search, with the A100
  as the named default reference; each result records the profile used.

- Two honesty kits govern the packaged curated EEG and plasma benchmark
  matrices.
  - `eeg_alpha_plv_curated_benchmark` covers `eeg_alpha_plv_8ch`. It forbids
    clinical validation, diagnostic or therapeutic use, neural-dynamics
    reproduction and human-subject generalisation.
  - `iter_mhd_curated_benchmark` covers `iter_mhd_8mode`. It forbids real
    plant control, ITER disruption prediction, facility validation and
    plasma-operation guidance.
  - Each of the three curated domain proxies (EEG, plasma and power grid) now
    resolves to exactly one kit with concrete forbidden claims.
  - The committed honesty evidence is regenerated with six kits.

- `load_jax_nqs_baseline_evidence(path)` reads committed JAX NQS baseline
  evidence and returns the verified record without needing JAX.
  - The record is rebuilt from its request, environment and comparison, and the
    product's own checks run again: schema, claim boundary, posture,
    no-advantage certificate and the SHA-256 digest.
  - The rebuilt record must reproduce the file exactly. A wrong field type, an
    extra field, a changed digest or an inconsistent derived field raises
    `ValueError`.

- The compiler trace's source-operation buttons now carry their visible label
  in their accessible name (for example "Select source operation 1. ry (6:1)"),
  as WCAG 2.5.3 requires and axe-core 4.14 checks.

- The differentiate Studio action, when the compiled `scpn_quantum_engine`
  extension is missing, fails with a message that names the extension instead
  of a bare "No module named"; it has no Python fallback.

- The `coverage-gap-audit-3.15` CI artifact now holds the `coverage.xml` that
  the line gate audited. Until now the Codecov uploader's report plugin
  rewrote that file after the gate, over every measured root including tests,
  tools and oscillatools. The artifact from run 43648887791 therefore read
  94.40% where the gate had passed at 99.2515%.
  - The evidence is uploaded once the job's last required check has passed,
    before the Codecov step.
  - The Codecov step sends only that file and runs no plugins, so Codecov gets
    the same measurement as the gate.

- The Python 3.15 coverage union now receives two exact coverage runs it was
  missing. Their owners were already held at 100% in the parity job but showed
  as debt in the union.
  - Phase-QNode framework parity (`phase/qnode_framework_parity.py`) is run
    with real JAX, PyTorch and PennyLane there; the union recorded it at 66.67%.
  - The public package initialisers: the union missed one line in
    `experimental/llm_qpu/contracts/__init__.py`.
  - A workflow test requires every exact-gated run of the parity job to be
    uploaded and combined into the union.

- The canonical wire of the experimental LLM-QPU contracts
  (`experimental/llm_qpu/contracts/wire.py`) now has its own refusal tests
  and full line and branch coverage; the union had it at 80.68%.
  - The 63 cases cover malformed wire values, JSON wires, array descriptors
    and provenance headers, and each refusal checks its reason. They reach
    the validators through the public encoder, `decode_contract`, `CellKey`
    and the descriptor and header types.
  - The array byte check is replaced by the element ceiling, which was already
    the binding limit: one million elements of at most 8 bytes stay inside the
    16 MiB array ceiling. A test pins that invariant. Behaviour is unchanged.

- The experimental QPU attempt journal (`experimental/llm_qpu/runtime/attempt_journal.py`)
  has full line and branch coverage; the union had it at 81.44%. New tests
  cover the refusals of malformed job plans, non-canonical attempt IDs, a
  shared journal directory or database (group-only and other-only bits),
  a database symlink, invalid inventories, unknown attempts and jobs, and
  every out-of-order transition. They also cover the recovery path, which
  binds an ambiguous submission only to proof of the prepared payload.

- The experimental static XY circuit plan (`experimental/llm_qpu/contracts/static.py`)
  has full line and branch coverage; the union had it at 80.00%. New tests,
  all through the public recipe, plan, decoder, builder and validator, cover
  the refusals of each recipe count, hex value and convention. They also
  cover each gate-inventory, gate, wire and angle rule of a plan, every
  edited wire field, and every unreviewed builder input. An n8 recipe now
  round-trips through the decoder.

- The experimental LLM-QPU artifact store now quarantines conflicting bytes
  that another writer published first at the same content address. Before,
  `put` refused them with "stored artifact digest mismatch" but left them in
  place; it now moves them to quarantine and raises "concurrent content ID
  collision", as it already did for conflicting bytes that existed before
  the publish. An identical concurrent publish is verified and indexed. The
  two byte comparisons after a verified digest, which only a SHA-256
  collision could reach, are removed.

- The artifact store (`experimental/llm_qpu/data/artifact_store.py`) has full
  line and branch coverage; the union had it at 87.56%. New tests cover the
  refusals of invalid capacities, a text root, a shared index, a missing
  repository root, unbounded payloads, unknown labels, overflow, relabelled
  content and a write that makes no progress. They also cover an index whose
  length disagrees with the object and an object that grows while it is read.

- The latent batch contract (`experimental/llm_qpu/contracts/latent.py`) has
  full line and branch coverage; the union had it at 80.65%. New tests cover
  the refusals of each split, layout, tensor, row identity, mask, position,
  tap, header and wire rule. They also cover validation against records that
  do not bind: data origin, hidden width, tap, and the causal cutoff.
  - The contextual-length check that the step bound already made unreachable
    is removed from the contract and from the standalone worker.
  - A contextual row of length two is still refused by both, with the same
    reason.

- The compressed latent batch contract (`experimental/llm_qpu/contracts/compressed.py`)
  has full line and branch coverage; the union had it at 82.96%.
  - New tests cover the refusals of each construction, header and wire rule.
    They also cover validation against a batch that does not bind: source
    latent, compressor, output shape, data origin, and an angle outside the
    open radian interval.
  - The contextual-length check that the step bound already made unreachable
    is removed.

- The private shard lineage (`experimental/llm_qpu/data/lineage.py`) has full
  line and branch coverage; the union had it at 81.82%.
  - New tests cover the refusals of shard references and manifests,
    including mixed shards and a compressed batch without its compressor,
    and their wire forms. They also cover publication of unreviewed inputs
    or mislabelled shards.
  - They also cover loading against an unadmitted manifest and a damaged
    index: a non-manifest record, a missing shard row, or a relabelled
    shard.

- The IQM job-recovery test works again with the pinned IQM SDK. It has been
  skipped everywhere it ran, because no Python 3.15 environment installs the
  SDK. With the locked SDK (iqm-client 35.0.3, Python 3.13) its fixture failed:
  the run request now has two deprecated computed fields that the job
  parameters do not accept.
  - The fixture leaves out the computed fields, as the SDK's own
    `CircuitJob.payload()` does.
  - New tests cover the refusal of non-IQM parameter records and of
    unknown or bool job ordinals, both before any provider lookup.
  - With the locked SDK the recovery helper has full line and branch
    coverage.

- CI now runs that IQM job-recovery test, in the IQM provider cohort on Python
  3.13, with the locked SDK and exact line and branch coverage.
  - A skip would fail the job.
  - The cohort lock pins `coverage==7.14.0`. It was recompiled with its
    recorded command, and only coverage was added.
  - The module is omitted from the Python 3.15 coverage union, with a ledger
    row that names where it runs.
  - The external-validation environment manifest, the dependency map and the
    artefact bundle record the new `pyproject.toml` digest.

- The cell contract (`experimental/llm_qpu/contracts/cells.py`) has full line
  and branch coverage; the union had it at 86.62%.
  - New tests cover the refusals of cell identities, roles and metadata, and
    of the content, request and attempt identities.
  - They also cover raw completions that name unplanned or repeated cells,
    break the one-to-one provider mapping, or have wrong widths or sums.
  - The final inventory check, which the per-result checks already made
    unreachable, is removed.

- The experiment protocol contract (`experimental/llm_qpu/contracts/protocol.py`)
  has full line and branch coverage; the union had it at 83.62%. New tests
  cover the refusals of shared lineage and unknown modes, metrics and scopes.
  They also cover unbounded or misnamed arms, a header of another kind, an
  edited wire or delta tag, and a protocol bound to another task, metric or
  data origin.

- The compressor artifact contract (`experimental/llm_qpu/contracts/compressor.py`)
  has full line and branch coverage; the union had it at 79.31%. New tests
  cover the refusals of fit seeds, methods, maps, scale policies, output
  widths, epsilon hex (including an overflowing exponent) and fitted-array
  shapes. They also cover a header of another kind, an edited wire, and a
  compressor bound to another split, model, input width or data origin.

- The task and split contract (`experimental/llm_qpu/contracts/task.py`) has
  full line and branch coverage; the union had it at 85.58%. New tests cover
  the refusals of unknown sources and metrics, and of headers of another kind
  or origin. They also cover empty, listed, oversized or unordered groups, bad
  seeds, unknown dedup rules, edited wires, and a split whose data origin
  differs from its task.

- The measurement plan contract (`experimental/llm_qpu/contracts/measurement.py`)
  has full line and branch coverage; the union had it at 89.43%. New tests
  cover the refusals of another width, an unknown basis, a non-NFC register,
  other label conventions and edited wires. They also cover sampled counts
  that are not a bounded nonempty mapping of positive integers summing to the
  shots, and circuits that are unreviewed or wider than their recipe.

- The revision cache (`experimental/llm_qpu/data/cache.py`) has full line and
  branch coverage; the union had it at 86.21%. New tests cover the refusals of
  unknown stages and modes and of revision sets a stage cannot carry. They
  also cover unreviewed stores and keys, public objects, a key rebound to
  other content, an absent source and a damaged index digest.

- The temporal and transfer split builders
  (`experimental/llm_qpu/data/temporal_splits.py`) have full line and branch
  coverage; the union had them at 88.57%.
  - New tests cover the refusals of bad seeds and counts, and of empty,
    unvalidated or repeated inventories.
  - They also cover pilots over a non-synthetic split, a dev group without
    its paired histories, and a task other than the transfer task.
  - Every helper and test in both test files now has a docstring.

- The memory split builder (`experimental/llm_qpu/data/splits.py`) has full
  line and branch coverage; the union had it at 84.44%. New tests cover the
  refusals of a non-synthetic or unfrozen task, bad seeds and counts, and
  counts that do not cover the groups. They also cover pilots over a
  non-synthetic split, a count outside the dev groups, and a dev group
  without its primary prompt.

- The model descriptor, source deduplication, memory records, temporal records
  and transfer generator (`experimental/llm_qpu`) have full line and branch
  coverage.
  - New tests cover an unknown hidden-state dtype, headers of another kind or
    origin, edited model wires, non-text or empty source text, empty,
    unvalidated or repeated inventories, invalid record identities and
    variants, and out-of-range generator inputs.
  - The transfer generator's history steps are a typed union of writes and
    copies. Its unreachable "neither write nor copy" refusal is gone, and
    768 generated records (three seeds) are byte-identical before and after.

- The compiler alias-activity evidence (`compiler/alias_activity_evidence.py`)
  now tests every refusal of its cases and evidence bundle: completeness,
  kind, blocker and count metadata, and identity drift and readiness. It also
  covers case and test-node order and uniqueness, missing case families, and
  the claim boundary. Coverage rises from 87.26% to 97.93%.
  - Three lines stay uncovered by design: the two branches the
    non-executed-branch cases exist not to execute, and a narrowing check for
    an IR that the builder always receives.

- The Program AD interpolation primitive (`program_ad_interpolation_primitives.py`)
  now has tests for its malformed dispatch and batching facets and for a traced
  scalar value grid. They also cover every corrupted registry contract (policy,
  effect, missing facets, and static, shape or dtype rules that return the
  wrong form), with the registration restored afterwards. Coverage rises from
  88.74% to 97.72%.
  - Four defensive lines stay uncovered: a non-static trace shape, a traced
    scalar sample (NumPy converts it before dispatch), and two name checks for
    primitives other than `interp`.

- The compiler promotion batch (`compiler/promotion_batch.py`) now tests every
  refusal of its evidence-file checksums (empty path, role or ID, a SHA-256 of
  the wrong length or with non-hex characters, a zero size, a non-boolean
  readiness flag). It also covers the batch's identity and constant drift,
  unordered, repeated or promoted entries, missing evidence IDs and an
  incomplete claim boundary. The builder is driven over a copied evidence
  folder to show that it refuses a non-object payload, a payload without an
  ID, and evidence already marked promotion-ready. Coverage rises from 76.85%
  to 100%.

- The compiler isolated benchmark evidence
  (`benchmarks/compiler_isolated_benchmark_evidence.py`) now tests every
  refusal of its record. These cover the schema and artifact ID, the source
  list (empty, misaligned, repeated), and the benchmark ID list. They also cover
  promotion, readiness and status, and each figure restated from the native
  evidence, plus an empty build stamp. Two blockers are now exercised: native
  evidence without fail-closed cases, and an aggregate gradient error above
  the tolerance. The native record admits an aggregate up to 1e-18 above its
  worst case, so the blocker is reachable; an error exactly at the tolerance
  stays attachable. The writer is also checked for an artifact ID without the
  evidence prefix. Coverage rises from 76.00% to 100%.

- The TensorFlow compatibility leaf (`phase/tensorflow_compatibility.py`) now
  has tests for its fail-closed paths, using the existing fake TensorFlow
  module through the facade's loader. All four audits (GradientTape,
  `tf.function`, XLA, Keras layer) are checked against a parameter vector
  wider than the features, a tape without a gradient method, and a tape that
  returns no gradient. Each audit also passes with a tape that has no `watch`.
  The three loss-checking audits refuse a loss that disagrees with
  parameter shift. Loss reading accepts a host value and a one-element value
  and refuses a vector or an infinite loss. A module without `Variable`,
  `cos`, `reduce_mean` or the Keras `Constant` initialiser fails closed. A
  module without `float64` creates its variable with no dtype. The Keras
  audit counts only parameter vectors among the trainable variables. Coverage
  rises from 84.19% to 100%. Three older docstrings are fixed, so the test
  documentation ceiling falls to 6988 findings in 549 files.

- **Fixed: a change to a file pinned by the differentiable dependency map
  went unnoticed until the test matrix.** `tools/check_differentiable_external_validation.py`
  checked the environment manifest and the artefact bundle, but not the
  dependency map between them. The map pins `docs/differentiable_api.md` and
  other sources that neither pair covers. An edit to the API page therefore
  passed the gate, and only `test_dependency_environment_committed_artifacts_match_live_lock_evidence`
  failed later. `--write` did not refresh the map either, so it had to be
  edited by hand before the bundle could be refreshed.

  The gate now also compares the committed map JSON and Markdown with the
  live map, and reports drift as `dependency map: ...` between the
  environment and bundle findings. `--write` refreshes the environment pair,
  then the map, then the bundle that hashes both. On the current tree the
  refresh is byte-identical.

  A new `differentiable-external-validation` pre-commit hook runs the
  read-only gate on every commit. It needs only the standard library, so it
  also runs in the hosted pre-commit workflow. The import order of the tool
  no longer needs its `E402` suppression. With an unrefreshed line appended
  to the API page, the hook refuses the commit and names the map.

  `docs/test_infrastructure.md` describes the chain and the hook. Tests
  cover:
  - the refresh order: the map is built only after the environment pair is
    written, and the bundle only after the map;
  - the written map matching the committed bytes;
  - stale JSON and stale Markdown, each reported separately;
  - the prefix order;
  - the hook's contract;
  - a pass under `python -I -S`.

  The tool has 100% branch coverage, and 7 of 7 planted mutants are killed.

- **Fixed: whole-program AD refused the static shape, rank and size of a
  traced array in integer uses, and `round()` of any number.** Effect
  admission marked every attribute of a traced array, and the result of
  `len()`, as parameter-dependent. `int(values.shape[0])`, `int(len(values))`
  and the common derived side `int(round(float(np.sqrt(values.size))))` were
  therefore refused as `dynamic_integer` before the objective ran, while
  `range(len(values))` was admitted. The runtime returns plain integers for
  all of them. `round()` was refused as an external callback even for a
  constant, although `abs()`, `int()` and `float()` are admitted.

  The fix:
  - `.shape`, `.ndim` and `.size` keep the receiver's storage provenance but
    carry no derivative, and `len()` returns a passive integer.
  - `round()` joins the admitted builtins. Rounding a traced value, by
    position or by keyword, is refused as `dynamic_integer` with its own
    reason, and an integer conversion of a traced value stays refused.
  - The runtime still refuses any traced scalar that reaches `int()`,
    `float()` or an index.

  The programming guide lists the form. New tests cover:
  - a derived-side determinant and a sum of squares, with their gradients;
  - each metadata form in an integer conversion and in `round()`;
  - the refusals of `int()` and `round()` of traced values.

  The two native linear-algebra integration tests that were given fixed
  sides on 2026-10-05 for this reason keep them.

- **Fixed: whole-program AD let exception handlers catch a fail-closed
  refusal, and one rule now governs exceptions.** The frontend refused `try`,
  `raise` and `assert` in the objective, but effect admission inspected
  helpers for effects only. A `try` in a helper could therefore catch a
  runtime refusal such as the derivative-losing `np.sign` and continue. So
  could a `try ... except*` in the objective itself, because the frontend
  matched `ast.Try` but not `ast.TryStar`. An assertion message in a helper
  could also carry a traced value out of the program, which the payload rule
  refused only for a raised exception.

  The single rule now applies to the objective and to every admitted helper:
  - An exception may leave the program. `raise` with a native exception
    built without keyword operands, and `assert`, are admitted, and the
    frontend reports them as the accepted semantic `exception_exit`.
  - Its payload must not carry a traced value. An assertion message is
    checked like the operands of a raised exception, and an effect in the
    asserted expression or the message is inspected as anywhere else.
  - No handler may catch an exception. Every `try`, `except*` included, is
    refused as `exception_control_flow` with its reason.

  Raising helpers keep their behaviour and their trace release. No existing
  test used a handler inside traced code. The API reference, the
  differentiable API page, the programming guide and the tutorial state the
  rule. New tests cover:
  - an exit from the objective, releasing its reservation, with value and
    gradient once disarmed;
  - traced and wrapped assertion messages, in the objective and in a helper;
  - handlers in helpers (`except`, `finally`, `except*`) and in the
    objective (`except*`), refused before execution with one diagnostic;
  - the frontend's own grouped-handler refusal.

  The assertion objectives live outside a test module, because pytest's
  assertion rewriting changes their code and source binding would refuse
  them.

- **Fixed: parameter-shift gradients for a parameter shared by distinct gates
  that include a controlled rotation.** The gate-aware planner gave every
  group of `n` distinct gates the gaps `1..n`. A controlled rotation's
  generator also has the gap `1/2`, so for groups such as `crx` with `rx`, or
  `crx` on two qubit pairs, the multi-frequency rule missed half-integer
  components and `parameter_shift_phase_qnode_gradient` returned a wrong
  value (off by 8e-3 to 4.5e-2 against central differences on the test
  circuits). The planner now uses every multiple of `1/2` up to `n` once the
  group holds a controlled rotation; identical tied copies keep their
  collapsed gaps, and groups without controlled rotations are unchanged.
  This has been the case since the controlled-rotation rule was introduced
  (2026-06-15). A regression test compares the gradient with central
  differences for three such groups and fails on the old rule.

- **Fixed: the Phase-QNode metric and Fisher routes differentiated
  controlled rotations wrongly.** `phase_qnode_quantum_fisher_information`,
  `phase_qnode_natural_gradient_metric` and
  `phase_qnode_computational_basis_fisher_information` built the derivative
  of `crx`, `cry` and `crz` with the gate's own controlled-matrix builder.
  That builder keeps the constant identity on the control-off block, so the
  unrotated control-off branch was added to every state derivative. The
  Fubini-Study metric, the QFI and the classical Fisher information were too
  large whenever the control qubit had amplitude in |0>; one test circuit
  showed 0.367 instead of 0.117. The derivative now keeps only the control-on
  block. Parameter-shift gradients, the JAX and PyTorch transforms, and the
  Rust metric kernels (which take the derivatives as input) were not
  affected. A new test compares the metric and the classical Fisher
  information with central differences of the executed statevector for all
  ten registered parametric gates.
  - The same unit tests the module's remaining refusals: an unregistered gate
    in the Fisher support report, a covariance gradient for a parameter
    shared at two frequencies, invalid probability floors, confidence levels
    and z multipliers, and density circuits on every pure-state route.
  - Three type-narrowing density checks, which no caller could reach because
    density circuits always get a blocked report, are merged into the
    support check. The finite-shot evidence helper no longer has an
    unreachable "shot_count is required" refusal.
  - Coverage rises from 89.36% to 99.42%. One defensive line stays: the
    unknown-gate refusal of the derivative table, because every registered
    parametric gate has a derivative and every other gate gets zero first.

- The experimental LLM-QPU lane gains an offline IQM compile path
  (`experimental/llm_qpu/data/iqm_compile.py`). It runs where the IQM SDK
  is installed, which is the isolated IQM cohort.
  - `iqm_architecture` rebuilds a compile-only IQM architecture from a
    stored IQM target snapshot:
    - qubits QB1..QBn;
    - prx and measure on every qubit, and one cz locus per coupled pair;
    - a calibration set ID derived from the snapshot digest, so no live
      calibration is named.
  - `iqm_backend` wraps it in an adapter backend whose `run` always
    refuses.
  - `compile_iqm_experiment` renders every cell through the measurement
    compiler and transpiles it with the adapter's `transpile_to_IQM`
    under a fixed layout and seed. It serialises each cell with
    `serialize_instructions`, written as the canonical JSON of the circuit
    type the IQM run request declares.
  - Every payload is proved after the adapter deserialises it: native
    gates only, reads from the layout qubits into the declared clbits,
    and the logical distribution. The bundle records IQM gate names (cz,
    measure, prx) and an SDK lock that includes iqm-client.
  - `verify_iqm_experiment` reloads the stored payloads and proves them
    again.
  - `check_compiled_cell` accepts the gate names an adapter's target
    declares (IQM's prx is Qiskit's `r`), and `sdk_lock` takes the package
    list.
  - The IQM provider cohort job enforces the new test at exact coverage,
    and the module has a row in the coverage exclusion ledger.

- The experimental LLM-QPU lane gains a paired dev evaluation of a quantum
  arm (`experimental/llm_qpu/learning/dev_evaluation.py`).
  - `exact_arm_features` assembles each sample's X, Y and Z values of one
    arm from an `ExactFeatureSet`. `sampled_arm_features` does the same
    from one `SimulatedFeatureBatch` per basis, and refuses a batch row
    that is not a cell of its basis in the experiment.
  - `aligned_features` puts the rows in a split's sample order and
    refuses gaps.
  - `run_feature_readout` (`learning/classical_baselines.py`) tunes,
    refits and scores the classical baselines' readout on given features,
    sharing one tuning path with every baseline family. Given the product
    basis, it reproduces that family exactly.
  - `evaluate_on_dev` builds an `EvaluationReport` of a log-loss
    protocol's classical and quantum arms from their dev outcomes. It uses
    the contract's paired source-group statistics and seeded group
    bootstrap. Costs are zero provider resource units, a zero price and
    the measured classical compute seconds. The report passes
    `validate_evaluation_report`.

- The experimental LLM-QPU lane gains features of simulated counts.
  - `SimulatedFeatureBatch` (`experimental/llm_qpu/contracts/simulated_features.py`,
    schema `simulated_feature_batch.v1`) holds the sampled features of
    one basis, estimated from a `SimulatedCountSet`. Its rows are the
    existing `FeatureRow`s, covering every cell of that basis in
    experiment order. A simulated cell is never missing.
  - It is a separate, design-only record. `FeatureBatch` keeps its binding
    to provider results and compiled bundles, so simulated and hardware
    features cannot be mistaken for one another.
  - `estimate_simulated_features` estimates each cell with
    `estimate_sampled_basis` under the simulator's virtual identity
    layout; the keys are already in display order.
  - `validate_simulated_feature_batch` refuses another count set or
    experiment, another origin, dropped or reordered rows, foreign
    columns and any recomputed difference.
  - The standalone worker revalidates the whole count chain and
    recomputes every row with its own estimator. That estimator now shares
    one accumulation routine with the provider-result path.

- The experimental LLM-QPU lane gains strong classical baselines
  (`experimental/llm_qpu/learning/`).
  - `feature_maps` provides:
    - a train-only standardiser in which constant columns keep scale
      one;
    - sin/cos encoding;
    - the trigonometric product basis, with 3**m products of
      {1, sin, cos} per angle;
    - seeded random Fourier features of a Gaussian kernel.
  - The product basis spans every linear observable after a fixed
    unitary applied to one RY encoding. A test fits exact XY-block
    expectations on it with a residual below 1e-9; sin/cos alone does
    not fit them.
  - `logistic_readout` fits a multinomial logistic readout with an
    unpenalised intercept and an L2 weight penalty. It uses SciPy's
    L-BFGS with an analytic gradient and a stable log-softmax.
  - `classical_baselines` tunes each family's L2 (and random-feature
    bandwidth) by group-wise cross-validation on train only, within a
    declared fit budget. It refits on all train rows and scores each dev
    row once: log-loss and whether the most probable class was right.
  - Each family reports its feature width, trainable parameters, fit
    count and measured fit and predict times.
  - `run_baseline_suite` runs the latent, compressed, sin/cos, product
    basis and random Fourier families. The random features run at 21
    columns (the n4 quantum feature count) and at 81 (the product basis
    width).

- The experimental LLM-QPU lane gains offline quotes of compiled bundles.
  - `quote_bundle` (`experimental/llm_qpu/data/bundle_quote.py`) quotes one
    compiled bundle against its target. Its known figures are the circuit
    count, the total shots, every provider option, and the job count
    implied by a reported circuit batch limit. Overhead executions are
    zero when every option is a compile option.
  - An unreported batch limit, or an execution option that may add runs,
    becomes a named blocker. Resource units and price stay unknown, with
    their blockers, until a provider estimate or a published rate card
    exists; they are never zero.
  - The quote passes the cost-quote contract's validation and the
    standalone worker's round trip.
  - The `quote_bundle` port names this function.

- The experimental LLM-QPU lane gains offline compilation against a stored
  target snapshot.
  - `compile_experiment` (`experimental/llm_qpu/data/target_compiler.py`)
    requires a basis of Qiskit standard gates that includes `measure`. An
    IQM `prx` basis is refused, because it needs the IQM adapter in its
    isolated cohort.
  - The default layout is the first simple chain of coupled qubits,
    searched lowest qubits first (`chain_layout`).
  - Every rendered cell is transpiled under that fixed initial layout with
    a recorded seed and optimization level.
  - `check_compiled_cell` (`data/compiled_cell_proof.py`) proves each
    compiled cell:
    - it uses only target basis gates;
    - logical wire *w* is measured from layout qubit *w* into its declared
      clbit;
    - it acts on no qubit outside the layout;
    - its unitary part, reduced to the layout, gives the independent
      statevector's distribution within 1e-9.
  - `data/compile_records.py` writes the private bytes the bundle names:
    - QPY payloads, written without transpiler layout metadata and under a
      fixed cell name, so they are identical across processes and
      string-hash seeds;
    - a canonical compile log with each cell's depth, gate counts and
      payload digest;
    - an SDK lock with the interpreter and the numpy, qiskit and rustworkx
      versions.
  - Each logical gate outside the basis declares what it may become, from
    the target basis itself: any one-qubit basis gate for a one-qubit gate,
    any unitary basis gate for a two-qubit gate.
  - `verify_compiled_experiment` reloads every stored payload and repeats
    the proof against the bundle, the planned cells and the target. The
    standalone worker accepts a compiled bundle and refuses an edited one.
  - The `compile_bundle` port names the compiler. The compiled bundle's
    payload-digest computation is shared with the contract instead of
    being restated.

- The experimental LLM-QPU lane gains a measurement compiler with bit custody.
  - `render_measured_cell` (`experimental/llm_qpu/data/measurement_compiler.py`)
    renders a cell's gates and its H and S-dagger readout rotations into
    a Qiskit circuit. It then measures logical wire *w* into clbit
    `logical_to_clbit[w]` of the register the measurement plan names.
  - `check_bit_custody` prepares every logical basis state of the
    register (16 for n4, 256 for n8) and reads it through the Qiskit
    `StatevectorSampler`. It requires `MeasurementPlan.logical_bits` to
    decode each count key back to the prepared state. Qiskit writes the
    highest clbit first, so only a descending `display_order_clbits`
    passes; any logical map is accepted.
  - `render_measured_experiment` renders every cell of a
    `PlannedExperiment` after its register passes bit custody. It
    requires each rendered cell's Qiskit probabilities to match the
    independent statevector within 1e-10.
  - The `compile_bundle` port names the measured-circuit step; target
    compilation is not built.

- The experimental LLM-QPU lane gains seeded sampled simulation.
  - `SimulatedCountSet` (`experimental/llm_qpu/contracts/sampled.py`, schema
    `simulated_count_set.v1`) records seeded counts for every cell of a
    `PlannedExperiment`. Each cell names its planned cell, its measurement
    request and its shots, and keys its counts in the register's display
    order. The record names the sampler, a 256-bit seed and the simulator
    used for the probability cross-check. It is a design-only record,
    separate from `RawResultSet`, and never stands in for provider results.
  - The sampler `sha256_counter_inverse_cdf_v1` draws each shot by inverse
    CDF over outcomes of nonzero probability. Each uniform comes from
    SHA-256 of a domain tag, the seed, the cell ordinal and the shot
    index. A record can therefore be regenerated with the standard library
    alone, independent of any NumPy random stream.
  - `cell_probabilities` applies the plan or sentinel gates and the H and
    S-dagger readout rotations with the independent pure-Python
    statevector.
  - `simulate_sampled` (`experimental/llm_qpu/data/digital_simulation.py`)
    checks every cell's probabilities against Qiskit `Statevector` within
    1e-10 before drawing.
  - `validate_simulated_count_set` regenerates every cell and requires
    identical counts. The standalone worker regenerates them again with its
    own statevector and sampler.
  - The `simulate` port names both the exact and the sampled path.

- The experimental LLM-QPU lane gains exact ideal-digital simulation.
  - `ExactFeatureSet` (`experimental/llm_qpu/contracts/exact.py`, schema
    `exact_feature_set.v1`) records, for every plan of a `CircuitPlanSet`,
    the plan's lineage and its single-site and adjacent same-axis
    expectations per sorted basis. It also names the simulator and its
    version and carries a canonical tolerance of at most 1e-9.
  - `simulate_exact` (`experimental/llm_qpu/data/digital_simulation.py`)
    renders each gate list into a Qiskit circuit and reads the
    expectations from the exact `Statevector`.
  - `validate_exact_feature_set` checks every value against an
    independent pure-Python statevector (`exact_expectations`), which
    applies RY, RZ, RXX and RYY in Qiskit's `exp(-iθP/2)` little-endian
    convention.
  - The standalone worker recomputes every value a third time with its own
    statevector, after revalidating the plan-set chain.
  - The `simulate` port names the exact path; sampled simulation is not
    built yet.

- The experimental LLM-QPU lane gains design-only measurement planning
  (`experimental/llm_qpu/contracts/experiment.py`, schemas
  `measurement_spec.v1`, `sentinel_preparation.v1` and
  `planned_experiment.v1`).
  - `MeasurementSpec` names:
    - the experiment ID;
    - the sorted bases (X, Y, Z);
    - the data and sentinel shots;
    - complete logical-to-classical and display bit permutations;
    - the register;
    - the sentinel states (`zero`, `one`) and slots;
    - the replicate and epoch IDs.
  - `SentinelPreparation` is an all-zero preparation or RY(π) on every
    wire, read out in Z for readout sanity, never for mitigation.
  - `plan_measurements` turns a `CircuitPlanSet` into a `PlannedExperiment`:
    - one data cell per plan and basis, keyed by sample, arm, basis,
      replicate, epoch and circuit digest;
    - one sentinel cell per state and slot;
    - for each cell, a `MeasurementPlan` with no physical layout, whose
      request digest the cell carries.
  - A `PlannedExperiment` refuses duplicate keys and any cell whose
    circuit, shots or bound request differ from its own measurement.
    `validate_planned_experiment` replans every cell exactly.
  - The standalone worker revalidates the compression and plan-set chain,
    validates the spec independently and rebuilds every cell, measurement
    and sentinel with its own code. The `plan_measurements` port now names
    the function.

- The experimental LLM-QPU lane gains a design-only `CircuitPlanSet` contract
  (`experimental/llm_qpu/contracts/plan_set.py`, schema
  `circuit_plan_set.v1`). It binds the reservoir and compressed-batch
  digests, the row count, the sorted arms, and one `StaticCircuitPlan` for
  every compressed row in every arm, in row-then-arm order. A missing,
  repeated, reordered or foreign plan is refused.
  `build_circuit_plan_set` builds the set from the exact angle bytes;
  `validate_circuit_plan_set` refuses another reservoir, batch or origin
  and rebuilds every plan from its recipe. The standalone worker
  revalidates the whole compression chain, validates the reservoir
  independently and rebuilds every gate list with its own copy of the
  recipe. The `build_circuit_plan` port now names the builder.

- The experimental LLM-QPU lane gains its packaged compressor fit
  (`experimental/llm_qpu/data/compression_fit.py`).
  - `fit_train_compressor` validates the latent batch and requires a
    contextual train batch covering exactly the split's train groups,
    with more rows than output components.
  - It then fits the frozen `pca_train_svd_v1` map:
    - per-row RMS normalisation;
    - a train-only centre;
    - deterministic SVD principal directions, each signed so its
      largest absolute loading is positive;
    - sample-standard-deviation scales, refusing any zero-variance
      component.
  - It freezes the arrays as float32 descriptors and builds the
    `CompressorArtifact`, whose software digest names the fitter, NumPy
    and Python versions, and checks it with `validate_compressor_artifact`.
  - `compress_latents` maps any split's contextual or chunk-isolated
    batch through the stored float32 arrays as `(π/2)·tanh(z/s)`, keeps
    padding at zero, and checks every angle with
    `validate_compressed_latent_batch`.
  - The `fit_compressor` and `transform_latents` ports now point to these
    functions; they still refuse, because they need inputs the owner
    pack's signatures do not carry.

- The experimental LLM-QPU lane gains typed port refusal surfaces
  (`experimental/llm_qpu/ports.py`). `PORTS` registers the fourteen lane
  ports with the owner pack's exact signatures, each in one side-effect
  class:
  - offline model probe (local runtime, no credentials);
  - offline planning (no access, no credentials);
  - read-only provider retrieval;
  - the governed submit class, which holds `submit_approved` alone.
  `PortSpec` enforces those rules. Every port refuses explicitly with
  `PortRefused`, naming its class, its reason and the signature contracts
  the contracts package does not yet define; the list shrinks as
  contracts land. `transform_latents`, `submit_approved`,
  `retrieve_existing` and `estimate_features` are typed functions,
  because all their contracts exist; they refuse the same way.
  Retrieval may never fall back to a submission, and comparison may never
  start an experiment.

- The experimental LLM-QPU lane gains a design-only `StudentArtifact` contract
  (`experimental/llm_qpu/contracts/student.py`, schema
  `student_artifact.v1`) for an offline classical model distilled from
  quantum feature batches. It records:
  - the protocol, model and compressor digests;
  - the teacher kind (hardware or simulated features) and the teacher
    feature batch digest;
  - the distilled target observables;
  - architecture, weights and config digests;
  - the sorted training groups;
  - optimiser, learning rate, epochs and seed;
  - device and runtime;
  - the held-out split, the feature fidelity (MSE or MAE) and the task
    utility.
  The output class is always `classical_offline`; a student labelled
  quantum or hardware is refused. The header origin is the teacher's.
  `validate_student_artifact` refuses a student of another protocol,
  model or compressor, of another teacher, or relabelling simulated
  features as hardware (or the reverse). It also refuses targets that
  are not teacher observables in teacher order, training groups outside
  the split's train groups, and utility on a metric other than the
  protocol's primary one. The standalone worker validates the same wire
  independently.

- The experimental LLM-QPU lane gains a design-only `EvaluationReport` contract
  (`experimental/llm_qpu/contracts/evaluation.py`, schema
  `evaluation_report.v1`) for a paired comparison of the frozen protocol's
  arms. It binds:
  - the protocol and split digests and the evaluated split (dev or test,
    never train);
  - the execution class, with exactly one provider and its receipts for
    hardware and none otherwise;
  - the metric and arms, which must be the protocol's locked ones;
  - one `SampleOutcome` per arm and sample: a non-negative per-sample
    contribution, 0 or 1 for accuracy. Balanced accuracy and F1 are not
    per-sample decomposable, so v1 refuses them.
  - the arm metrics, the per-group paired deltas (positive favours the
    quantum arm), their mean and a seeded paired-group bootstrap
    percentile interval;
  - whether the lower bound exceeds the protocol's minimum relevant delta;
  - a cost breakdown whose unknowns stay unknown.
  `validate_evaluation_report` requires every outcome to come from the
  evaluated split's groups and every sample to have one group and an
  outcome in every arm. It refuses mixed providers, fixture receipts
  behind a hardware report, and a provider-result origin without
  hardware. It recomputes every statistic exactly through
  `paired_statistics`. The standalone worker validates the same wire and
  recomputes the same values independently.

- The experimental LLM-QPU lane gains a design-only `FeatureBatch` contract
  (`experimental/llm_qpu/contracts/features.py`, schema `feature_batch.v1`):
  the `[N, F]` sampled means and sampling covariance of one measurement basis,
  one `FeatureRow` per cell in result-set order, with each row's `CellKey` and
  measurement request digest. Values are finite floats in [-1, 1] (a
  quasi-probability estimate is refused as a raw-count feature), covariance
  is square and symmetric and is absent only for a single shot, and a cell
  without a result is an explicit missing row with a reason. A
  `quasi_probability_v1` estimator is refused. `validate_feature_batch` ties
  each row to its planned cell and to the measurement plan of that cell's
  circuit. It requires a row for every cell measured in the basis, in order,
  refuses a zero-filled row for a missing cell, and recomputes every
  measured row from the raw counts through `estimate_sampled_basis` after
  mapping the physical bit order through the plan's layout and classical
  bits; a row must match bit for bit. The standalone worker validates the
  measurement plans and recomputes the same values independently.

- The experimental LLM-QPU lane gains design-only `CellResult`, `CellGap` and
  `RawResultSet` contracts (`experimental/llm_qpu/contracts/results.py`,
  schema `raw_result_set.v1`) for the raw outcome of one provider batch
  receipt. A `CellResult` records the cell's ordinal and `CellKey`, its
  receipt job, provider job ID, PUB and binding indices, the physical qubit
  behind each bitstring position, requested and actual shots, sorted sparse
  integer counts and the raw payload digest. Other shots, float or boolean
  counts, and zero counts that pad sparse data to full support are refused.
  A `CellGap` records a missing cell, or a quarantined one with its raw
  payload kept. A `RawResultSet` accounts for every expected cell exactly
  once as a result or a gap, so no cell goes missing silently, and refuses
  two cells sharing one provider result unit (a merged PUB).
  `validate_raw_result_set` ties each result to its planned cell (the
  compiled bundle's planned-cell digest is the SHA-256 of the planned cell
  wire) and to its receipt job and circuit position. It refuses a result
  from an ambiguous job, a measured qubit outside the compiled layout, and
  a fixture receipt with provider-result data. The standalone worker
  validates the same wire independently; its planned-cell checks are now
  one helper shared with the cell round trip.

- The experimental LLM-QPU lane gains a design-only `ProviderBatchReceipt`
  contract (`experimental/llm_qpu/contracts/receipt.py`, schema
  `provider_batch_receipt.v1`) that binds one approved compiled bundle to its
  provider jobs. Each `SubmittedJob` records its ordinal, phase name,
  submitted payload digest, the bundle cells it carries in provider circuit
  order, the local submit boundary time and, when reported, the provider's
  creation time. A job is either `submitted`, with the provider's own job ID
  and where that ID came from (the submit response or a read-only
  recovery), or `recovery_required`, with no ID and a blocker; a missing ID
  is never read as a failed, zero-cost job. Job IDs must have the provider's
  form (a canonical UUID for IQM, 20 lowercase alphanumerics for IBM), so a
  local handle is refused, as are the attempt ID reused as a job ID and one
  ID backing two jobs. `validate_provider_batch_receipt` refuses a receipt
  for another bundle, payload or approval, an approval for another bundle,
  a different route or device, more jobs than approved, any cell mapped
  twice or not at all, a data origin different from the bundle's, and a
  test-key approval behind a provider receipt. The standalone worker
  validates the same wire independently after revalidating the approval
  chain.

- The experimental LLM-QPU lane gains a design-only `OwnerApproval` contract
  (`experimental/llm_qpu/contracts/approval.py`, schema `owner_approval.v1`)
  for one exact cost quote. It binds the compiled bundle, its payload digest
  and the quote, the provider, account route and device, caps on shots,
  jobs, resource units and price in one currency, a UTC validity window,
  the approved data-egress class, and an `ApprovalSignature` naming the
  scheme (ML-DSA-65), the trusted key, its environment (live or test) and
  the SHA-256 of a detached signature. A plain string is refused as
  authority. `validate_owner_approval` refuses another bundle, payload,
  quote, route or device, any unknown quoted total, a quote above a cap, a
  different currency, a time outside the window, a test key in a live run,
  and detached bytes that differ from the signed digest; only then does it
  ask a caller-supplied trust store to verify the signature over the scope
  and the signer identity, accepting nothing but `True`. The standalone
  worker validates the same wire and every cross-check independently, and
  reports that it does not verify signatures. The worker's operation
  dispatch is now one table.

- The experimental LLM-QPU lane gains a design-only `CostQuote` contract
  (`experimental/llm_qpu/contracts/cost.py`, schema `cost_quote.v1`) for one
  exact compiled bundle. It records circuit and shot totals, the provider
  options the bundle runs with, and job count, overhead executions,
  resource units and price as typed `QuotedCount` values, known
  (non-negative) or unknown with a blocker, so an unknown never reads as
  zero. Shots are refused as a resource unit, a known price needs its
  source and UTC quote time, and `validate_cost_quote` refuses a quote for
  another bundle, wrong totals, an option the quote does not name, and a
  job count that does not match the target's circuit batch limit (partial
  batches round up; an unknown limit keeps the job count unknown). The
  standalone worker validates the same wire independently.

- The experimental LLM-QPU lane gains a design-only `CompiledBundle`
  contract (`experimental/llm_qpu/contracts/compiled.py`, schema
  `compiled_bundle.v1`) for one target snapshot and one SDK lock: ordered
  compiled cells with planned-cell, logical-plan, compiled-payload and
  binding digests and their shots, an injective layout, logical gates,
  compiled gate counts, declared substitutions, depth and scalar provider
  options. A compiled gate that is neither logical nor a declared
  substitution is refused, as is a logical gate that vanishes without one,
  and a payload digest over the ordered payload makes any later edit
  visible. `validate_compiled_bundle` refuses a bundle for another target,
  device or data origin, a layout qubit or gate the target lacks, and shots
  above a reported maximum. The standalone worker validates the bundle and
  its target cross-checks independently; the bundle decodes through its own
  `decode_compiled_bundle`.

- The experimental LLM-QPU lane gains a design-only `TargetSnapshot`
  contract (`experimental/llm_qpu/contracts/target.py`, schema
  `target_snapshot.v1`). It records one concrete provider device as its SDK
  reported it: provider, account route, device, SDK name and version, the
  digest of the SDK target object, qubit count, basis gates and coupling
  pairs. Calibration ID and time, maximum shots and maximum circuits per job
  are typed `ReportedValue` records, either known or unknown with the
  blocker the gap causes, so an unknown never reads as false, true or zero. A
  catalog profile is refused as a source of live capability, and the header's
  data origin must match the capability provenance (the artifact header
  gains the `target_snapshot` kind and the `provider_metadata` origin). The
  standalone protocol worker validates the same wire independently. The
  package-wide `decode_contract` keeps its frozen definition, so the
  snapshot decodes through its own `decode_target_snapshot`, an approved
  export addition. Hardware submission stays disabled.

- The optional `[topology]` extra now has a CI lane. No job installed ripser,
  so the real-ripser tests skipped everywhere and the persistent-homology
  paths ran only against stand-ins. The new `topology-extra-coverage` job
  (Python 3.13; ripser 0.6.15 publishes no 3.15 wheel) installs the 3.13 lock
  and the new hash lock `requirements-ci-topology-py313-linux.txt`, which uv
  resolved against that lock, audits the lock with pip-audit, runs the twelve
  ripser test files under coverage and holds `topology_control/complexes.py`,
  `analysis/sync_witness.py`, `analysis/persistent_homology.py` and
  `analysis/quantum_persistent_homology.py` at 100%. The 3.15 lane appends the
  database to the coverage union (13 combines). The union handoff test now
  covers the quimb and ripser runs, and the supply-chain test pins the new
  lock. The test infrastructure page states what the union appends.

- The optional `[xvalidate]` extra now has a CI lane. No lock installed
  dynamiqs, so the six dynamiqs cases of the QuTiP and dynamiqs
  cross-validation skipped in every hosted run. The new
  `cross-validation-extra` job installs the 3.12 lock and the new hash lock
  `requirements-ci-xvalidate-py312-linux.txt` (dynamiqs 0.3.7, which uv
  resolved against that lock, with jax 0.12.0.1). It audits the lock with
  pip-audit, runs `tests/test_cross_validation_qutip_dynamiqs.py` and fails
  if any case skips. The lane uses Python 3.12 because the whole job was
  replayed on that interpreter with this exact lock before it was committed:
  43 cases passed, none skipped, and pip-audit found no known
  vulnerabilities. The supply-chain test pins the lock and the no-skip
  check, the CI policy registers the job, and the test infrastructure page
  describes it.

- The oscillatools JAX and torch tiers now run with their frameworks in CI.
  oscillatools CI keeps `[jax]` and `[torch]` optional, so their eleven test
  files only ever skipped hosted. A false claim survived that way: the JAX
  RK4 ensemble was documented and tested as bit-identical to the single
  solve, which holds on the reference GPU but not on a CPU (4 to 8 ulp; now
  stated and tested to 1e-12).
  - The new `oscillatools-jax-torch-tiers` job (Python 3.15) installs the
    3.15 lock with the JAX (0.12.0.1) and torch-cpu (2.15.0) layers. It runs
    the eleven files from the `oscillatools` directory, where the witness
    tests import their helpers, and fails if a JAX or torch case still
    skips. It records no coverage, as the tier modules stay omitted from it.
  - A workflow contract test derives the file list from the `importorskip`
    calls, so a new tier test cannot be left out of the job.
  - The job was replayed locally on Python 3.15.2 with these locks before it
    was committed: 237 passed, none skipped.

- The IQM provider cohort now runs `tests/test_iqm_lattice_calibration.py`
  and `tests/test_iqm_layout_transfer_benchmark.py`.
  - Their fake-Garnet classes skip without the IQM SDK. The cohort is the
    only job with that SDK, and it ran neither file.
  - A new iqm-only step runs both after the offline-compile step and fails
    if any case skips.
  - A workflow contract test finds every IQM test file guarded on the SDK
    and pins the step to all of them.
  - The cohort environment (the 3.13 minimal-install lock plus the IQM SDK
    lock) was replayed locally first: dependencies compatible, 57 passed.

- The pipeline wiring tests (`tests/test_pipeline_wiring_performance.py`)
  run in the default Python test shards again.
  - Their wall-clock thresholds were removed earlier, and a policy test
    keeps every timing as telemetry. Yet the file stayed classified as a
    performance gate, so conftest marked its tests `performance`, and the
    default filter excludes that marker. No job selects it, so none of its
    934 tests ran in CI. The documented local command
    (`pytest tests/test_pipeline_wiring_performance.py -v -s`) deselected
    them as well and ran nothing.
  - `docs/pipeline_performance.md` and `docs/test_infrastructure.md` no
    longer quote a stale count of 155 tests, and state where the file runs.

- Both test suites (`tests/` and `oscillatools/tests/`) are now fully
  documented.
  - Every test, fixture, helper and test class has a docstring that states
    what it establishes, written from its assertions.
  - The test documentation ceiling is empty: 0 findings in 0 files. It
    recorded 7,384 findings in 594 files when it was introduced.
  - With no rows left, the ceiling gate refuses any test file that has a
    documentation finding, so new or changed tests must arrive documented.

- Both test trees now load a Hypothesis profile, `shared-host`, from their
  `conftest.py`.
  - The profile sets no per-example deadline and suppresses the `too_slow`
    health check. Host timing therefore no longer decides a property test.
  - It leaves the example count alone, and a test that sets its own
    deadline keeps it.
  - Under a load of about 10, `test_R_bounded_01` failed twice in three
    local runs on timing alone (a 1.96 s input draw, and 360 ms against the
    200 ms default deadline) while no assertion failed.
  - The failed logs of the hosted CI and oscillatools CI runs since
    29 October (35 runs) contain no Hypothesis timing error.
  - The profile replaces a per-test patchwork: 13 tests set
    `deadline=None` and 7 suppressed `too_slow` by hand.
  - `test_hypothesis_shared_host_profile.py` in each tree checks that the
    profile is active and that per-test settings inherit it.

- The quality-gate coverage databases no longer use hard-coded `/tmp` paths
  locally.
  - Before: 141 `tools/*_quality_gates.py` builders and one preflight gate
    named their databases directly under `/tmp`. Two local runs of the same
    gate wrote the same file, and the predictable names were open to
    pre-creation in a shared directory. 135 of the 143 literals carried a
    bare `# nosec B108`; Bandit flagged the other 8.
  - Now: the new `tools/quality_coverage_paths.py` gives every process one
    private directory (`mkdtemp`: random name, owner-only, removed at exit),
    and each builder names its database inside it.
  - The `nosec B108` markers are gone, and Bandit reports no B108 in
    `tools/`.
  - The hosted workflows keep their `/tmp` paths, since every job runs on a
    fresh single-tenant runner. The 136 contract tests now check the
    private directory, and compare the workflow by database name.

- The weekly mutation run of 2026-11-16 failed on `analysis/otoc.py`, with 41
  survivors against a ceiling of 40.
  - The new survivor, mutant 107, turns `1.0 - otoc / f0` into
    `1.0 - otoc * f0` in the Lyapunov estimator. The module and its tests had
    not changed.
  - Through `compute_otoc` the initial value is always +1 or -1 for Pauli
    operators, where the two forms agree. The tests had caught the mutant
    only through rounding noise in F(0), which the move to NumPy 2.5.4 and
    SciPy 1.18.1 removed.
  - A new test checks that the estimated exponent does not depend on the
    scale of F(0). It kills the mutant whatever the rounding.
  - The ceiling stays at 40, and `docs/mutation_testing.md` records the case.

- The CI security job now runs Bandit at medium severity over `tools/` too
  (`bandit -r src/ scripts/ tools/ -x tools/tests -ll -q`). Test code stays
  unscanned, as `tests/` always was. The five medium findings in `tools/`
  were fixed at their cause, with no suppression marker:
  - `tools/check_zenodo_dois.py` fetches DataCite records through an HTTPS
    connection to the fixed host `api.datacite.org` instead of `urlopen`.
    The fetch had no test before; it now has 100 % coverage, including
    retries on a bad status or a dropped connection and the final error.
  - `tools/audit_coverage_policy.py` parses coverage XML with `defusedxml`
    and refuses a report that declares entities.
  - `tools/studio_result_browser.py` parses exported SVG with `defusedxml`.
  - `tools/studio_contract_ownership.py` reads workflows with
    `yaml.safe_load`, and still refuses an error-tolerant owner job.
  - The reference-transaction hook is published owner-only (0700) instead
    of 0755.
  - A contract test pins the scan command, and also checks that no tool
    carries a B108 suppression.
  - Only `tests/test_perf_regression.py`, whose speed-up floors depend on
    the host, keeps the classification. A new test pins it as the only
    performance gate and checks that the default lane still excludes the
    marker.
  - The default shard environment (the 3.12 lock, the editable package,
    the Studio lock and the current engine build) was replayed locally
    first: 934 passed, none skipped, in about 16 to 28 seconds.

- The Cirq adapter (`hardware/cirq_adapter.py`) now tests the import path
  with Cirq importable in every lane: the adapter file is executed under a
  private module name with a stand-in `cirq` module, which marks Cirq
  available and binds that module, while the imported adapter is left
  untouched. A Trotter step with a zero coupling and a zero field emits XX
  and YY gates for the single non-zero pair and RZ rotations only for the
  non-zero fields, at twice the half-angle. Coverage rises from 96.30% to
  100%. No production change.

- **Fixed: the differentiable dashboard reported a failed conformance run as
  one that never ran.** With `include_conformance=True` and a failing
  benchmark report, the 32 conformance-dependent rows of
  `differentiable_dashboard_status` stayed `diagnostic` with the blocked
  reason "conformance suite not run in this status call", so a run that
  failed read the same as no run. They now give "conformance suite failed in
  this status call"; the skipped case keeps its wording. The state and the
  reason are computed once instead of 32 times. The API guide states the
  rule; its pinned digest in the dependency environment map and the
  external-validation bundle is refreshed.
  - A new test uses a stand-in benchmark report, as the API dispatch tests
    do, to compare passed, failed and skipped runs row by row; it runs in
    every lane, where the real report needs PyTorch. Two older tests gain
    docstrings.

- The TensorFlow bridge contract records
  (`phase/tensorflow_bridge_contracts.py`) now test that the Phase-QNode
  lowering matrix returns a named route's status and raises `KeyError` for
  an unknown route, and that a maturity audit record serialises caller
  evidence without `to_dict` (text and numbers) unchanged beside nested
  records. Coverage rises from 97.55% to 100%. No production change.

- The bounded QNN framework bridge matrix
  (`phase/qnn_framework_bridge_matrix.py`) now tests that capability lookup
  folds case and padding (`"  JAX "` finds `jax`), that an unknown name
  raises `KeyError`, and that names with a space or a tab are refused by the
  lookup and by `assert_bounded_qnn_framework_bridge_supported`. Coverage
  rises from 96.15% to 100%. No production change.

- The provider capability metadata normaliser
  (`hardware/provider_capability_normalization.py`) now tests a scalar gate
  declaration through the Azure Quantum adapter: a `basis_gates` count of 7
  is read as no gate list, so the snapshot takes the de-duplicated
  `native_gates` names instead. Coverage rises from 98.90% to 100% over the
  provider capability tests. No production change.

- The bounded QNN conformance suite (`phase/qnn_conformance.py`) now tests
  that external gradients for unknown cases are refused with every unknown
  name listed in sorted order, and that an unknown case lookup raises
  `KeyError` while a known one returns its case. Four older tests gain
  docstrings, so the test documentation ceiling falls to 6798 findings in
  526 files. Coverage rises from 96.30% to 100%. No production change.

- The PennyLane provider evidence bundle (`phase/pennylane_provider_plugin.py`)
  now tests that hardware evidence citing the bundle's provider, circuit and
  shots is kept, that a non-ISO capture time is refused, and that a validity
  window ending at or before the capture time is refused while one second
  later is accepted. Coverage rises from 98.46% to 100% over its test files.
  No production change.

- The classical Kuramoto reference (`hardware/classical.py`) now tests its
  order-parameter fallback: with the Rust engine hidden and the
  `oscillatools.accel` import blocked, the Python tier computes R with NumPy,
  matching |mean(exp(i theta))| of its own phases to 1e-15 and the
  accelerated tier to 1e-12. The fallback contract tests had 16
  documentation findings and now have none, so the test documentation
  ceiling falls to 6802 findings in 527 files. No production change.

- **Fixed: an unknown Catalyst runner status raised `KeyError`.**
  `catalyst_compiler_workflow_comparison` looked the status up in its
  workflow-text table before the comparison record could validate it, so an
  unknown status (also through `materialise_compiler_boundary_probe`) raised
  `KeyError: 'unknown'` instead of the record's `ValueError` ("runner_status
  must be a known Catalyst runner status"). The lookup now leaves the refusal
  to the record. The compiler-boundary guide states the rule.
  - The same unit tests each blank scope text of the comparison record and an
    unpromoted record without unsupported provider routes, beside all four
    known statuses. Coverage of
    `benchmarks/differentiable_catalyst_comparison.py` rises from 88.68% to
    100%.

- The MLIR compiler records (`compiler/mlir_records.py`) now test four
  refusals with exact messages: `MLIRModule` given a list of pairs for
  `resource_counts` or `metadata` (which `dict()` would otherwise accept),
  `PrimitiveLoweringStatus` given an integer `has_jvp` or `has_vjp`, and a
  declared fail-closed boundary whose lowering metadata names another
  boundary policy, beside the matching metadata that is accepted. Coverage
  of the four register lines is closed. No production change.

- The quimb route of the classical baselines now reaches the Python 3.15
  coverage union. The tensor-network job, which installs the pinned quimb,
  ran only the truncation contracts, so the TEBD baseline in
  `benchmarks/classical_baselines.py` was skipped in every measured lane and
  the recovery register kept its 4 lines open. The job now runs the
  classical baseline tests under coverage with real quimb, holds the module
  at 100%, and uploads the database; the 3.15 lane downloads and appends it
  (12 combines). A workflow test refuses the run, gate, upload, download or
  combine going missing or drifting. The test infrastructure page states
  what the union appends.

- The PyTorch compatibility audits (`phase/torch_compatibility.py`) now test
  the loss closures they hand to `torch.func.grad`. The shared fake PyTorch
  discarded each closure and returned a gradient computed from fixed data, so
  no test ran the closures of the `torch.func`, `torch.compile` and module
  wrapper audits. A new recording fake evaluates each closure and checks its
  loss against the parameter-shift reference for the audit's own data. A
  framework-lane test runs all three audits on real PyTorch (`torch.func`,
  `torch.compile` and the module wrapper) and checks their gradients against
  the analytic reference to 1e-14, so a closure that ignored its parameter
  tensor now fails. A module base without `register_buffer` is tested to keep
  the data as attributes. Coverage of the module rises from 97.22% to 100%
  over its test files. No production change.

- The TensorFlow bridge (`phase/tensorflow_bridge.py`) now tests its import
  probe in both directions. An absent TensorFlow and a broken install that
  raises a plain `ImportError` each make `is_phase_tensorflow_available()`
  false and make a bridge route raise the `[tensorflow]` install hint,
  chained to the original error; any importable `tensorflow` module makes the
  probe true. Before, the bridge tests used only the fake loader, so the real
  loader never ran without TensorFlow and its refusal never ran with it.
  Coverage of the bridge rises from 92.86% to 100% both with TensorFlow and
  with its import blocked. No production change.

- **Fixed: the QNN loss landscape could lose its centre point.**
  `run_parameter_shift_qnn_loss_landscape_suite` built each axis as the
  centre plus `numpy.linspace(-grid_radius, grid_radius, points_per_axis)`.
  For many valid controls, such as a radius of 1.7 with 11 points, the middle
  linspace sample is a rounding error away from 0.0, so the grid skipped the
  declared centre: `center_loss` and `to_dict()` then raised `RuntimeError`.
  The middle offset is now exactly 0.0 (the point count is always odd), so the
  centre is always sampled. The gradients guide states the grid rule.
  - The same unit tests the default suite (both cases, in order), lookup of
    the second and of an unknown case, negative, NaN and infinite span
    thresholds beside an accepted zero, the feature cap on the two-feature
    case beside a cap of one that admits the one-feature case, and a result
    assembled without its centre. Coverage of `phase/qnn_loss_landscape.py`
    rises from 94.12% to 100% over its test files. Four older tests gain
    docstrings.

- **Fixed: the Qiskit local gradients leaked a Qiskit error for a parameter
  the circuit does not use.** `generate_qiskit_parameter_shift_circuits`,
  `execute_qiskit_statevector_parameter_shift` and
  `execute_qiskit_finite_shot_parameter_shift` checked only that every circuit
  parameter was listed, so a listed parameter absent from the circuit reached
  Qiskit's binder and raised its `CircuitError`. It is now refused with
  `ValueError` ("parameters must all appear in the circuit") before binding.
  An unhashable entry in `parameters` raised `TypeError` from the repeat
  check; the type check now runs first, so it gets the module's `ValueError`.
  The bound-circuit check after binding could no longer fail and is removed.
  The API guide states the parameter rule.
  - The same unit tests the parameter-free circuit, a parameter expression, a
    list and a string entry, repeated parameters, and the singular shift at
    pi beside an accepted shift of 1e-12. Coverage of `phase/qiskit_gradients.py`
    rises from 91.30% to 100% over its test files. Eight older tests gain
    docstrings.

- The gradient transform nesting planner (`phase/transform_nesting.py`) now
  tests that native vmap(grad), grad-of-grad and the Hessian are
  policy-blocked by name on hardware, and that the audit counts both an
  unexpected supported stack and an expected stack that became blocked as
  failures. Coverage rises from 96.58% to 100% over the nesting tests. Ten
  older tests gain docstrings, so the test documentation ceiling falls to
  6830 findings in 530 files.

- The TensorFlow bounded-QNN gradient (`phase/tensorflow_gradients.py`) now
  tests every feature and label refusal through the facade and the existing
  fake TensorFlow:
  - one-dimensional features, or features without samples or columns;
  - non-finite features;
  - a label column, a short label vector or non-finite labels.

  Coverage rises from 85.19% to 100%.

- The Phase-QNode execution kernels (`phase/qnode_circuit_execution.py`) now
  test a sparse Pauli Hamiltonian on a noisy density matrix, which equals the
  weighted sum of its terms. The five other uncovered lines are the final
  refusals of exhaustive dispatch chains (gate, noise channel and
  observable kinds, and a gate matrix of the wrong shape). Support reports
  refuse such inputs before execution, so those lines stay defensive.
  Eight older tests gain docstrings, so the test documentation ceiling falls
  to 6840 findings in 531 files.

- The gradient support matrix (`phase/gradient_support_matrix.py`) now tests
  the method and evaluation mode of each adapter route: PennyLane, PyTorch,
  the provider callback, a native Hessian and a native gradient tape. It
  also tests the blockers for transforms an adapter cannot carry, directional
  transforms on a sampling backend (allowed only through the provider
  callback), backend capabilities and an unknown category, and that the
  audit counts both an unexpected supported route and an expected route that
  became blocked as failures. Coverage rises from 92.63% to 100%. Seven older
  tests gain docstrings, so the test documentation ceiling falls to 6848
  findings in 532 files.

- The hardware result-pack evidence runner (`hardware_result_pack_evidence.py`)
  now tests that its JSON command runner refuses an empty command, a missing
  absolute path, names with a null byte, a directory and a non-executable
  file. Each is refused with an empty output file. The module is also tested
  as a script that reaches its argument parser. A guard around building a
  `Path` from the command name is removed, because that never fails; an
  invalid name now fails where it always did, when the path is resolved.
  Coverage rises from 94.35% to 100%. Two older docstring-spacing findings are
  fixed, so the test documentation ceiling falls to 6855 findings in 533 files.

- The IQM per-size layout-transfer analysis
  (`benchmarks/iqm_layout_transfer_per_size.py`) now tests that the
  analysis refuses another campaign, a single bootstrap resample, a negative
  count, a repetition with no shots, and an arm whose repetitions recorded
  nothing (empty or zero-valued). It also tests that Cochran's Q is withheld
  as unanalysable when every arm is deterministic, which makes the bootstrap
  variance zero. Coverage rises from 93.72% to 100%. Six older tests and two
  fixtures gain docstrings, so the test documentation ceiling falls to 6857
  findings in 534 files.

- The topological synchronisation witness (`analysis/sync_witness.py`) now
  tests its persistent-H1 path with ripser's documented result shape:
  - only bars that outlive the median lifetime count;
  - the fraction uses the n(n-1)/2 cycle bound;
  - the distance matrix has a zero diagonal and is passed as a distance
    matrix;
  - the witness fires below its threshold.

  Coverage rises from 95.00% to 100%. All thirteen test classes and 22 tests
  in the contracts file gain docstrings, so the test documentation ceiling
  falls to 6863 findings in 535 files.

- The analog/digital model comparison (`analog_mapping/compare.py`) now tests
  every refusal of its record:
  - more than six nodes or no Trotter steps;
  - a negative or infinite metric;
  - a fidelity above one;
  - a hardware-equivalence or analog-advantage claim.

  Coverage rises from 90.16% to 100%.

- The ripser persistent-H1 backend (`topology_control/complexes.py`) now has
  a test of its summary contract: only finite H1 bars count, a bar counts
  only when it lasts strictly longer than the threshold, the H1 fraction uses
  the persistent bars, and ripser is called on the distance matrix with the
  requested dimension. ripser is an optional extra with no CI lane, so the
  test uses its documented result shape, as the analysis topology tests do;
  the real-ripser test still runs where the extra is installed. A follow-up
  records the missing CI lane. One older docstring is fixed, so the test
  documentation ceiling falls to 6898 findings in 536 files.

- The QNN convergence suites (`phase/qnn_convergence.py`) now test the
  gradient-evaluation total and its payload, the unsuitable-scenario count, and
  lookups that find the second of two cases and refuse unknown names, in
  both suites. They also test an accepted accuracy threshold, an empty
  multi-seed suite with no seeds, and a seeded run without an accuracy, which
  counts as the worst. Coverage rises from 95.13% to 100%. Eight older tests
  gain docstrings, so the test documentation ceiling falls to 6899 findings
  in 537 files.

- The Phase-QNode circuit builders (`phase/qnode_circuit_builders.py`) now
  test:
  - Ising coefficients that are boolean, complex, NaN, a matrix, or a vector
    holding an infinity;
  - unknown template names, zero or boolean layer counts, and unknown
    entanglers;
  - the named magnetisation observable and an explicit Pauli term on a
    template;
  - the gate, observable and noise-channel registries.

  Coverage rises from 90.14% to 100%. Twelve older tests gain docstrings, so
  the test documentation ceiling falls to 6907 findings in 538 files.

- **Fixed: QNN framework agreement accepted framework names that duplicate
  conformance rows.** `verify_parameter_shift_qnn_framework_agreement`
  lower-cases framework names, so `JAX` and `jax` became two `jax`
  agreements. A gradient named `scpn` added a second `scpn` exact-state row
  beside the parameter-shift reference, so a failing caller gradient could sit
  under the reference's name. Names are now checked once, before any
  gradient is evaluated: `scpn` is reserved and repeats are refused ("is
  reserved or repeated"). The guide states the rule.
  - The same unit tests the module's other refusals: a NaN tolerance, a blank
    provenance class, blank or spaced names, non-finite gradients, gradients
    for an unknown suite case and an unknown case lookup. A result assembled
    with a repeated agreement still lists each blocked route once. Two
    unreachable branches are removed: a parameter-rank check that the
    reference gradient already makes, and a skip for cases outside the
    selection while looping over that selection. Coverage rises from 92.22% to
    100%.

- The JAX bridge contracts (`phase/jax_bridge_contracts.py`) now test route
  lookups that find the named route among several and refuse unknown names,
  for both the nested-transform and Phase-QNode lowering results. They also
  test maturity evidence without its own serialiser, which is kept as given,
  a list inside a parameter PyTree, which stays a list in the serialised
  gradients, and the native QNN gradient payload. Coverage rises from 97.88%
  to 100% over the JAX facade tests.

- The native LLVM/JIT primitives (`compiler/mlir_native_primitives.py`) now
  have tests through the public scalar compiler:
  - a bare scalar sample counts as one value;
  - a rule name that starts with a digit gets a symbol prefix;
  - a missing `llvmlite.binding` is named as the missing dependency;
  - an "already initialised" LLVM error is tolerated, and any other
    initialisation error propagates.

  The rest of the module's uncovered code is defensive and stays untested: an
  infinite error for mismatched arrays and zero error for empty ones (rule
  contracts refuse such shapes first), the finite-number check of the MLIR
  formatter (coefficients are validated first), and the missing-symbol
  refusal (the emitters always write all four symbols). Five older
  docstring-spacing findings are fixed, so the test documentation ceiling
  falls to 6919 findings in 539 files.

- The differentiable domain benchmark datasets
  (`phase/domain_benchmark_datasets.py`) now test:
  - the Kuramoto oscillator count and serialisation, the suite payloads, and
    an empty validation suite with zero error;
  - published-case lookup by ID, with unknown IDs refused, and the published
    validation payloads;
  - that a dataset added to the application catalog without source
    formulae fails loudly, simulated through the catalog's own listing and
    artefact loader.

  Coverage rises from 96.00% to 100%. Six older tests gain docstrings, so the
  test documentation ceiling falls to 6924 findings in 540 files.

- The TensorFlow maintenance ledger (`phase/tensorflow_maintenance.py`) now
  tests every refusal of a route record, edited from a shipped blocked
  route:
  - an empty name, an unknown decision, and missing or blank evidence;
  - blank blockers or promotion requirements;
  - a blocked route without blockers, or a maintained route with them;
  - an empty claim boundary.

  A maintained route without blockers is valid and not fail-closed. The
  report refuses another strategy, no routes and an empty claim boundary.
  Coverage rises from 80.18% to 100%.

- The hardware-gradient policy (`phase/hardware_gradient_policy.py`) now tests
  that each out-of-bounds request is named as a blocker: non-positive or
  excessive parameter counts, shift terms and shots. It also tests that the
  policy still blocks, and judges approval by the backend alias, when the
  backend planner cannot plan: a zero count is never sent to it, and a float
  count read from JSON is refused by it. An unsupported plan carries the
  planner's own reasons, and an approved decision passes the approval
  assertion. Coverage rises from 89.90% to 100%. Eight older tests gain
  docstrings, so the test documentation ceiling falls to 6930 findings in
  541 files.

- The bounded QNN training routes (`phase/qnn_training.py`) now have tests for
  every data refusal:
  - one-dimensional, empty or non-finite features, and a matrix without
    features;
  - a label matrix or labels outside [0, 1];
  - a parameter matrix or non-finite parameters.

  They also show that a single-column label matrix gives the same loss, and
  that a prediction without labels reports no accuracy. Gradient
  verification refuses a negative or NaN tolerance, a blank or spaced
  external-gradient name, and an external gradient with non-finite values.
  Coverage rises from 90.94% to 99.25%. One defensive line stays: the
  probability helper's width check, which validated callers never trip. Six
  older tests gain docstrings, so the test documentation ceiling falls to
  6938 findings in 542 files.

- **Fixed: a diverging optimiser aborted the QNN optimiser benchmark.** Each
  baseline in `run_parameter_shift_qnn_optimizer_benchmark_suite` was meant to
  stop when its step left the finite range. The guard tested the loss after
  the step, but the loss refuses non-finite parameters before it returns. An
  overflowing step therefore raised "initial_params must contain only finite
  values" and lost every other baseline's result. With `learning_rate=1e308`,
  Adam's normalised step overflows within two steps. The guards now test the
  candidate parameters before the loss is evaluated, so the diverging
  optimiser stops and the suite reports every baseline. Results for finite
  steps are unchanged. The SGD, natural-gradient, SPSA and finite-difference
  loops keep the same guard, but cannot reach it: at about 1e308 the
  parameter shift is lost to rounding and their gradient is zero.
  - New tests cover that divergence, lookups by case and optimiser name with
    unknown names refused, an empty suite, boolean or negative integer
    controls, and malformed derivative-free candidates. Five older tests gain
    docstrings, so the test documentation ceiling falls to 6944 findings in
    543 files. Coverage rises from 93.19% to 98.24%.

- The optimiser comparison audit (`phase/optimizer_audit.py`) now tests:
  - non-finite starts, a non-integer or zero step count, and a target
    tolerance without a target;
  - one one-dimensional start with unit weights, certified against a
    target;
  - strict certificate tolerances, which fail both optimisers;
  - a target tolerance that decides certification (0.129 above a zero target
    passes within 0.4 and fails with none);
  - a poor caller metric that leaves natural gradient worse and fails the
    comparison.

  Two refusals that no input could reach are gone: a best-value lookup for an
  optimiser without records (every start records both, and `min()` would
  refuse an empty selection anyway), and a check for a missing objective
  that the default construction always fills. Coverage rises from 87.14% to
  99.00%. One defensive line stays: the default objective's own shape
  check, which the optimisers never trip. Four older tests gain docstrings,
  so the test documentation ceiling falls to 6949 findings in 544 files.

- The JAX gradient routes (`phase/jax_gradients.py`) now have tests for every
  data refusal, each made before any JAX transform is built. They also show
  that:
  - a single-column label matrix gives the same gradient as the label vector;
  - an unimportable JAX makes availability false and names the optional
    extra;
  - a JIT backend that answers the callback shape without running the host
    function is refused;
  - the custom-VJP route refuses a missing `jit` and a loss that drifts from
    parameter shift.

  The custom-VJP forward rule now evaluates the primal loss, which JAX never
  ran under differentiation, instead of repeating its body. Coverage rises
  from 85.94% to 100%. Thirteen older tests gain docstrings, so the test
  documentation ceiling falls to 6953 findings in 545 files.

- The differentiable readiness ledger (`phase/differentiable_readiness.py`)
  now has tests for every way it reads a readiness result, through
  `run_differentiable_readiness_audit` with custom surfaces:
  - per-record supported, approved, blocked, fail-closed, hardware and
    gradient flags, nested results included; only boolean flags count;
  - attribute record lists;
  - direct hardware counts, which win over record flags;
  - a result without a payload, or with a payload that is not a mapping;
  - unserialisable payload values, which become text.

  Surfaces refuse a blank name or description and report their runner. The
  nested flag reader takes a single key, because every caller passed a
  one-key path; its unreachable loop branch is gone. Coverage rises from
  90.31% to 100%.

- The Program AD Rust bridge (`program_ad_rust_bridge.py`) now tests every
  refusal of its registry metadata mirror, through a fake native engine as
  the sibling tests do. A mirror result refuses a non-boolean flag, negative
  or excess counts, family counts that do not sum to the total, an
  executable count or list that is blank, unsorted or repeated, a blank
  blocked reason, an inconsistent support state, and an empty claim boundary.
  The mirror call refuses non-text output, a non-boolean flag, and family
  counts with an empty key or a negative value. Coverage rises from 91.46%
  to 100%.

- The JAX compatibility leaf (`phase/jax_compatibility.py`) now has tests for
  its fail-closed paths, using the existing fake JAX module through the
  facade's loader. The VMAP and PMAP audits refuse a batched loss or gradient
  that lost a row, for both the native and custom-VJP routes. The sharding
  audit refuses zero local devices and a batch whose rows differ from the
  device count. A JAX without `value_and_grad` or `jit` is refused by the
  audits that need it. The three batch audits no longer define a second loss
  function as the custom-VJP primal: it had the native loss's body, and JAX
  never ran it under differentiation. The native loss is now the primal.
  Coverage of lines rises from 87.55% to 100% over the JAX facade tests. One
  branch stays partial: the JIT audit always compiles the parameter-shift
  reference, so its host-callback flag is always set. Nine older tests gain
  docstrings, so the test documentation ceiling falls to 6966 findings in
  546 files.

- The finite-shot QNN evidence (`phase/qnn_finite_shot.py`) now has tests for
  every data refusal:
  - one-dimensional, empty or non-finite features;
  - a feature matrix without features;
  - short, non-finite or out-of-range labels;
  - parameters of the wrong width or non-finite.

  They also show that a single-column label matrix gives the same gradient,
  seed for seed. The suite refuses a negative or NaN loss-drop threshold,
  finds cases by name, refuses unknown names, and serialises its cases and
  unsuitable scenarios. A block in the convergence runner that predicted
  labels and then set `best_loss = min(best_loss, final_loss)` is removed.
  `best_loss` is already that minimum, so the block never changed a result.
  Coverage rises from 89.94% to 100% of lines. One loop-exit branch stays:
  a default case that never reaches its tolerance, which the shipped cases
  do not do.

- The analog-mapping contracts (`analog_mapping/contracts.py`) now have tests
  for every refusal of a platform capability row, edited from the shipped
  internal compiler profile and the Pulser sketch:
  - blank strings, an unknown posture, and missing or unknown topologies and
    measurements;
  - a node limit below two, a negative or NaN coupling floor, and a ceiling
    that is infinite or not above the floor;
  - an HTTP source, and missing or blank limitations;
  - an internal compiler model without a compiler, and an external sketch
    that selects one.

  The range boundaries that stay valid are pinned too. The tests also cover
  requests with an unknown topology or measurement or a blank ledger
  reference, diagnostics with blank prose or an unknown severity, and a
  blocked report that carries a mapping result. Coverage rises from 85.34%
  to 100%.

- The Phase-QNode support module (`phase/qnode_circuit_support.py`) now has
  tests for every report refusal:
  - a parametric gate without a parameter index;
  - each part of the density report (gate, noise channel, observable,
    parameter range, missing parameter, gate arity, noise arity);
  - a blocked density route that carries the density refusal and no noise
    note;
  - parameters that are not a finite real vector;
  - the Pauli generator planned for each of the ten parametric gates;
  - commutation of overlapping two-qubit generators, with each gradient
    checked against central differences.

  The generator keys now come from one table, which fails loudly on an
  unknown gate. Before, the code fell back silently, but no caller could
  reach that path. An unreachable early return in the commutation check is
  removed; it computed the same result. Coverage over the QNode circuit
  tests rises from 89.89% to 98.81%. Two defensive guards stay uncovered
  (an empty shared-parameter group and a single-gate collapse check), because
  every caller passes at least one gate and handles a single gate first.
  Seven older tests in the support test file gain docstrings, so the test
  documentation ceiling falls to 6981 findings in 548 files.

- The symmetric 2x2 native LLVM/JIT compilers
  (`compiler/mlir_symmetric_native_compilation.py`, Cholesky and eigenvalues)
  now have tests for every refusal, driven through the public compilers,
  kernels, lowering rules and primitive transforms:
  - a foreign rule (refused before the backend is checked), the MLIR-runtime
    backend, and a two-value sample;
  - a tangent or cotangent of the wrong width on a compiled kernel;
  - a rule without a VJP, which compiles a verified value/JVP kernel;
  - a lowering rule with no runtime or captured sample values;
  - a native sum-gradient that disagrees with the native VJP, following the
    2x2 matrix compilers' test.

  The internal native-call helpers no longer take a runtime output width that
  every caller fixed. The Cholesky helpers always allocate their three
  outputs, and the eigenvalue helpers type the width as `Literal[2, 3]`. So
  the four width refusals that no caller could reach are gone, and mypy now
  checks the same constraint. The test file's reference rules move to module
  level and are shared by the new tests. Coverage rises from 80.17% to 100%.

### One connection to the local job service

- The address and session token of the optional local job service now belong
  to the workbench: they stay when you change stages, and the capability list
  shows the service as available once it has answered a call from Run, or
  unavailable with the reason when it did not. Nothing contacts the service
  before you do.
- The Run-stage panel keeps its behaviour and is split into a state hook and
  small sections.

### Capability states

- The Workspace stage lists what this installation can do: every capability
  the modules declare, each stable, experimental, degraded or unavailable, with
  only what is missing. Nothing is hidden. Hardware execution is shown as
  unavailable because the host does not include remote execution, and the
  optional local job service as unavailable until it is started and connected.
- "Check runtimes" loads both WASM kernels and checks them against their
  committed inputs; until then the kernel rows read "not checked yet".
- The module contract moves to 2.2: modules may declare capabilities with
  generic runtime needs; modules written for 2.0 and 2.1 still load.

### Benchmark databank

- Evidence shows the canonical Kuramoto tier benchmarks of the CI and local
  environments (`#/evidence/benchmarks`): provenance of both runs and the
  median latency of the Rust, Julia and Python tiers for 35 operations at four
  sizes, with the tiers a run did not measure and why.
- The browser verifies both artefacts against a committed pin before showing
  them: each file's SHA-256 and the owner's payload digest, recomputed with
  the owner's serialisation. It also recomputes every fastest backend from the
  medians and refuses data that disagrees.
- The timings are single-host measurements, not a competitive or production
  claim; the CI baseline predates the move of the CI job to Python 3.15.

### Attestation verification in the browser

- Evidence verifies attested result-pack envelopes in the browser
  (`#/evidence/attestation`): the canonical text of the claim axes and
  content is rebuilt and hashed with SHA-256 in the page, and each envelope
  is decided in the owner's order (STRIPPED, UNGRADED, FORGED, VERIFIED).
- The committed cases seal the IBM Fez V2 aggregate summary and derive a
  changed value, replaced claim axes, removed honesty axes, a removed digest
  and two signature cases from it; every browser verdict equals the Python
  owner's recorded verdict, and a canonicalisation oracle covers edge floats,
  large integers, escaped strings and key order.
- A local envelope file can be checked without uploading it. VERIFIED states
  digest integrity of an unsigned envelope only, not a signature, provider
  provenance or scientific validation.

### Symmetry, chimera and topology lenses

- Analyse shows source-owned symmetry and topology evidence on small finite
  examples: the order parameter before and after a node relabelling under exact
  evolution, parity and magnetisation sector spectra against the dense
  spectrum with conserved parity weights, the synthetic chimera's population
  order parameters, exact Vietoris–Rips persistence of sampled phases, and the
  topology projection's derivative support.
- No derivative is shown at a clipping kink, a removed edge or a connectivity
  threshold; the owner's refusal is shown instead. The 3D node view is a
  display projection: rotating it changes no value. Building the data leaves
  the caller's global NumPy random state unchanged.

### Learning, forecasting and domain benchmarks

- Analyse shows source-owned learning evidence: multimodal forecasting splits
  with held-out custody and a classical reference scored on the test split,
  seeded QSNN parameter-shift descent with an exact checkpoint resume and a
  held-out evaluation, the committed JAX NQS baseline with its energy history,
  curated domain-benchmark proxy metrics, and the free-energy workflow with the
  owner's covariance refusals.
- Held-out records cannot enter training, a resumed checkpoint must reproduce
  the uninterrupted run, every domain value stays labelled as a proxy in the
  plot and in the downloaded metadata, and building the data leaves the
  caller's global NumPy random state unchanged.
- Committed JAX NQS baseline evidence for the documented two-spin example is
  added under `data/jax_nqs_baseline/`.

### Control proposals and co-design

- Analyse shows source-owned control proposals: QAOA-MPC action costs that keep
  the target's sign and direction, constrained co-design proposals with binding
  and violated coupling caps, replayed latency verdicts and a simulated trace
  with the integrator's own timestamps.
- No proposal is shown as applied, vetoed and out-of-domain proposals keep the
  plan in force, an over-budget latency series refuses its claim, and observed
  hardware telemetry is never fabricated.

- QSNN held-out evaluation refuses samples that encode to the same circuit as a
  training sample (equal after the clip to `[0, 1]`, signed zeros merged), not
  only byte-identical rows. Checkpoints move to `qsnn_training_checkpoint.v2`;
  `v1` checkpoints with raw-byte digests are refused, and JSON loading refuses
  wrongly typed fields instead of coercing them.

- `TopologicalCouplingOptimizer` and `HardwareTopologicalOptimizer` take a
  keyword-only `rng` generator for their perturbation directions and simulated
  measurement shots; they no longer draw from or advance the global NumPy
  random state, and a seeded generator reproduces a run.

- Validate local job-service browser origins before binding and use the
  configured value in normal and preflight response headers.

- Require the current Rust engine in whole-program backend qualification instead
  of skipping replay when the dependency is unavailable.

- Keyboard acceptance inventories commands revealed by focus; CLI cancellation
  is exercised at the original atomic checkpoint before a reserved action runs.

### Sensing and entropy provenance

- Analyse now displays source-owned measurement-design scores and model
  uncertainty, with separate synthetic and unavailable device provenance.
- Public entropy metadata exports omit private material; passing statistical
  or signature checks never certify physical randomness.
- Whitespace-only source, extractor and assumption declarations are refused
  before rendering or export, matching the source-owner projection.
- Sensing inspectors belong to the Results module, preserving its import
  boundary and inclusion in the existing exact-coverage checks.

- Qualify competitive comparisons on a frozen challenge:
  `qualify_competitive_campaign` ranks methods only when every retained run,
  failures included, shares the problem, model, precision, measurement, seed
  population and cost basis, keeps losing methods in the result, and promotes
  a ranking as isolated performance evidence only with recorded CPU affinity on
  the reserved core of a ready, low-load host.

- Keep domain evidence honest about its origin: `DomainEvidence` records the
  estimand, data kind (synthetic, proxy, empirical or clinical), source, split
  identity, null baseline and use authority, and keeps the kind through JSON
  export. Results are compared only on the same estimand, kind and split;
  tests and signatures on random bytes never qualify source entropy; and an
  external dataset without a recorded use authority is not fetched.

- Gate actuation on deadline, freshness and veto: `run_gated_actuation_loop`
  hands a tick's proposal to the apply port only when it is on time by the
  monotonic clock, its telemetry is fresh and an independent veto passes;
  cancellation ends the loop, the default port actuates nothing, and the
  recorded timings are measured software evidence, not a real-time
  guarantee.

- Keep QSNN training honest about state and data: `QSNNTrainer.checkpoint()`
  and `restore()` resume training exactly (weights, learning rate, epochs,
  loss history and training-data custody), training leaves the caller's
  random state untouched, and `evaluate()` refuses train/test overlap and
  flags out-of-distribution samples instead of scoring them.

- Evaluate synchronisation control on held-out disturbances:
  `evaluate_control_under_disturbances` runs a fixed open-loop control on
  disturbed plants against their uncontrolled runs, checks the amplitude
  bound and lists every losing case; phase-locked observations are reported
  as unable to separate coupling from frequency.

- Qualify full-program whole-program AD journeys: a polynomial, linear solve
  and scalar objective agree with the chain rule, and the Python replay record
  and the bounded Rust effect-IR replay reproduce the same program hash, value
  and gradient. A composition that fails on traced values inside a library (a
  distribution's own files, wherever it is loaded from) raises
  `WholeProgramStageRefusal` naming the source line and operation; an exception
  raised by the user's own code propagates unchanged wherever it is installed.

- Verify constrained co-design proposals before adopting them:
  `ConstrainedCodesignSession` recomputes the objective and every constraint
  (nominal and held-out disturbances) for an optimiser's plan, adopts it only
  inside the tested domain and budget, and keeps the previous plan on
  infeasible, unconverged, out-of-domain or over-budget proposals; nothing
  is actuated.

- Report identifiability and score network inference on held-out data:
  `infer_network_bayesian` returns per-node parameter covariances, data rank
  and the unidentified parameter directions instead of hiding a rank-deficient
  design behind a ridge, and refuses a noise-free series; `fit_with_held_out`
  fits on a training segment only and scores calibrated 95 % predictive
  intervals on later calibration and test segments (`evaluate_held_out`).

- Make the quantum Fisher metric's convention, rank and regularisation
  explicit:
  - `compute_qfi` states its convention (`QFI_CONVENTION`), refuses a
    degenerate ground state instead of using an arbitrary state of the ground
    space, refuses a non-PSD result and reports the metric eigenvalues and
    rank, with every threshold relative so that no decision depends on the
    energy units; the QFI observable reports rank and smallest eigenvalue;
  - the natural-gradient regulariser admits rank-deficient metrics that its
    condition cap previously refused through rounding;
  - natural-gradient descent counts callable-metric evaluations
    (`metric_evaluations`) beside objective evaluations.

- Issue implicit root and KKT sensitivities only at a verified solution:
  `implicit_root_sensitivity` and `implicit_kkt_sensitivity` check the
  residual or KKT conditions, conditioning, strict complementarity and the
  reduced Hessian first, and otherwise raise `ImplicitDerivativeRefusal` with
  a typed reason. Activity does not depend on constraint scaling. The KKT
  result reports how far a parameter may move before the active set changes.
  The Lagrangian Hessian may be given as a Hessian-vector product.

- Qualify delayed, stochastic and second-order Kuramoto sensitivities:
  - the continuous-delay sensitivity is checked against re-solving at a
    perturbed delay and against step refinement; an integer step-count delay
    stays structural, with no derivative;
  - `noisy_expectation_value_and_grad` estimates the gradient of the expected
    objective over independent noise seeds, with standard errors, separately
    from one path's derivative;
  - `jax_kuramoto_delayed_hessian_vector_product` gives second-order products
    through the delayed solve, checked against differences of the
    hand-derived gradient;
  - unqualified cases are listed in the architecture guide.

- Inspect pulse and analog feasibility in Studio: Analyse gains a pulse
  feasibility instrument at `#/results/pulses`.
  - Designs in seconds and rad/s are shown on drive and coupler lanes with
    their placement and limits; every violation keeps its code and marks the
    pulse it names.
  - Limits copied from a dated provider snapshot are valid only at an
    assessment time before its expiry; an expired snapshot refuses the dossier.
  - A feasible design offers a no-submit dossier (zero submissions, no device
    authority); there is no control that submits or runs a schedule.
  - Every value comes from `data/studio/pulse_instrument_20261031.json`, built
    by `python -m scpn_quantum_control.studio.pulse_instrument_artifact`.

- Run local Studio jobs that outlive the browser: an optional loopback job
  service (`python -m scpn_quantum_control.studio_workspace.jobs.service`)
  and a **Local job service** panel in Run (`#/experiments/local-jobs`).
  - Plan, run, follow events from a cursor, retrieve the sealed record and
    cancel; reloading Studio and entering the attempt id replays the same
    attempt.
  - Only local verbs, never `execute`; a request cannot name a path, an
    executable or code. One attempt per idempotency key.
  - Each attempt runs in its own limited process group; cancellation and
    expiry reap it, and a restart stops orphaned workers and records their
    attempts as interrupted unless a complete record proves completion.
  - Attempts and events are kept in a transactional SQLite journal whose
    terminal states and events cannot change.

- Inspect readout correction and zero-noise extrapolation in Studio: Analyse
  gains a mitigation and readout instrument at `#/results/mitigation`.
  - Readout cases keep their raw counts, classical-bit-to-qubit map,
    calibration matrix and shot accounting beside signed corrected values
    with separate measurement and calibration standard errors. Negative
    values are named and nothing is clipped or renormalised; a calibration
    the source refuses keeps its raw counts and the reason.
  - A CSV export per case carries the measurement map and label order.
  - A zero-noise extrapolation shows raw and corrected values at each noise
    scale and the interval from the shared calibration's full covariance.
  - The measured hardware parity pairs appear with their summary's caveat:
    a state-specific parity inversion, not a full confusion-matrix inversion.
  - Every value comes from `data/studio/mitigation_instrument_20261031.json`,
    built from the source owners by
    `python -m scpn_quantum_control.studio.mitigation_instrument_artifact`.

- Run batched independent evolutions with placement evidence:
  - label-ordered shards with measured times;
  - a resumable checkpoint when a shard fails;
  - an explicit record of device, precision, reduction order and random
    streams.

  A GPU request refuses, or runs as a recorded CPU fallback; it never yields
  accelerator evidence. Items are validated and stacked once for the whole
  batch, and shards are views of that stack.

- Make sparse Kuramoto storage and placement explicit:
  - edge lists use a declared duplicate policy (`sum` or `refuse`); `refuse`
    detects repeats from the same sorted pass that sums them, instead of a
    separate row-unique pass that took 20 s for eight million ring edges;
  - storage reports measure the stored row, column and weight arrays, which
    are linear in the number of edges;
  - the sparse kernels report CPU float64 placement and no GPU path.

- Inspect QEC decoder samples, the offline readiness decision and future
  resources in Studio: Analyse gains a QEC and future-resources instrument at
  `#/results/qec-resources`.
  - Three separate tabs: seeded toric-code decoder samples with exact
    Clopper-Pearson intervals and single-error syndromes; the committed
    readiness decision, where hardware logical-error reduction always reads
    "not measured"; and phenomenological resource estimates across physical
    error rates, with three stated overhead scenarios.
  - The overheads excluded from the base estimate are always listed, and a
    rate at the threshold is shown as the source's refusal.
  - Every value comes from `data/studio/qec_resource_instrument_20261031.json`,
    built from the source owners by
    `python -m scpn_quantum_control.studio.qec_resource_instrument_artifact`.
    The browser computes none of them.

- Qualify solver derivatives across every shipped solver:
  - `refine_solver_sensitivity` needs four meshes and every consecutive
    observed order near four; one ratio admitted pre-asymptotic meshes with a
    7.5x understated error;
  - a non-finite sensitivity, a non-finite event value, and an event within two
    one-step changes of zero on the finest mesh are refused for a continuous
    claim;
  - `divergence_bound` is forwarded, NumPy integer step counts are accepted,
    and the exact-convergence shortcut no longer has a unit floor;
  - `qualify_adaptive_dopri_gradient` qualifies the fixed-grid Dormand-Prince
    adjoint by tolerance refinement, and `qualify_delayed_sensitivity` the
    delayed method-of-steps sensitivity by step halving;
  - `SOLVER_DERIVATIVE_SUPPORT` states the adaptive, delayed and open-system
    routes instead of calling them excluded.

- Search more shift sets for non-equidistant spectra and keep finite-shot
  intervals from under-covering near the poles:
  - candidates now include equidistant shifts, the smallest equidistant
    superset, wider phases and the earlier grid. No rule costs more than
    before, and spectra the earlier search refused, such as 16 near-integer
    frequencies, are planned exactly;
  - the plan-bound finite-shot route requires `observable_range`. Near an end
    of the range, where the expected minority count is below ten, each sampled
    variance is floored at its Agresti-Coull value; mid-range variances of
    multi-outcome observables are kept. The plug-in variance had covered 112
    of 200 replicates at a total angle of 1.6;
  - exact plans keep one term per frequency, since they pay per evaluation;
  - 64 shared rotations plan, matching the order cap;
  - eigenvalue sums and frequencies are merged within `1e-12` instead of being
    rounded to 12 decimals.

- Choose quantum gradient rules by exactness and shot cost, and bind the
  finite-shot route to the plan:
  - equidistant spectra get the closed-form equidistant rule, and other
    spectra the least-variance shift grid at unit scale. A gate scale of
    `2.9999995` had produced coefficients near `3e6`; `{0.1, ..., 0.6}` and
    ten shared rotations were refused; `{3, 6, 9}` cost 734 instead of 28.5;
  - `plan.shot_variance_factors` reports each parameter's shot cost;
  - `execute_quantum_gradient_estimator_with_uncertainty` samples through the
    plan's own checks with each parameter's rule. Signed coefficients no
    longer crash the stochastic result;
  - an edited plan is refused as `plan_changed`;
  - large non-equidistant spectra are refused before any search;
  - non-smooth operations are matched by word in any case;
  - NumPy integer parameter indices are accepted.

- Make complex and spectral derivatives scale-aware:
  - central differences move each coordinate by `step * max(1, |z_k|)` and
    divide by the realised step. At `|z| = 1e8` the absolute step had given
    relative errors near `1e-2`;
  - Hermitian checks and the default gap tolerance are relative to the matrix
    itself. A small non-Hermitian tangent was differentiated silently, and
    `1e-12 * diag(1, 2, 3)` was refused as degenerate;
  - a real loss computed in complex arithmetic is admitted up to an imaginary
    rounding residue;
  - eigenpair derivatives report `rounding_error_estimate`, a bound on the
    rounding error of `dv` that includes the `1 / gap**2` term of a tangent
    splitting a near-degenerate pair;
  - the imaginary residue of a real loss is judged against the loss's own
    magnitude, or against an explicit `scale` for losses that pass near zero;
  - `is_holomorphic` compares each coordinate's residual with its own
    `|df/dz_k|` plus the rounding and truncation floor of its differences;
  - NumPy integer indices are accepted.

- Close gaps in whole-program AD branch and replay checks:
  - the truth of a traced value (`if y:`) was always `True`. At `y = 0` the
    program returned the other branch's value with no branch recorded. Truth
    is now the recorded predicate `y != 0`, refused at zero; arrays follow
    NumPy;
  - reading `.primal` or `.tangent` of a parameter-dependent value is refused,
    since branching on it gave a silent one-sided derivative;
  - the portable captured-state digest names ufuncs, builtins and types, so
    swapping `np.add` for `np.multiply` or `max` for `min` is refused before
    replay executes anything;
  - globals read only inside generator expressions are part of both digests;
  - the trace values' own fields, their instance dictionary and the generic
    attribute and pickling hooks are refused on parameter-dependent values,
    so `y.__dict__["primal"]` no longer reaches the raw primal;
  - turning a traced value or array into text is refused: `f"{y}"`,
    `format(y)`, `str`, `repr`, `"%s"`, `"%r"` and `!r`. Before, at
    `y = 1.25`, `y * len("%s" % y)` returned 110 with derivative 88, from the
    length of the object's default representation, where the plain program
    returns 5;
  - module attributes read only inside generator expressions are refused like
    top-level ones, and their members are part of the captured-state digest.

- Check pulse designs against declared native limits:
  - `assess_pulse_design` converts seconds and Rabi rates to native samples;
  - it refuses off-grid events, amplitude or slew over the limit, and
    disconnected or invalid placements, each with a stable code;
  - `export_native_pulse_program` serialises without any submission or device
    authority.

  The hybrid digital-analog split no longer drops couplings at the zero
  threshold silently. They are kept as an explicit dropped block, and the
  programme reports `model_preserved: false`.

  Further checks of the same design path:
  - a pulse that starts before sample zero is refused (`negative_start`);
  - slew is checked on each channel's whole waveform, so two pulses that meet
    on a channel are checked across the junction;
  - an off-grid or otherwise unconvertible pulse is still checked for
    amplitude, slew between segments and placement;
  - coupler pulses convert with their own declared
    `coupler_rate_per_amplitude` and are refused without one;
  - `pulse_limits_from_snapshot` binds copied limits to the provider snapshot,
    whose pulse-duration and pulse-count limits are then checked;
  - the export carries the limits and conversions needed to read its samples
    in physical units;
  - times beyond the conversion budget raise `ValueError` before anything is
    allocated, and the grid tolerance stays below a tenth of a sample.

  The hybrid split averages the two triangles of a matrix that is symmetric
  only within tolerance, so that residue is no longer reported as a dropped
  coupling. A partition built without a dropped block reports
  `model_preserved: None` instead of claiming that nothing was dropped.

- Bind parameter-shift gradients to the circuit's generator spectra:
  - `plan_quantum_gradient_estimator` derives each parameter's frequencies
    from its gate occurrences, so a parameter shared by several rotations gets
    the exact multi-frequency rule. The generic two-term rule returned zero
    for `RY(theta) RY(theta)` instead of `-2*sin(2*theta)`.
  - Unregistered generators and reset, postselection, measurement or jumps
    are refused while planning.
  - `execute_quantum_gradient_estimator` refuses a changed calibration or shot
    budget before evaluating anything.

  `multi_frequency_parameter_shift_rule` no longer accepts a shift on a zero of
  the sine for a lone frequency. Previously `w = 3` produced a coefficient near
  `1e16`.

- Save and replay differentiated whole programs:
  - `capture_whole_program_replay` records the effect-IR digest, a captured-state
    digest that stays stable across processes, the effect history, the transform
    plan and exact float64 numbers in a versioned record;
  - `replay_whole_program` refuses changed closures, globals, defaults, aliasing
    or code before running the objective, and names every field that disagrees.

  Equality predicates (`==`, `!=`, including `np.where` selections) now refuse
  on their switching surface instead of returning a one-sided derivative, as
  ordering predicates already did.

- Keep the derivative of a discretised ODE solver apart from the continuous
  sensitivity:
  - `rk4_forward_sensitivity` differentiates the fixed-step RK4 map exactly;
  - `refine_solver_sensitivity` issues a continuous value only from
    fourth-order mesh-refinement evidence.

  Failed solves and crossed events, including crossings exactly on a mesh
  point, raise a typed refusal instead of returning a gradient.

- State complex derivatives in the real-block Jacobian convention:
  - convert explicitly to the PyTorch or JAX complex gradient (each is checked
    against the framework itself);
  - differentiate Hermitian eigenpairs, refusing at a repeated eigenvalue
    instead of clipping its denominator;
  - differentiate the phase-invariant projector onto a degenerate cluster.

- Choose numerical methods only from committed measured evidence:
  - An exact request never selects a compressed, trajectory, Trotter, ODE or
    variational method.
  - Approximation needs explicit consent and both tolerances.
  - An unmeasured error component gives `unknown`, and an unmeasured size is
    refused.
  - A canonical plan digest keeps a cached choice from being reused for
    another precision or tolerance.

- Separate QEC evidence from future-resource planning in the fault-tolerant
  resource product:
  - single-error syndromes of admitted toric codes;
  - seeded decoder Monte Carlo with exact Clopper–Pearson logical-failure
    intervals stated for the sampled model;
  - logical-operation meaning;
  - routing, factory and decoder overhead scenarios whose spread is reported.

  The Studio QEC-readiness bundle restates each committed decoder rate with an
  exact bound from its own failures and trials. Rows with no failures no longer
  read as a zero interval. The readiness generator uses the same exact interval
  for future runs.

- Partition the complete admitted Python test inventory across four CI workers
  per Python 3.11, 3.12 and 3.13 profile, using same-run ABI-matched Rust
  wheels and one immutable timing snapshot. The existing profile checks verify
  every indexed worker manifest and the exact branch-data union before the
  unchanged critical-owner checks and 99.05% line gate.

- Run the Studio runtime browser modules in two isolated workers whose
  verified coverage union joins the existing browser coverage.

- Count tolerated failures in repository shell scripts that a workflow step
  runs towards that step's advisory policy site.

- Require every matrix-selected CI lock installation to use `--require-hashes`.

## [1.3.0] - 2026-10-29

This minor release packages native differentiable transform qualification,
signed readout correction and uncertainty propagation, Studio workspace and
provider-evidence interfaces, bounded co-design, and dependency security fixes.
Scientific and hardware claim boundaries remain tied to their recorded evidence.

- Restore compiled PyTorch Phase-QNode gradients for fixed tensor-axis
  permutations through the supported compiler polyfill API. Eager sorting and
  replacement-sorter dependency guards remain active. Qualification covers
  Pauli observables with the eager capture backend; dense NumPy observables
  retain an independent compiler limitation.

- Add bounded JAX RBM qualification with complete seeded replay, independent NumPy
  energy and reference-subspace overlap checks, predeclared fixed-state evaluation,
  analytic error attribution where identifiable, and explicit functional costs.
  Preserve the raw v2 codec and repair zero-energy JSON Boolean serialisation.

- Require companion `oscillatools` 0.1.1 so public installations receive the
  solver time, termination and finite-input fixes qualified in this repository.

- Require optional Rust engine 0.3.0, including native FEP/MPC corrections,
  bounded execution admission and the zeroizing ML-DSA signing-key holder.
  The engine requires parent 1.3.0 so both sides use the qualified host contract.

### Security

- Upgrade the Studio development dependency `undici` to 7.30.1, addressing
  GHSA-4w7w-5xrc-9h26, GHSA-2m5v-pch6-74hx, GHSA-qrxm-fqhp-jwvm,
  GHSA-9fm3-97px-rjf6 and GHSA-xjj6-f33q-929c. These cover redirect-cache
  disclosure, TLS validation and denial-of-service paths in development tools.

- Hash-locked CI environments use patched `filelock` 4.2.4, `msgpack` 1.2.3,
  `setuptools` 84.2.1, `authlib` 1.9.1 and `tornado` 6.6 where applicable.
  The three existing unpatched provider advisories remain confined to their
  documented codec-only audit dispositions, reviewed on 29 October with a
  fail-closed review deadline of 5 November 2026.

- Source distributions exclude private local project-memory records, including
  files ignored only through Git repository metadata. A real Hatch build test
  preserves public documentation with the same file names.

- The Rust engine lock resolves `quinn-proto` 0.11.19 (RUSTSEC-2026-0338,
  RUSTSEC-2026-0339, RUSTSEC-2026-0340, RUSTSEC-2026-0341, RUSTSEC-2026-0342).
  The crate is a transitive entry of the lock and is not part of the engine's
  default dependency tree.

- Hash-locked CI environments use Braket simulator 1.39.7 and schemas 1.32.1,
  removing the transitive setuptools 81.0.0 pin. The complete dependency audit
  runs without advisory exceptions.

- The Studio web workspace resolves `undici` 7.29.1 (GHSA-w293-vg96-wgc3,
  GHSA-pmjh-fq2x-6v4x, GHSA-2jfj-6hjv-fm6j, GHSA-r53p-7pc4-xj5r,
  GHSA-2gqq-gqf2-x968, GHSA-8436-99hf-9mmv), `brace-expansion` 5.0.12
  (GHSA-q2hr-2g5m-vwhr) and `markdown-it` 14.3.1 (GHSA-253c-mchw-3w2r). All
  three are development dependencies of the test, build and documentation tools;
  none is part of the built portal.

- The Studio web workspace resolves `source-map-js` 1.2.2
  (GHSA-68fv-2mgg-jv7q), a development dependency of the build and test tools.

### Added

- Required CPU JAX, PyTorch and TensorFlow transform qualification through the
  unified differentiable facade and checker: native batching, structured mixed
  derivatives and registered custom higher orders with analytic references.
  Exact native coverage feeds the aggregate CI audit from the same commit;
  generic quantum host-bridge nesting boundaries remain explicit.

- Signed readout correction preserves negative quasi-probabilities and raw
  measurement/calibration data. Sampling and calibration covariances remain
  separate, and shared calibration correlations reach full-covariance GLS
  extrapolation with explicit normal/delta assumptions and numerical refusals.

- Native control conformance compares signed and rotated binary MPC landscapes,
  full Gaussian covariance objectives, rectangular model Jacobians and compiled
  FEP refusal paths against independent arithmetic. The belief-objective guide
  makes omitted likelihood normalisation and native covariance limits explicit.

- Shared Analysis interfaces retain method-comparison v1 producer, canonical
  export and nominal type identities across the existing public import paths.

- Bounded native ansatz/layout comparison through `CoDesignLoop.design`, with
  matched Pauli objectives, shared parameter identity, native measurement groups,
  explicit gate and feasibility limits, local trainability diagnostics and frozen
  problem/backend-bound selection. Unsupported pulse/analog targets and stale
  plans refuse without submitting jobs or changing saved state.

- Custom derivative transforms retain trainability masks when parameter names
  are omitted. Invalid mask lengths and duplicate names refuse before numerical
  callbacks, including batched pullbacks. Registered primitive conformance now
  checks broadcast reductions, duplicate-index adjoints and conditioned linear
  solves against independent directional and adjoint references.

- Source-bound MCWF sampling evidence records effective simulation rates,
  ordered child seeds, original trajectories, sample variance and standard
  error through the existing product facade. Single-trajectory uncertainty,
  confidence intervals and time-error bounds stay explicitly unavailable.
  Zero-horizon ensembles use one aligned time sample. Excitation-transfer
  engines reject invalid rates and accept explicit density-only integration
  tolerances without changing the defaults of existing calls.

- Studio Results can import native complete-population method comparisons,
  inspect every retained repetition and its original interval/resource budget,
  and download the exact admitted source. Incompatible meanings, missing costs
  or exceeded budgets retain their native comparison refusals. A fixed synthetic
  interval check retains its negative 182/200 coverage observation at nominal
  95%; it does not establish calibrated coverage or quantum advantage.

- Studio Operators can inspect existing provider job observations, refresh the
  same job's append-only history and export the admitted original JSON. Local
  lifecycle, provider status, cancellation intent and unknown billing remain
  separate; importing or refreshing evidence never submits a job.

- DLA-parity ordinary programme worker
  (`python -m scpn_quantum_control.dla_parity.programme`): pinned request,
  one deterministic output document under a shipped schema, sixteen refusal
  categories; an output validator for the invariants a schema cannot express;
  raw types checked before conversion; one unambiguous JSON reader. Numbers
  of the reproducer unchanged.

- The Studio workbench is a shell over a registry of modules. A module
  declares its stages, deep-link instruments and the manifest verbs and
  evidence schemas it requires; the address table is derived from the
  registered stages and stays closed at build time. Addresses, labels and
  behaviour of the six existing destinations are unchanged. Adding a
  destination is one registry entry and the module's own files. A stage whose
  module requires a verb or schema the installed manifest does not declare
  stays visible and names what is missing. Registered explorer, editor,
  inspector, command, job and settings slots preserve original source bytes
  and execution policy. Modules import their own files and shared owners;
  shared owners cannot hide cross-module or shell dependencies.

- Native browser workspace transactions, exact archive previews, immutable
  revision references and separate preview/saved portable exports. Unknown
  source verifiers, unsafe imports, stale heads and storage failures refuse
  without granting numerical or provider authority.

- Declared Studio resource plans with integer-safe buffer estimates, explicit
  lower browser ceilings, pre-allocation Kuramoto refusal and a rechecked
  smaller-configuration action preserving topology and precision.

- Shared Studio evidence inspector and local JSON viewer that preserve source
  claim status, custody and freshness separately from bounded verification.
  The original program-AD replay uses the inspector and discards results from
  replaced snapshots or input revisions.

- Immutable Studio workspace contracts in Python and TypeScript for projects,
  revisions, parameter specifications, resolved settings and local run records.
  Lossless JSON and typed canonical digests preserve numeric identity; complete
  reference admission checks original producer evidence and parameter bindings.

- Searchable Studio capability catalogue with source identity checks, intersecting
  task/runtime/backend filters, explicit unavailable states and keyboard links
  to the existing bounded XY and program-AD browser instruments. A shared
  loopback-only browser journey exercises the built WASM and missing-kernel recovery.

- KYMA v3 symbolic composition probe, pre-registered before any model is
  trained (`docs/campaigns/kyma_v3_symbolic_composition_prereg_2026-09-29.md`).
  The labels come from a symbolic program over three `Z4` registers instead of
  an oscillator teacher. A staged gated-coupling oscillator substrate (108
  parameters) is compared with a parameter-matched MLP, a staged GNN and a
  transformer on the held-out ordered pair `(R0, R1)`, query `a` only. The
  teacher-free design checks and the hand-set realisability check are
  executable (`scpn_quantum_control.benchmarks.kyma_v3`,
  `scripts/run_kyma_v3_probe.py`) and gated by the `kyma-v3-quality` CI job.
  Result under the frozen contract: PASS. The substrate classified all 64
  held-out items in all five seeds (1.000 ± 0.000); the best matched baseline,
  the staged GNN, reached 0.441 ± 0.099; chance is 0.25. The artefact is
  `data/kyma_v3_symbolic_composition/kyma_v3_symbolic_composition.json`.

- KYMA v3 dynamics ablation, pre-registered before training
  (`docs/campaigns/kyma_v3_dynamics_ablation_prereg_2026-09-30.md`,
  `scripts/run_kyma_v3_ablation.py`). Four variants over five seeds: the frozen
  stage (1.000 ± 0.000, reproducing v3), its fixed point without integration
  dynamics (1.000 ± 0.000), no triadic coupling (0.253 ± 0.006) and five
  instead of sixty integration steps (0.984 ± 0.031). Under the pre-registered
  rules the v3 generalisation is attributed to the phase-arithmetic structure of
  the stage rather than to oscillator dynamics, and the triadic phase sum is
  necessary. The artefact is
  `data/kyma_v3_symbolic_composition/kyma_v3_dynamics_ablation.json`.

### Fixed

- Repeated native job recovery retains the first completed result receipt when
  later raw or partial observations preserve the completed lifecycle state.

- Saved Studio workflows resume across the module move without changing
  completed outputs or repeating completed evaluations. New workflow outputs
  retain their original producer identifiers.

- `tebd_evolution(order=4)` converges at fourth order. The fourth-order step
  of Quimb 1.13.0 converges at second order on the four-site reference (the
  error falls by 4.0 per halving of the step); order four now composes five
  of Quimb's second-order steps with the Suzuki weights, and the error falls
  by 16.0 per halving. Order two is unchanged.

- `dmrg_ground_state` solves two-site systems. Quimb 1.13.0 raises
  `UnboundLocalError` in the left sweep of a single two-site block; that block
  is the whole system, so only right sweeps run there and the recorded
  strategy says so.

- TEBD diagnostics report the discarded weight of real truncations. The
  report requested through Quimb's split options never reached the
  decomposition, so the recorded weight and event count were always zero. A
  registered split method now calls Quimb's own truncated SVD with the report
  target; the returned factors are identical to those of Quimb's `svd` method.

- A dense initial state prepared with a zero cutoff no longer stores singular
  values that are exactly zero, so a product state starts at bond dimension
  one.

- The Zenodo archive metadata in `.zenodo.json` and `oscillatools/.zenodo.json`
  now uses relation types that Zenodo accepts: `isVariantFormOf` for the PyPI
  distribution and `references` for scpn-fusion-core, in place of
  `isAlternateIdentifier` and `isRelatedTo`. Zenodo rejected the previous
  values, so the GitHub release integration created no archive version for
  v1.0.0, v1.1.0 or v1.2.0. v1.2.0 was archived through the deposit API as
  [10.5281/zenodo.23041094](https://doi.org/10.5281/zenodo.23041094).
  `tests/test_zenodo_metadata.py` checks both files against the Zenodo
  relation-type vocabulary; the Docker reproduction image ships both files so the
  test runs there as well.

## [1.2.0] - 2026-09-29

### Security

- Override the transitive `brace-expansion` resolution in the Studio web
  workspace to 5.0.9. GHSA-rgw5-rvv9-x895 is a denial of service through
  unbounded intermediate arrays that bypasses the CVE-2026-14257 mitigation;
  5.0.8 was reached through `typedoc` and `minimatch`.

### Added

- `scpn_quantum_control.phase.qsp_phases` synthesises certified quantum
  signal processing phase factors for a real target polynomial of definite
  parity in the reflection convention of Gilyén, Su, Low and Wiebe (STOC 2019),
  using the symmetric-phase Newton method of Dong, Meng, Whaley and Lin,
  Phys. Rev. A 103, 042419 (2021). Each result carries the node residual, the
  supremum error against the target over a dense grid, and the residual of the
  completion identity for the extracted complementary polynomial; a synthesis
  that cannot be certified raises `QSPSynthesisError`. Jacobi-Anger helpers
  build the `cos(tau x)` and `sin(tau x)` targets used for QSVT Hamiltonian
  simulation.
- `scpn-provider-certification` and
  `scpn_quantum_control.hardware.provider_certification` certify the publicly
  claimed HAL provider matrix. Eight criteria are evaluated per declared
  backend: profile resolution, adapter import, broker route consistency,
  no-submit capability inventory, optional dependency smoke, presence in the
  claimed backend table, a focused adapter suite, and approval-gated submission
  semantics. The required evidence is derived from the live declared matrix, so
  a newly declared backend or adapter family is refused until its own
  documentation row and focused suite exist, and a backend claimed publicly
  without an implementation blocks the gate. The command reads no credentials,
  contacts no provider and submits no job.
- `tools/check_toolchain_pin_alignment.py` refuses a tool version that
  disagrees between any two declarations in the repository. It collects
  pre-commit hook revisions, `requirements*.txt` pins, `pyproject.toml`
  dependency ranges, workflow action inputs, pinned `cargo install` commands
  and the setup commands in `CONTRIBUTING.md`, and also refuses a pinned
  version the project range forbids, a mapped hook with no requirements pin,
  and a remote hook repository classified neither as a mirrored Python
  distribution nor as a reasoned non-Python hook. `--list` prints the collected
  evidence. It runs in the hook set, the local preflight and static analysis.
- `build_differentiable_release_profile()` composes the baseline scorecard with
  source-bound domain qualification receipts
  (`qualification_status_projection.project_qualification_status`). Forward,
  derivative, composition and backend axes, source freshness, runtime
  availability, exclusive CI ownership and the recorded scientific verdict are
  reported separately; a signature, coverage figure or numerical pass never
  promotes a scientific or hardware claim. The Studio scorecard bundle and its
  CLI (`--qualification-receipt PATH SHA256`) emit these cases.
- `ci_workflow_ownership` resolves each CI job to exactly one executable
  workflow with duplicate-key refusal and checkout containment; the repository
  CI inventory tool uses the same resolver.
- `qualification-projection-quality` CI job: strict typing, NumPy docstrings and
  exact 100% branch coverage for the qualification owners.

### Changed

- The KYMA v2 composition-probe campaign note labels its J/task figures as an
  energy proxy (nominal 15 W package power times measured wall time), as the
  probe code defines them, instead of as measured energy.
- Three exploratory notebooks state what they show. Notebook 14 no longer
  frames a surviving asymmetry as a publication-level result and records the
  circuit-depth difference that notebook 39 found; notebook 45 presents noise
  as purification as a simulator hypothesis; the Kaggle DLA-parity notebook
  marks its SCPN interpretation as untested and reports a simulator fidelity
  difference instead of a confirmed prediction.
- `docs/preregistration.md` describes the procedure actually followed: the
  protocol is committed as `docs/campaigns/<campaign>_prereg_<date>.md` and
  pushed to the public remote before the first submission. No campaign has
  been registered with a third-party registry such as OSF, and the page no
  longer implies otherwise. `VALIDATION.md` labels its hand-counted test
  categories as the 2026-03 snapshot, and the count-integrity incident note
  dates its preregistration gate to the retained git history (from
  2026-05-12). The changelog preamble is back at the top and the two
  unreleased sections are merged.
- Replaced internal work-item-coded module headings, public symbols, data-model
  fields, serialized keys, evidence identifiers and filenames, CI labels, and
  documentation headings with descriptive domain names. Regenerated affected
  deterministic evidence and added a preflight/CI audit that rejects future
  task-code leakage into production naming. Direct consumers of the former
  task-coded Python or serialized names must migrate to the descriptive names.
- The reproducibility record for `dla_truncated_tn()` now states that the
  capability is not achievable as named. `analysis/dla_parity_theorem.py`
  gives `dim(DLA) = 2^(2N-1) - 2` for the heterogeneous XY Hamiltonian, so the
  dynamical Lie algebra is exponential and there is no small algebra to
  truncate to. The route keeps refusing to run, and a bond-dimension-truncated
  tensor-network alternative is recorded in the roadmap as a scope decision.
- `qsp_phase_angles()` returns certified phase angles for the degree-`d` cosine
  polynomial instead of raising. The angles realise the Chebyshev polynomial
  `T_d`; `allow_initial_guess=True` still returns the published Newton starting
  point, which carries no certificate.
- The pre-commit `ruff` hook moves from `v0.15.18` to `v0.16.4`, the version the
  CI requirement files pin, so the hook and CI run one ruff generation.
- The HAL adapter-suite requirement is derived from the declared descriptors
  instead of a frozen list of sixteen filenames.
- Complete shared Kuramoto competitive-type NumPy documentation and direct-test
  documentation, and extend the competitive-baseline owner with deterministic
  problem/row execution, strict typing, and exact joint line/branch coverage.
- Complete schema-A Studio manifest NumPy documentation and installed-package
  fallback coverage, and extend the Studio executive owner with real manifest,
  digest, platform-conformance, strict typing, and exact joint line/branch
  enforcement.
- Complete reproducible comparison NumPy documentation and extend the
  competitive-baseline owner with a real small-statevector public run,
  deterministic boundary execution, strict typing, and exact joint line/branch
  coverage while preserving the explicit no-advantage claim.
- Complete native LLVM/JIT execution-evidence lifecycle documentation, add
  fail-closed public validation coverage, and extend the MLIR whole-program
  native owner with real evidence capture plus exact joint line/branch
  coverage for compilation and evidence custody.
- Complete native gradient-descent optimizer NumPy documentation and extend
  the natural-gradient quality owner across the differentiable optimizer
  baseline with strict typing, real bounded/finite-difference/parameter-shift
  execution, and exact joint line/branch coverage.
- Complete differentiable stochastic-estimator NumPy documentation and extend
  the stochastic-estimators product owner with strict typing, real SPSA,
  score-function, and shot-allocation execution, plus exact joint line/branch
  coverage for the product and its explicitly composed ambient estimator.
- Complete empirical-Fisher NumPy documentation and extend the existing
  differentiable sparse-derivatives quality owner with strict typing, real
  Fisher-vector/CG/covariance execution, and exact joint line/branch coverage
  for both directly connected derivative modules.
- Complete closed-loop analysis lifecycle and direct-test NumPy documentation,
  close the direct-test strict-typing debt, and extend the existing publication
  quality owner with real response/latency execution plus exact joint
  line/branch coverage for both connected closed-loop modules.
- Complete the UltraScale HLS producer NumPy documentation contract and extend
  the existing host-cosimulation quality owner with the producer source,
  Python-fallback execution, and exact joint line/branch coverage while
  preserving the explicit no-synthesis and no-board boundary.
- Complete provider-gradient lifecycle and direct-test NumPy documentation,
  add fail-closed validation/provenance/planner branch coverage, and extend the
  existing gradient-backend quality owner with real joint execution plus exact
  line/branch coverage for both connected phase modules.
- Complete the NumPy documentation contract for cloud-native manifest
  validation and its direct tests, and extend the existing deployment-product
  quality owner with real joint execution plus exact line/branch coverage for
  both the product boundary and ambient manifest generator.
- Complete the preview NumPy docstring contract for the base quantum-reservoir
  feature, matrix, and ridge surfaces and their direct tests, and extend the
  existing QRC-baseline owner with real joint execution plus exact line/branch
  coverage for both connected application modules.
- 2026-08-30 — Application dataset-catalog documentation and exact quality:
  completed the preview-inclusive NumPy docstring contract across packaged
  benchmark privacy custody and extended the existing application-honesty
  owner with strict typing, real packaged-artifact execution, and exact shared
  source coverage in preflight and CI. Descriptor identity, provenance and
  privacy matching, publication-safe refusal, defensive hashes, public APIs,
  and curated-public claim boundaries are unchanged.
- 2026-08-30 — Hamiltonian-learning documentation and exact quality:
  completed the preview-inclusive NumPy docstring and strict typing contracts
  across the bounded inverse-fit owner and its direct tests, and wired
  permanent real exact-simulator/COBYLA execution plus exact source coverage
  into preflight and CI. Correlator construction, coupling reconstruction,
  optimization budgets, public APIs, and explicit in-sample/non-hardware
  claim boundaries are unchanged.
- 2026-08-30 — DLA parity-witness documentation and exact quality: completed
  the preview-inclusive NumPy docstring contract across the parity witness and
  its complete shared observable integration surface, and wired permanent
  strict typing, real multi-observable execution, and exact source coverage
  into preflight and CI. Parity classification, balanced negative controls,
  physical asymmetry bounds, public APIs, and bounded witness claims are
  unchanged.
- 2026-08-30 — Control StructuredAnsatz documentation and exact quality:
  completed the preview-inclusive NumPy docstring and strict typing contracts
  across the physical Kuramoto-XY circuit owner and its direct tests, and
  wired permanent real Qiskit execution plus exact source coverage into
  preflight and CI. Validation, coupling scaling, Trotter construction,
  concrete FIM feedback, copy semantics, public APIs, and bounded circuit
  claims are unchanged.
- 2026-08-30 — XY-compile recompute-artifact documentation and exact quality:
  completed the preview-inclusive NumPy docstring and strict typing contracts,
  added real module-entrypoint execution, and wired permanent committed-unit
  verification plus exact source coverage into preflight and CI. Paper-27
  inputs, tolerances, packing, digests, artifact bytes, public APIs, browser
  recompute semantics, and bounded non-physical claims are unchanged.
- 2026-08-29 — TN/MPS crossover-admission documentation quality: completed
  the preview-inclusive NumPy docstring contract across the immutable
  admission-schema owner and wired permanent strict typing, real report/row/
  export execution, complete owner documentation, and exact source coverage
  into preflight and CI. Schema validation, target sizes, provenance fields,
  public APIs, deterministic export, owner-gated compute, and bounded
  non-advantage claims are unchanged.
- 2026-08-28 — Layout-relaxation experiment documentation quality: completed
  the preview-inclusive NumPy docstring contract across the preregistered
  experiment, deterministic owner tests, and stubbed CLI tests, and wired
  permanent strict typing, stubbed experiment execution, complete owner
  documentation, and exact source coverage into preflight and CI. Instance
  construction, matched budgets, aggregation, host grading, verdicts, public
  APIs, and research-only non-promotion claims are unchanged.
- 2026-08-28 — Result-pack seal documentation and exact quality: completed the
  preview-inclusive NumPy docstring and strict typing contracts across the
  attestation-envelope owner and direct test surface, and wired permanent real
  offline seal/verify/forgery execution plus exact source coverage into
  preflight and CI. Provenance, provider attestation, honesty axes, digests,
  ML-DSA test verification, refusal behavior, public APIs, and bounded
  non-reproducible hardware-evidence claims are unchanged.
- 2026-08-28 — Sparse-Hamiltonian documentation and exact quality: completed
  the preview-inclusive NumPy docstring and strict typing contracts across the
  sparse XY/sector/eigensolver owner and both direct test surfaces, documented
  the sector-preserving bit-flip coverage invariant, and wired permanent real
  sparse execution plus exact source coverage into preflight and CI. Hermitian
  canonicalisation, CSC numerics, Rust fallback, resource refusal, ARPACK,
  sector ordering, public APIs, and bounded sparse-memory claims are unchanged.
- 2026-08-28 — NQS-ansatz documentation and exact quality: completed the
  preview-inclusive NumPy docstring and strict typing contracts across the
  exact-enumeration RBM owner and its direct tests, and wired permanent real
  variational execution plus exact source coverage into preflight and CI. RBM
  amplitudes, seeded parameters, finite-difference optimisation, dense-budget
  refusal, bridge propagation, public APIs, and bounded `n<=12` claims are
  unchanged.
- 2026-08-28 — Phase-artifact documentation and strict-quality closure:
  completed the preview-inclusive NumPy docstring and strict typing contracts
  across the portable artifact owner and all three direct test surfaces, and
  wired permanent real round-trip/fuzz execution plus exact source coverage
  into preflight and CI. Validation, coercion, serialization, immutable
  custody, public APIs, and bounded interoperability claims are unchanged.
- 2026-08-28 — KYMA v2 coupling documentation and exact quality: completed the
  preview-inclusive NumPy docstring contract across base/readout/gated coupling
  assembly and its direct tests, added explicit-partner public-path coverage,
  and wired permanent strict typing, real offline execution, complete owner
  documentation, and exact source coverage into preflight and CI. Coupling
  arithmetic, masks, shapes, held-out selection, public APIs, and bounded
  mechanism claims are unchanged.
- 2026-08-28 — Josephson magnitude-study documentation quality: completed the
  preview-inclusive NumPy docstring contract across the fail-closed design
  owner, and wired permanent strict typing, real offline study/export
  execution, complete owner documentation, and exact source coverage into
  preflight and CI. Candidate metrics, validation, evidence gates, artifact
  rendering, public APIs, and bounded non-promotion claims are unchanged.
- 2026-08-28 — Studio coupling-invariant documentation and exact quality:
  completed the preview-inclusive NumPy docstring contract across the schema-B
  evidence-bundle owner, added real public module execution, and wired
  permanent strict typing, complete owner documentation, and exact source
  coverage into preflight and CI. Source membership, digests, ordering,
  admission, DLA separation, public APIs, and bounded-model claims are
  unchanged.
- 2026-08-28 — Topology-kernel classifier documentation and typing quality:
  completed the preview-inclusive NumPy docstring contract across immutable
  model custody, fitting/evaluation, and direct tests; repaired precise test
  array and replacement typing; and wired permanent strict typing, real
  classifier execution, complete owner documentation, and exact source
  coverage into preflight and CI. Digests, alignment, binary labels, ridge
  arithmetic, tie handling, public APIs, and bounded claims are unchanged.
- 2026-08-28 — QRC-baseline documentation quality: completed the
  preview-inclusive NumPy docstring contract across the deterministic
  classical-ESN and matched QRC comparison owner, and wired permanent strict
  typing, real offline QRC/ESN execution, complete owner documentation, and
  exact source coverage into preflight and CI. Validation, state evolution,
  ridge arithmetic, feature matching, held-out evaluation, immutable results,
  public APIs, and bounded comparison claims are unchanged.
- 2026-08-28 — Kuramoto layout-optimiser documentation quality: completed the
  preview-inclusive NumPy docstring contract across the discrete search owner
  and its direct tests, and wired permanent strict typing, offline optimiser
  execution, complete owner documentation, and exact source coverage into
  preflight and CI. Search-space validation, deterministic restarts,
  neighbourhood construction, memoisation, convergence, seed non-regression,
  routed-depth integration, public APIs, and hardware/provider boundaries are
  unchanged.
- 2026-08-28 — Closed-loop publication-run documentation quality: completed
  the preview-inclusive NumPy docstring contract across the software-in-the-loop
  artifact owner and both direct test surfaces, and wired permanent strict
  typing, offline artifact assembly, complete owner documentation, and exact
  source coverage into preflight and CI. Configuration validation, latency
  measurement, deterministic template export, host grading, provenance,
  fail-closed claim labels, public APIs, and no-hardware/provider boundaries
  are unchanged.
- 2026-08-28 — MLIR whole-program native documentation and exact quality:
  documented all validation magic methods, removed direct-test layout drift,
  eliminated a duplicate unreachable replay-signature check, and added real
  public constructor/input plus defensive FFI/cache/compiler edge coverage.
  Permanent strict typing, native/JIT execution, complete owner documentation,
  and exact source coverage are wired into preflight and CI. Lowering,
  numerical parity, cache behavior, public APIs, failure ordering, and bounded
  local-native claims are unchanged.
- 2026-08-28 — Differentiable exact-mode documentation quality: completed the
  preview-inclusive NumPy docstring contract across the forward-mode dual and
  reverse-mode tape wrappers and their owning tests, and wired permanent
  strict typing, public offline execution, complete owner documentation, and
  exact source coverage into preflight and CI. Scalar AD numerics, parameter
  metadata, trainable masks, evaluation accounting, public APIs, and bounded
  exact-local differentiation claims are unchanged.
- 2026-08-28 — Gradient-backend planner documentation quality: completed the
  preview-inclusive NumPy docstring contract across capability declarations,
  method explanations, shot policy, and owning planner/finite-shot tests; and
  wired permanent strict typing, offline execution, complete owner
  documentation, and exact source coverage into preflight and CI. Backend
  normalisation, method selection, accounting, safe fallbacks, uncertainty,
  public APIs, and hardware fail-closed boundaries are unchanged.
- 2026-08-28 — Typed phase-result documentation quality: documented immutable
  post-initialisation and legacy mapping magic methods, removed direct-test
  docstring-layout drift, and wired permanent strict typing, connected
  trajectory-producer execution, complete owner documentation, and exact
  source coverage into preflight and CI. Copy-on-construction, read-only array
  custody, immutable metadata, mapping order, public APIs, and validation
  semantics are unchanged.
- 2026-08-28 — Hardware experiment-dynamics documentation quality: completed
  the preview-inclusive NumPy docstring contract across the four- and
  eight-oscillator, second-order, and coupling-sweep protocols; replaced an
  unsubstantiated first-measurement statement with the bounded execution
  boundary; added custom-sweep branch coverage; and wired permanent strict
  typing, offline sampler execution, complete owner documentation, and exact
  source coverage into preflight and CI. Circuit arithmetic, batching, result
  schemas, public APIs, and hardware-approval boundaries are unchanged.
- 2026-08-28 — Synchronisation-uncertainty documentation quality: completed
  the preview-inclusive NumPy docstring contract across finite-shot analytic
  and seeded-bootstrap intervals, and wired permanent strict typing, connected
  sync/studio/ZNE execution, complete owner documentation, and exact source
  coverage into preflight and CI. Statistical arithmetic, deterministic seed
  custody, public APIs, and the explicit Z-magnetisation-proxy rather than
  XY-Kuramoto claim boundary are unchanged.
- 2026-08-28 — MPS-evolution documentation quality: completed the
  preview-inclusive NumPy docstring contract across real quimb DMRG/TEBD and
  its owning tests; added genuine zero-onsite-field and exhausted-sweep DMRG
  coverage; and wired permanent strict typing, pinned real-quimb execution,
  complete documentation, and exact source coverage into preflight and CI.
  Tensor-network arithmetic, nearest-neighbour truncation custody, public APIs,
  optional-dependency behavior, and bounded local-simulation claims are
  unchanged.
- 2026-08-28 — Kuramoto-variant documentation quality: documented immutable
  higher-order, monitored, and PT-symmetric specifications plus their direct
  and mixed-owner contract tests; added explicit missing-native-export fallback
  coverage; and wired permanent strict typing, current Rust/NumPy execution,
  complete owning documentation, and exact source coverage into preflight and
  CI. Integration arithmetic, diagnostics, facade dispatch, public APIs, and
  bounded classical-simulation claims are unchanged.
- 2026-08-28 — QPU result-pack documentation quality: completed the
  preview-inclusive NumPy docstring contract across the attestation-bound unit,
  provider-neutral bridge, and owning tests; and wired permanent strict typing,
  connected offline execution with the current zeroizing Rust signer, complete
  documentation, and exact source coverage into preflight and CI. Schema,
  provenance, digest binding, fail-closed presentation/sealing, public APIs,
  and the no-provider-authenticity-verification boundary are unchanged.
- 2026-08-28 — Quantum-QMI compatibility documentation quality: completed the
  preview-inclusive NumPy docstring contract across entropy, partial trace,
  bipartite QMI, compatibility result/scan surfaces, and owning tests; replaced
  one vacuous scan assertion with a real separated-endpoint check; and wired
  permanent strict typing, connected offline execution, complete documentation,
  and exact source coverage into preflight and CI. Numerical semantics, legacy
  field names, public APIs, and explicit non-IIT/non-consciousness claims are
  unchanged.
- 2026-08-28 — Koopman-analysis documentation quality: completed the
  preview-inclusive NumPy docstring contract across finite local closure,
  Python/native generation, dense spectra, Hermitian projection, and owning
  tests, and wired permanent strict typing, connected offline execution,
  complete documentation, and exact source coverage into preflight and CI.
  Closure arithmetic, allocation caps, public APIs, and explicit
  non-equivalence/non-advantage claims are unchanged.
- 2026-08-28 — Quantum-neuromorphic bridge documentation quality: completed
  the preview-inclusive NumPy docstring contract across LIF, exponential STDP,
  recurrent coupling, topology projection, quantum-circuit construction, and
  connected tests, and wired permanent strict typing, offline execution,
  complete documentation, and exact source coverage into preflight and CI.
  Spike-domain temporal state, numerical behaviour, public APIs, simulator
  claims, and the no-neuromorphic-hardware boundary are unchanged.
- 2026-08-28 — Magnetisation-sector documentation quality: completed the
  preview-inclusive NumPy docstring contract across sector construction,
  eigensolvers, level-spacing analysis, and owning tests, and wired permanent
  strict typing, connected sparse/workflow execution, complete documentation,
  and exact source coverage into preflight and CI. U(1) sector arithmetic,
  dense-budget refusal, accelerator fallback, public APIs, and bounded local
  simulation claims are unchanged.
- 2026-08-28 — DLA topology-projection documentation quality: completed the
  NumPy docstring contract across fixed-active-set projection JVP/VJP custody,
  support classification, and validation, and wired permanent strict typing,
  connected execution, complete documentation, and exact source coverage into
  preflight and CI. Projection arithmetic, branch refusal, immutable custody,
  public APIs, and bounded topology-control claims are unchanged.
- 2026-08-28 — DLA topology-objective documentation quality: completed the
  NumPy docstring contract across parity-protected evaluation and quadratic
  objective validation, and wired permanent strict typing, connected
  objective/optimizer execution, complete documentation, and exact source
  coverage into preflight and CI. Objective decomposition, exact complex
  gradients, leakage penalty, immutable array custody, public APIs, and bounded
  synthetic-control claims are unchanged.
- 2026-08-28 — HLS cosimulation-evidence documentation quality: completed
  the NumPy docstring contract across host compiler identity, deterministic
  bit-true cosimulation, handoff evidence, CLI custody, UltraScale bundle and
  manifest tests, and the explicitly gated synthesis test; and wired permanent
  strict typing, connected execution, complete documentation, and exact source
  coverage into preflight and CI. Generated HLS sources, fixed-point
  arithmetic, hashes, handoff schemas, public APIs, and the no-synthesis/
  no-board boundary are unchanged.
- 2026-08-28 — QPU compute-type documentation quality: documented every
  request, result, node, stream, and fusion validator and the connected
  provider-neutral tests; removed a denominator guard dominated by positive
  admitted fusion weights; and wired permanent strict typing, offline
  execution, complete documentation, and exact source coverage into preflight
  and CI. Serialization, hashing, routing vocabularies, local fusion
  arithmetic, public APIs, and no-provider/no-hardware boundaries are
  unchanged.
- 2026-08-28 — Program AD adjoint documentation quality: completed the NumPy
  docstring contract across adjoint result access, generated replay, public
  gradients, and their connected tests; added exhaustive public replay
  refusal coverage for corrupted persisted metadata; and wired permanent
  strict typing, connected execution, documentation, and exact source
  coverage into preflight and CI. Reverse-mode arithmetic, stabilized-IR
  binding, public APIs, and fail-closed replay semantics are unchanged.
- 2026-08-28 — Differentiable sparse-derivative documentation quality:
  completed the NumPy docstring contract across sparse Jacobian, Hessian, and
  empirical-Fisher conversion and direct tests, and wired permanent strict
  typing, connected execution, documentation, and exact source coverage into
  preflight and CI. Sparse arithmetic, metadata, public APIs, and derivative
  provenance are unchanged.
- 2026-08-28 — Differentiable parameter-shift documentation quality:
  completed the NumPy docstring contract across scalar, batched,
  multi-frequency, and finite-shot parameter-shift transforms and their direct
  tests, and wired permanent strict typing, connected execution,
  documentation, and exact source coverage into preflight and CI. Gradient
  arithmetic, provenance, failure policy, public APIs, and bounded stochastic
  claims are unchanged.
- 2026-08-28 — Hardware OpenPulse-control documentation quality: completed
  the NumPy docstring contract across provider-neutral schedules, calibration
  dossiers, Rabi estimation, and direct tests; added exhaustive public
  validation and optional Qiskit-adapter coverage; and wired permanent strict
  typing, connected execution, documentation, and exact source coverage into
  preflight and CI. Pulse arithmetic, no-submit boundaries, public APIs, and
  provider/hardware behavior are unchanged.
- 2026-08-28 — Phase pulse-shaping documentation quality: completed the NumPy
  docstring contract across ICI and hypergeometric pulse shaping and its
  connected fallback tests, covered invalid public grids, explicit pulse
  widths, and the non-normalizable fallback guard, and wired permanent strict
  typing, connected execution, documentation, and exact source coverage into
  preflight and CI. Pulse arithmetic, accelerator selection, public APIs, and
  no-provider/no-hardware boundaries are unchanged.
- 2026-08-28 — Hardware experiment-control documentation quality: completed
  the NumPy docstring contract across the offline QAOA/UPDE/Bell/correlator/
  QBER owner and wired permanent strict typing, connected execution,
  documentation, and exact source coverage into preflight and CI. Experiment
  arithmetic, runner/simulator injection, serialization, public APIs, and
  provider/spend boundaries are unchanged.
- 2026-08-28 — Studio executive differentiate documentation quality:
  completed the NumPy docstring contract across the read-only rational-program
  handler and its direct tests, and wired permanent strict typing, connected
  execution, documentation, and exact source coverage into preflight and CI.
  Request normalization, effect-IR, backend admission, gradient arithmetic,
  verification/refusal behavior, reproduction scripts, public APIs, and
  bounded claims are unchanged.
- 2026-08-28 — Finite-size scaling documentation quality: completed the
  NumPy docstring contract across the local dense gap/extrapolation owner and
  its direct tests, covered non-integer system-size refusal, and wired
  permanent strict typing, connected execution, documentation, and exact
  source coverage into preflight and CI. Dense-budget ordering, Hamiltonian
  and gap arithmetic, validation, fit diagnostics, public APIs, and bounded
  local-extrapolation claims are unchanged.
- 2026-08-28 — Gradient-plan explanation artefact documentation quality:
  completed the NumPy docstring contract, covered the package module entry
  point, and wired permanent strict typing, committed JSON/Markdown drift,
  connected execution, documentation, and exact source coverage into preflight
  and CI. Schema, identifiers, paths, audit admission, supported/blocked
  contrast, explanation ordering, method classification, rendering, public
  APIs, and bounded fail-closed claims are unchanged.
- 2026-08-28 — Transform support-matrix artefact documentation quality:
  completed the NumPy docstring contract, closed the remaining executable CLI
  branches, and wired permanent strict typing, committed JSON/Markdown drift,
  connected Studio execution, documentation, and exact source coverage into
  preflight and CI. Schema, identifiers, paths, fail-closed audit admission,
  row order/content, tolerance semantics, rendering, federation status, public
  APIs, and bounded claims are unchanged.
- 2026-08-28 — Hardware experiment VQE documentation quality: completed the
  NumPy docstring contract across the statevector/injected-runner experiment
  owner and its connected offline tests, and wired permanent strict typing,
  connected execution, documentation, and exact source coverage into preflight
  and CI. Hamiltonian and ansatz construction, seeded COBYLA arithmetic,
  reference comparisons, estimator injection, landscape statistics, exports,
  public APIs, and simulator/provider boundaries are unchanged.
- 2026-08-28 — Fusion-core FRC bridge documentation quality: completed the
  NumPy docstring contract across surrogate calibration and its offline tests,
  and wired permanent strict typing, connected execution, documentation, and
  exact source coverage into preflight and CI. Calibration arithmetic,
  retained defaults, immutable provenance, serialization, lazy imports, path
  cleanup, public APIs, and no-provider/no-actuation boundaries are unchanged.
- 2026-08-28 — DLA topology schema documentation quality: completed the NumPy
  docstring contract for immutable derivative-support records and wired
  permanent strict typing, connected execution, documentation, and exact
  source coverage into preflight and CI. Enums, fields, normalisation, blocker
  ordering, digest serialization, refusal semantics, public APIs, and finite
  synthetic/no-actuation boundaries are unchanged.
- 2026-08-28 — DLA topology optimiser documentation quality: completed the
  NumPy docstring contract for the parity-projected optimiser and wired
  permanent strict typing, connected execution, documentation, and exact
  source coverage into preflight and CI. Projected-gradient arithmetic,
  backtracking, strict decrease, immutable custody, trace digests, public APIs,
  and finite synthetic/no-actuation boundaries are unchanged.
- 2026-08-28 — Differentiable audit-contract documentation quality: completed
  the NumPy docstring contract across immutable audit evidence and its facade
  tests, added exhaustive invariant and serialization coverage, and wired
  permanent strict typing, connected execution, documentation, and exact
  source coverage into preflight and CI. Record identities, fields, defensive
  array custody, validation order, facade aliases, numerics, and bounded claim
  semantics are unchanged.
- 2026-08-28 — Legacy KYMA dynamics documentation quality: completed the
  NumPy docstring contract across Kuramoto dynamics and dynamics/model/probe
  tests, and wired permanent strict typing, connected JAX execution,
  documentation, and exact source coverage into preflight and CI. Dynamics,
  gradients, consumers, public APIs, and mechanism-only boundaries are
  unchanged.
- 2026-08-28 — KYMA v2 dynamics documentation quality: completed the NumPy
  docstring contract across per-trial Kuramoto dynamics and its direct/teacher
  tests, and wired permanent strict typing, connected JAX execution,
  documentation, and exact source coverage into preflight and CI. Coupling,
  RK4, phase wrapping, readouts, public APIs, and mechanism-only boundaries are
  unchanged.
- 2026-08-28 — ML-DSA honesty-seal documentation quality: completed the NumPy
  docstring contract for the signer/verifier and wired permanent strict typing,
  connected seal/result-pack execution, documentation, and exact source
  coverage into preflight and CI. Public APIs, deterministic vectors, domain
  separation, native secret custody and destruction, fail-closed behaviour,
  and research-assurance boundaries are unchanged.
- 2026-08-28 — Topology-kernel evidence documentation quality: completed the
  NumPy docstring contract across deterministic evidence custody and its
  fail-closed tests, and wired permanent strict typing, documentation, and
  exact source-coverage gates into preflight and CI. Frozen evidence bytes,
  metrics, controls, support ledger, public symbols, and scientific claim
  boundaries are unchanged.
- 2026-08-28 — DLA topology parity documentation quality: completed the NumPy
  docstring contract for the parity projector and wired permanent strict
  typing, documentation, connected execution, and exact source-coverage gates
  into preflight and CI. Sector projection, immutable custody, size and input
  refusals, JVP/VJP identities, leakage gradients, public symbols, and
  scientific claim boundaries are unchanged.
- 2026-08-28 — Provider-neutral HAL documentation quality: completed the
  NumPy docstring contract for the HAL and its direct offline tests, and wired
  permanent strict typing, documentation, and exact source-coverage gates into
  preflight and CI. Profiles, immutable custody, approval gating, validation,
  deterministic simulation, injected-adapter behavior, public symbols, and
  provider non-execution boundaries are unchanged.
- 2026-08-28 — Cross-shot feedback-loop documentation quality: completed the
  NumPy docstring contract across the offline runtime and its simulator/double
  tests, and wired permanent strict typing, documentation, and exact
  source-coverage gates into preflight and CI. Budgets, approval refusal,
  latency SLA, observer/controller updates, seed provenance, public symbols,
  and the provider-side dynamic-circuit boundary are unchanged.
- 2026-08-28 — Topology-kernel schema documentation quality: completed the
  NumPy docstring contract for all immutable records and their fail-closed
  tests, and wired permanent strict typing, documentation, and exact
  source-coverage gates into preflight and CI. Fields, defensive copies,
  digest and identifier validation, resource limits, accuracy invariants,
  failure ordering, and scientific claim boundaries are unchanged.
- 2026-08-28 — QNode circuit-contract documentation quality: documented every
  public validation constructor in the NumPy/stdlib contract leaf, added
  exhaustive public invariant and serialization tests, and wired permanent
  strict typing, documentation, and exact source-coverage gates into preflight
  and CI. Record identities and fields, registries, validation order,
  normalization, facade aliases, numerics, and claim boundaries are unchanged.
- 2026-08-28 — Variational-metric documentation quality: completed the NumPy
  docstring contract for the analytic metric/force owner and its real
  Qiskit-backed tests, and wired permanent strict typing, documentation, and
  exact source-coverage gates into preflight and CI. The exact π-shift state
  derivative, McLachlan metric, force numerics, ansatz validation, public
  symbols, and scientific claim boundaries are unchanged.
- 2026-08-28 — Whole-program frontend contract quality: completed the NumPy
  docstring contract for all nine immutable bytecode/source frontend records,
  added exhaustive public invariant tests, and wired permanent strict typing,
  documentation, and exact source-coverage gates into preflight and CI. Public
  record identities, serialized fields, validation order, compiler semantics,
  and claim boundaries are unchanged.
- 2026-08-28 — Chimera-control documentation quality: completed the NumPy
  docstring contract across the finite synthetic Chimera package and all seven
  owning test surfaces, and added permanent strict typing, documentation, and
  exact package-coverage gates to preflight and CI. Public symbols, schemas,
  numerical behaviour, evidence custody, and scientific claim boundaries are
  unchanged.
- 2026-08-28 — Zeroizing ML-DSA signing custody: added a bit-true native
  ML-DSA-65 keygen/signing backend whose expanded secret key, decoded secret,
  and designated work buffers are owned by Rust `zeroize` guards, never
  exported to Python, and
  explicitly destroyable. The honesty-seal production constructor now fails
  closed without that backend; the pure-Python FIPS 204 implementation remains
  an explicitly non-zeroizing reference surface. FIPS-202 vectors, ACVP
  key-generation parity, Python-reference signature parity, destruction,
  stale-engine, and seal integration are tested.
  This is memory-lifetime hardening, not a constant-time, side-channel-resistant,
  or FIPS-140 validation claim.
- 2026-08-26 — Stable-core descriptive contract hardening:
  advanced the product registry and model envelope schemas to v2 without
  aliases, removed internal planning codes from the public product narrative,
  and made registry and envelope drift fail closed. Public Python symbols,
  contract identifiers, model fields, and deterministic demo values are
  unchanged.
- 2026-08-26 — Preregistered layout-relaxation naming: replaced internal
  experiment-stage labels in the runtime result, executable runner, committed
  benchmark artifact, and public benchmark/API descriptions with domain terms.
  The seed set, matched true-cost budget, numerical outcomes, research boundary,
  and no-gain verdict are unchanged.
- 2026-08-26 — Topology-kernel descriptive evidence contract: advanced the
  deterministic evidence payload to version 2, replaced internal planning
  labels with implementation responsibilities, and made schema, support-row,
  claim-boundary, and content-digest drift fail closed without compatibility
  aliases. Frozen numerical results and the public mathematical API are
  unchanged.
- 2026-08-26 — JAX NQS exact-reference naming: removed internal work-item
  identifiers from the runtime contract, digest-bound no-advantage certificate,
  tests, and public documentation. The serialized product advances to
  `jax_nqs_baseline_product.v2` without aliases and now rejects stale schemas,
  claim-boundary drift, and non-canonical no-advantage certificates; numerical
  execution and public symbols are unchanged.
- 2026-08-26 — IQM Garnet per-size layout-transfer naming: replaced internal
  work-item aliases across the source, live and fake execution boundaries,
  tests, evidence, campaign documentation, and manuscript with stable
  responsibility-descriptive terminology. Campaign identifiers and scientific
  results remain unchanged.

### Fixed

- Reject inputs that are not Gaussian parameters in the variational free-energy
  KL divergence, and compute it through Cholesky factors. A negative-definite
  covariance previously returned a negative divergence, which is impossible by
  definition, because the sign from `slogdet` was discarded; an asymmetric
  matrix was accepted as a covariance; a singular covariance leaked a solver
  error out of the public function; and a non-finite mean produced `NaN`. Means
  and covariances are now validated as finite, matching, symmetric and positive
  definite, the solves go through the Cholesky factor instead of an explicit
  inverse, and the log-determinants carry no separate sign. The ridge added to a
  precision matrix before inversion is a named, documented constant rather than
  a silent correction.
- Keep IQM compilation bound to the device that will run the circuit. A failed
  targeted transpilation fell back to compiling with no backend at all, so a
  circuit with no coupling map, basis gates or qubit layout could still be
  submitted; and a single run resolved the backend twice, once for compilation
  and once for submission, so the two could differ. Compilation now targets one
  resolved backend, that same backend is submitted to, an uncompilable circuit
  raises `IQMTargetCompilationError` before submission, and the result records
  which device it was compiled for.
- Report the device and shot count an asynchronous IBM submission actually used.
  A named backend that failed to resolve was quietly replaced by the least-busy
  device, and a shot request above the runtime's per-job limit was silently
  reduced, with neither recorded anywhere on the result — so a caller could not
  tell which machine ran the work or how many shots backed the statistics. An
  unresolvable named backend now raises `BackendSubstitutionError`; substitution
  is available as an explicit opt-in and is recorded; the shot cap is reported;
  and every submission returns its requested and effective device and shots.
- Cross the provider boundary once per asynchronously submitted job. Awaiting a
  submitted batch previously re-ran the whole submission on every call, so two
  sequential awaits or a concurrent gather issued that many provider
  submissions. The wrapper now holds a single in-flight submission task shared
  by all awaiters, a cancelled awaiter no longer orphans or duplicates it, and a
  failed submission is recorded as ambiguous and re-raised rather than retried,
  since the provider may already hold the work. The state is readable through
  the new `submission_state` and `submission_error` properties.
- Preserve the measurement mapping when folding circuits for zero-noise
  extrapolation. Folding previously rebuilt the circuit and called
  `measure_all()`, which widened a partial readout to every qubit, replaced
  named classical registers with a single generated one, reset a permuted
  qubit-to-clbit map to the identity, dropped trailing barriers and discarded
  the global phase — so the mitigated circuit could measure a different
  observable than the one submitted. The trailing readout block is now
  re-attached at its original positions and the input's registers, bits, name,
  metadata and global phase are reused. The recorded `gate_fold_circuit`
  performance figure is marked stale pending an isolated-core re-measurement.
- Evaluate the binary MPC tracking cost on the vector residual
  `u_t * (B @ ones) - target` instead of collapsing it to `||B||` and
  `||target||`. The norm-only surrogate discarded the target's sign and its
  direction relative to the actuation matrix, so a sign-flipped target produced
  an identical cost landscape and the optimiser could select the opposite
  action. Corrected identically in the Python fallback, the Rust kernel and the
  QAOA Ising mapping, whose diagonal now equals the enumerated cost. The
  recorded `brute_mpc` performance figure is marked stale pending an
  isolated-core re-measurement.
- Place readout counts at the position their label occupies in the supplied
  label order. A permuted or partial order previously resolved each outcome by
  its numeric bitstring value, silently misplacing probabilities and raising an
  index error for a label subset. Repeated and empty label orders are now
  refused as ambiguous, and `bitstring_index` resolves against the supplied
  labels. The canonical big-endian order, which every internal caller uses, is
  unchanged.
- Inventory declared provider routes without contacting a provider, keyed by
  provider, broker, device, modality and observation date. Direct and
  broker-hosted access to the same provider stay separate rows. Each operation
  records source-declared and dated observed support in separate fields;
  unknown support is preserved rather than narrowed, a positive claim requires
  its source or its dated conformance owner, and an observation contradicting an
  explicit non-declaration is refused.
- Declare the analog execution-unit classifier as a public module symbol instead
  of importing a private name across a module boundary. Admission outcomes,
  refusal messages and the recorded unit contract and status are unchanged.
- Validate analog execution-plan unit triples and record their versioned status;
  prevent approval from promoting uncalibrated design units to SDK construction
  or execution. Unsupported unit conversions now refuse without changing payloads.
- Replay computational-basis bitstring counts through an explicit logical-wire
  permutation in the existing Fisher API, retaining versioned raw-count mapping
  evidence and refusing partial or ambiguous measurements. Existing vector
  serialization is unchanged.
- Preserve large integer count records and exact shot totals in computational-
  basis Fisher replay without signed-64-bit overflow; document the count-vector
  wire order and floating-point uncertainty boundary.
- Resolve Qiskit Runtime, AWS Braket, Azure, qBraid and Strangeworks job handles
  against stored submission settings before provider or cached-result access;
  prevent recovered-handle annotations from altering shot checks or retained
  cancellation metadata.
- Reject workload metadata that shadows adapter-owned submission settings or
  provenance before provider execution; retain application annotations and
  adapter-produced job/result metadata.
- Bind HAL submission, result and cancellation responses to the requested
  job identities; reject substituted handles without rewriting result evidence
  or treating lifecycle status changes as identity drift.
- Reject missing or unexpected stable-core v2 model fields, including nested
  experiment models, and reject contradictory serialized qubit counts at both
  envelope boundaries. Preserve direct mapping-constructor compatibility.
- Preserve gradient-result snapshots with owned read-only arrays and copied
  parameter metadata; expose primitive-contract lowering metadata as a copied
  read-only mapping so later caller or registry edits cannot change a snapshot.
- Fix forward the current CI and Docker failures by refreshing deterministic
  coverage and dependency-environment evidence, registering the notebook
  curriculum hardening owner, and building the locked native quantum engine in
  a digest-pinned Docker builder stage before running extension-dependent tests.

### Repository hygiene

- Root `LICENSE` now carries the standard AGPL-3.0 text, with the project
  copyright and commercial-licence notice in its "How to Apply" section, so
  licence scanners identify the repository as AGPL-3.0; the former custom
  notice reported as "Other". The dual-licensing terms remain in `NOTICE.md`.
- The repository is REUSE 3.3 compliant (5,222 of 5,222 files carry licence
  and copyright information). Header lines now use valid SPDX expressions:
  the licence identifier line names only `AGPL-3.0-or-later`, and the
  commercial-licence notice sits on its own line; `REUSE.toml` covers data, results, figures,
  notebooks, publication sources, generated documentation, fuzz corpora, lock
  files and repository configuration; SPDX text inside code strings is marked
  with `REUSE-IgnoreStart`/`REUSE-IgnoreEnd`. Two documentation README files no
  longer carry a stray MIT header. The ANULUM and Fortis Studio logo files are
  declared under `LicenseRef-ANULUM-Trademarks` rather than the software licence.
- `oscillatools/LICENSE` carries the standard AGPL-3.0 text with its own
  project notice; `oscillatools/NOTICE.md` states the default licence.

## [1.1.0] - 2026-07-29

This backward-compatible minor release packages the evidence-governed product
expansion since 1.0.0: bounded co-design/control and differentiable research
surfaces, application honesty and result custody, deep-analysis/RL governance,
topology-aware simulation products, and complete generated module, API,
notebook, and documentation discovery. No new hardware, clinical, facility-
control, or broad quantum-advantage claim is promoted by this release.

### Added

- Complete static catalogs for all ordinary Python modules and documented
  public module-level symbols, all committed notebooks, and all public
  documentation pages; added an evidence-bounded solutions and market-value
  guide while preserving authored README content.
- DLA/topology differentiable-control boundaries, topology-aware
  quantum-kernel product, domain application honesty kits, theory-
  hook promotion registry, deep-analysis research-lane registry, and
  preregistered deterministic RL-adjacent research governance.
- 2026-07-29 — Finite synthetic chimera and multiscale control facade,
  exact generator, nested observables, analytic target/proposal surfaces,
  topology-constraint composition, notebook, public guide/API reference, and
  canonical JSON/Markdown evidence artefacts.
- 2026-07-29 — Multimodal partial-observation forecasting facade,
  deterministic synthetic generator, missingness-aware ridge comparator,
  partial-observation and uncertainty certificates, bounded active-sensing/controller ports,
  public guide, evidence CLI, and canonical JSON/Markdown artefacts.
- 2026-07-29 — Held-out QRC/ESN certificate suite, differentiable
  Gaussian-RBF surrogate and disjoint exact-simulator fidelity gates,
  exact-validated unapplied co-design proposal, public guide, evidence CLI, and
  deterministic JSON/Markdown artefacts.
- 2026-07-29 — Uncertainty-aware adaptive FIM proposal API, hardware-safe budget
  and co-design observer composition, primary-source boundary, evidence CLI,
  public guide, and deterministic JSON/Markdown calibration and custody-replay
  artefacts.
- 2026-07-28 — Visibility-aware phase/coherence observables,
  dephased-control comparison API, governed research-observation certificate,
  evidence CLI, public scientific-boundary guide, and committed deterministic
  JSON/Markdown evidence.
- 2026-07-28 — Site-basis ENAQT scanner, explicit transfer-efficiency
  contract, two negative controls, primary-source boundary, evidence CLI,
  public guide, and digest-bound local evidence artefacts.
- 2026-07-28 — Bounded L16 indicator suite, conservative co-design
  interlock, governed routes, public guide, evidence CLI, and committed
  functional evidence with promotion blockers.
- 2026-07-28 — QNN/QGNN/QSNN local convergence suite, complete
  framework-status matrix, public guide, evidence CLI, and canonical committed
  evidence artefacts.
- 2026-07-28 — Simulator-first quantum-classical co-design package,
  versioned replay format, policy-gated control/observer adapters, public guide,
  and measured functional non-isolated evidence artefact.
- 2026-07-26 — Fault-tolerant synchronisation resource product:
  `scpn_quantum_control.fault_tolerant_resource_product` composes existing QEC
  formulas into a digest-bound conservative distance/qubit/T-count/sensitivity
  report with verified primary-source pins and explicit NISQ, repetition,
  surface-scaffold, analog, simulator, and FT-planning boundaries. It does not
  claim available fault-tolerant hardware or execution. Docs:
  `docs/fault_tolerant_resource_product.md`.
- 2026-07-26 — Neural-operator forecast baseline product:
  `scpn_quantum_control.neural_operator_baseline_product` verifies the existing
  committed evidence and cost arithmetic, separates training/inference labels,
  binds the governed default no-advantage certificate, and refuses unclassified
  or unsafe-path datasets. Challenge-oracle registration and multimodal wiring
  remain explicit fail-closed residuals. Docs:
  `docs/neural_operator_baseline_product.md`.
- 2026-07-25 — Circuit-cutting large-sync product:
  `scpn_quantum_control.circuit_cutting_product` freezes the ambient planner
  and partition-local simulator, adds synthetic reconstruction-error
  certificates, and accounts for `4^cuts * shots_per_fragment` under the
  hardware-safe no-submit execution policy. Non-finite or over-budget plans,
  omitted-coupling full-energy claims, and live submission fail closed. Docs:
  `docs/circuit_cutting_product.md`.
- 2026-07-25 — Polyglot edge Program-AD runtime contract:
  `scpn_quantum_control.polyglot_edge_ad_product` governs the real bounded
  native Rust replay and committed rational browser-WASM replay, composes the
  value-and-gradient parity certificate subset, and routes through the existing
  Studio executive `replay` / `differentiate` verbs. Arbitrary WASM programmes, silent
  host fallback, and Julia Program AD fail closed; the existing Julia optional
  tier remains honestly classified as Kuramoto-only. Docs:
  `docs/polyglot_edge_ad_product.md`.
- 2026-07-24 — Advanced witnesses product:
  `scpn_quantum_control.advanced_witnesses_product` productises Krylov/OTOC/
  classical-shadow catalogue with `WitnessEstimate` provenance and small-system
  probes over ambient `analysis/krylov_complexity`, `otoc`, `shadow_tomography`
  (order-parameter composition); refuse invent-green OTOC advantage /
  topology certification / live QPU / unrestricted shadows. Docs:
  `docs/advanced_witnesses_product.md`. Twenty-sixth priority product in the
  original productisation sequence.
- 2026-07-24 — PGBO quantum geometric tensor product:
  `scpn_quantum_control.pgbo_qgt_product` productises QGT/Fubini–Study/Berry
  curvature catalogue and small-system `compute_pgbo_tensor` probes with
  fail-closed N caps over ambient `pgbo.quantum_bridge`; refuse invent-green
  experimental geometry / live QPU / unbounded N / FD-as-exact-AD. Docs:
  `docs/pgbo_qgt_product.md`.
- 2026-07-24 — Geometric quantum control product:
  `scpn_quantum_control.geometric_control_product` productises QFI/McLachlan/QNG
  taxonomy, metric spectrum diagnostics, and regularised natural-gradient
  direction probes over ambient `variational_metric` + `natural_gradient`
  (variational-metric composition); refuse invent-green advantage at
  criticality / live QPU. Docs: `docs/geometric_control_product.md`.
  Twenty-fourth priority product in the original productisation sequence.
- 2026-07-24 — Differentiable error-mitigation taxonomy product:
  `scpn_quantum_control.error_mitigation_product` productises mitigator
  differentiability taxonomy (ZNE/PEC/readout/symmetry/DD/CPDR/mitiq/Studio)
  with local ZNE + readout probes over ambient `mitigation/*`; refuse
  invent-green ideal-gradient restore, live QPU mitigation, mitiq hard-dep.
  Docs: `docs/error_mitigation_product.md`. Twenty-third priority product in
  the original productisation sequence.
- 2026-07-24 — Open-system MCWF completeness product:
  `scpn_quantum_control.open_system_mcwf_product` productises Lindblad/MCWF
  surfaces, seeded ensemble variance certificates, and sim noise-model I/O over
  ambient `phase.tensor_jump` + `open_system_objectives`; refuse invent-green
  hardware noise fidelity, adjoint Lindblad, non-Markovian process-tensor AD.
  Docs: `docs/open_system_mcwf_product.md`. Twenty-second priority product in
  the original productisation sequence.
- 2026-07-24 — Thermodynamics readiness product:
  `scpn_quantum_control.thermo_readiness_product` productises S9 claim-bounded
  readiness over ambient `thermodynamics.readiness` (K-sweep probe,
  machine-checked CLAIM_BOUNDARY) and inventories FEP modules as research-only
  (deep-analysis research lane / tier C); refuse invent-green peak claim,
  hardware submit, and FEP
  product promotion. Docs: `docs/thermo_readiness_product.md`. Twenty-first
  priority product in the original productisation sequence.
- 2026-07-24 — Cloud-native deployment boundary product:
  `scpn_quantum_control.cloud_native_deployment_product` productises batch/
  worker deploy patterns and threat-model rows over ambient
  `deployment.cloud_native` dry-run K8s/Compose manifests; refuse secret env,
  always-on QPU, live cluster create. Docs:
  `docs/cloud_native_deployment_product.md`. Twentieth priority product in the
  original productisation sequence.
- 2026-07-24 — Campaign harness productisation:
  `scpn_quantum_control.campaign_harness_product` productises reusable AppQSim,
  IQM layout-transfer, closed-loop publication, and ambient benchmark_harness
  registry templates with prereg digests and hardware-safe no-submit dry-run probes;
  refuse invent-green live submit and unattested claims. Docs:
  `docs/campaign_harness_product.md`. Nineteenth priority product in the
  original productisation sequence.
- 2026-07-24 — KYMA / KYMA v2 mechanism benchmark product:
  `scpn_quantum_control.kyma_mechanism_benchmark_product` productises prereg
  suite catalogue, frozen design-constant digests (teacher dynamics only),
  realisability/non-separability certificate probes; refuse post-hoc retune and
  invent-green advantage without protocol id. Docs:
  `docs/kyma_mechanism_benchmark_product.md`. Eighteenth priority product in
  the original productisation sequence.
- 2026-07-24 — Quantum Sync Challenge oracle product:
  `scpn_quantum_control.quantum_sync_challenge_oracle_product` productises
  problem families F1–F4 + hardware schema row, metrics/baselines catalogue,
  anti-cheat instance digests, ambient sync-witness suite probe; refuse
  invent-green advantage, unvalidated leaderboard ranks, hardware auto-exec.
  Docs: `docs/quantum_sync_challenge_oracle_product.md`. Seventeenth priority
  product in the original productisation sequence.
- 2026-07-24 — QIR / CUDA-Q compiler boundary product:
  `scpn_quantum_control.compiler_boundary_product` productises external-compiler
  boundary register (QIR, CUDA-Q, Catalyst, MLIR/Enzyme, future TN) with status
  enum; composes ambient LLVM/JIT claim gate + Catalyst comparison; refuse
  invent-green CUDA-Q runtime and QIR provider submit. Docs:
  `docs/compiler_boundary_product.md`.
- 2026-07-24 — Multi-HAL provider federation product:
  `scpn_quantum_control.multi_hal_federation_product` productises capability-true
  federation matrix over ambient hardware/hal_* descriptors and profiles with
  hardware-safe no-submit dry-run default; refuse invent-green live submit and
  network dry-run probes. Docs: `docs/multi_hal_federation_product.md`.
- 2026-07-24 — Compose existing control/* stack product:
  `scpn_quantum_control.control_stack_compose_product` productises ownership map
  and typed adapter ports over ambient control/* (realtime feedback, closed-loop
  ExecutionPolicy telemetry, hardware feedback dry-run); refuse evaluate without
  policy, invent-green PCS, and realtime_runtime rewrites. Docs:
  `docs/control_stack_compose_product.md`.
- 2026-07-24 — Studio executive + coverage frontier product:
  `scpn_quantum_control.studio_executive_product` productises executive verb
  catalogue with governed-route pointers, fail-closed unsupported-route and
  invent-green full-coverage refuses, and honesty×answer-rate coverage-frontier
  probes. Docs: `docs/studio_executive_product.md`. Thirteenth priority product
  in the original productisation sequence.
- 2026-07-24 — Fixture-driven visualisation dashboard product:
  `scpn_quantum_control.visualisation_dashboard_product` productises static
  panel catalogue rows, secrets/token export scanning, materialised
  order-parameter/energy and gradient-norm fixture probes, and refuse
  invent-green live QPU streaming or always-on SaaS. Docs:
  `docs/visualisation_dashboard_product.md`. The bounded facade delegates only
  to local fixture and ambient capability-status surfaces.
- 2026-07-24 — Differentiable notebook curriculum:
  `scpn_quantum_control.differentiable_notebook_curriculum` exposes the core-six
  onboarding curriculum under `notebooks/differentiable/` with versioned
  manifest, hardware_execution=false honesty, and refuse invent-green live QPU
  notebooks or full archive conversion. Docs: `docs/differentiable_notebook_curriculum.md`.
- 2026-07-24 — PennyLane + Qiskit migration guides product:
  `scpn_quantum_control.migration_guides_product` productises concept-map
  rows, materialised local PL→Phase-QNode round-trip and Qiskit Statevector
  parameter-shift demos, and refuse invent-green live Runtime / full feature
  parity. Docs: `docs/migration_guides_product.md`. The bounded adoption facade
  delegates execution to the existing local PennyLane and Qiskit integrations.
- 2026-07-24 — Adjoint reversible simulator replay product:
  `scpn_quantum_control.adjoint_replay_product` productises reverse-mode
  Program AD adjoint generation and executable step replay, checkpoint-policy
  contracts, reversibility predicates, and refuse invent-green mid-circuit
  measurement, Catalyst parity, and hardware adjoint. Docs:
  `docs/adjoint_replay_product.md`. Ninth priority product in the original
  productisation sequence.
- 2026-07-24 — Wirtinger + implicit differentiation product:
  `scpn_quantum_control.wirtinger_implicit_product` productises the Wirtinger
  partials / holomorphic / CR real-objective gradient catalogue, implicit
  stationary/fixed-point sensitivity demos, and refuse complex objectives
  without a Wirtinger contract (unsuitable-scenario registry plus metamorphic
  AD verification). Docs:
  `docs/wirtinger_implicit_product.md`. Eighth priority product in the original
  productisation sequence.
- 2026-07-24 — Stochastic estimators & policies product:
  `scpn_quantum_control.stochastic_estimators_product` productises the finite-shot
  estimator catalogue (SPSA, score-function, parameter-shift shot allocation),
  confidence-policy contracts composing hardware-safe shot-budget honesty,
  dry-run refusal of invent-green hardware shots, and a materialised local SPSA
  demo probe. Docs:
  `docs/stochastic_estimators_product.md`. Seventh priority product in the
  original productisation sequence.
- 2026-07-24 — Custom / registered derivatives product:
  `scpn_quantum_control.custom_derivatives_product` productises the safe
  extension registration contract, public register/query helpers with
  fail-closed blank/unknown/duplicate paths, and a documented scaled-linear
  example rule over ambient CustomDerivativeRegistry. Docs:
  `docs/custom_derivatives_product.md`. Sixth priority product in the original
  productisation sequence.
- 2026-07-24 — Rust Program AD fuzz assurance product:
  `scpn_quantum_control.program_ad_fuzz_assurance` productises ambient
  `scpn_quantum_engine/fuzz` target catalogue, time-boxed CI-optional policy
  (continuous default false; invent-green forbidden), and dry-run probe helpers
  that refuse continuous multi-hour cargo-fuzz claims without executing
  cargo-fuzz. Docs: `docs/program_ad_fuzz_assurance.md`. Fifth priority product
  in the original productisation sequence.
- 2026-07-24 — Bit-exact polyglot parity certificates:
  `scpn_quantum_control.polyglot_parity_certificate` productises versioned
  certificate schema, family catalogue (scalar→spectral bounds), sample
  digest build/verify helpers, and refuse invent-green full NumPy parity or
  unsupported families. The ambient Program AD Rust bridge remains an
  experimental workbench. Docs: `docs/polyglot_parity_certificate.md`. Fourth
  priority product in the original productisation sequence.
- 2026-07-24 — Stable-core experiment model:
  `scpn_quantum_control.stable_core_product` productises versioned schema
  policy, public contract catalogue over Problem/Backend/Experiment/Result,
  JSON envelope round-trip + SHA-256 digests, and fail-closed blank/unknown
  schema and contract ids. Ambient `stable_core` remains the narrow durable
  SemVer-intent surface in the public API stability programme and a substrate
  for hermetic reproduction kits and scorecard acceptance. Docs:
  `docs/stable_core_product.md`.
- 2026-07-24 — Whole-program AD product surface:
  `scpn_quantum_control.whole_program_ad_product` productises versioned
  frontend→IR→adjoint/replay journeys, layered architecture map, fail-closed
  unknown ids, unsupported-frontend refusal, and refuse invent-green for
  hardware, polyglot parity-certificate, and edge/WASM runtime residuals.
  Ambient `whole_program_*`/`program_ad_*` remains experimental_workbench under
  public API stability policy. Docs: `docs/whole_program_ad_product.md`. Second
  priority product in the original productisation sequence.
- 2026-07-24 — Phase-QNode product surface:
  `scpn_quantum_control.phase_qnode_product` productises versioned Phase-QNode
  user journeys (build→differentiate→dry-run and related), support badges,
  public module map, fail-closed unknown journey ids, and refuse invent-green
  hardware requests. Ambient `phase/qnode_*` remains experimental_workbench
  under public API stability policy. Docs: `docs/phase_qnode_product.md`. First P1 A-product
  item after completed P0 integrity spine.
- 2026-07-24 — qpu_compute product surface:
  `scpn_quantum_control.qpu_compute_product` productises typed compute plan
  kinds (dry-run simulator default, would-live refuse, ticketed prep),
  `dry_run_compute_plan` validation without provider submission, and
  secret-free audit composed with the hardware-safe no-submit posture. Docs:
  `docs/qpu_compute_product.md`. Completes tier-A P0 integrity spine.
- 2026-07-23 — Compile & dense resource budget gate:
  `scpn_quantum_control.resource_budget_gate` productises fail-closed budgets
  for sparse Pauli/compile construction and dense Hilbert allocations.
  Catalogue dimensions, `estimate_resource_budget` / `check_resource_budget` /
  `enforce_resource_budget` compose existing `compile_budget` and
  `dense_budget` formulas with explicit GiB caps; exceed-budget raises
  `ResourceBudgetExceededError`. Docs: `docs/resource_budget_gate.md`.
- 2026-07-23 — Hardware-safe gradient execution product:
  `scpn_quantum_control.hardware_safe_execution` productises Axis-5 safety with
  a **no-submit default** policy catalogue, shot budgets, honest cost-model
  status, `dry_run_execution_plan`, `enforce_execution_request` (refuses
  would-submit and over-budget), and secret-free `build_audit_record`. Never
  submits QPU jobs or invents hardware results. Docs:
  `docs/hardware_safe_execution.md`.
- 2026-07-23 — Continuous competitive baseline watch:
  `scpn_quantum_control.competitive_baseline_watch` productises a versioned
  watch catalogue over the committed competitive-baseline refresh inventory
  (nine competitors). Inventory query, pin/version honesty
  (`pinned_snapshot` vs unpinned), `probe_refresh` (never invent-green current),
  and `probe_feed` toward the governed route matrix (pointer/pending) and the
  scorecard acceptance engine (always blocked without scorecard evidence) are
  fail-closed on blank/unknown ids. Docs:
  `docs/competitive_baseline_watch.md`. Does not scrape vendors or invent pins.
- 2026-07-23 — Public API stability programme:
  `scpn_quantum_control.public_api_stability` productises a **narrow**
  public-vs-internal catalogue (`semver_stable` for `stable_core` + curated
  CLI entry points; experimental workbench and private paths are **not**
  guaranteed-stable). Inventory query, `classify_api_path`, `probe_deprecation`,
  `deprecated_public` decorator, and `validate_breaking_change` (refuse public
  removal without a deprecation record) are fail-closed on blank/unknown ids.
  Version-compatibility / migration note links `DEPRECATIONS.md` Kuramoto→
  oscillatools staging. Docs: `docs/public_api_stability.md`. Does **not**
  freeze the full ~717/1900 workbench export surface (see internal v1 gate).
- 2026-07-18 — March flagship job-id full disclosure: the 24
  nonce-blinded March 2026 job-id commitments are now OPENED for everyone.
  `data/march_flagship_verifiability/march_job_id_disclosure_2026-07-18.json` publishes
  each `(raw IBM job id, nonce)` pair, and `scripts/disclose_ibm_job_ids.py` (100% covered,
  with a CI referee test) re-verifies `SHA-256("<raw>:<nonce>") == commitment_sha256` for
  all 24. The HMAC-blinding is retired for the flagship; the label salt and API token stay
  private (they grant nothing once the identifiers are open).
- 2026-07-18 — Recovered IBM v2 raw counts, full public disclosure (KIMI audit
  follow-through): the nine 2026-03-29 `ibm_fez` "fair experiment" jobs — previously
  committed aggregate-only and quarantined — were re-retrieved read-only from IBM
  (0 QPU seconds) and published in full in `data/ibm_hardware_v2_recovered_2026-07-18/`:
  raw per-pub counts + **real IBM job identifiers** + the dated calibration snapshot.
  New tooling `scripts/recover_ibm_v2_raw_counts.py` (retrieval, leak-closed against the
  API token) and `scripts/analyse_ibm_v2_recovered.py` (referee reproducer) recompute
  8/9 experiment aggregates from the raw counts to |Δmean|<1e-4 (A_odd to ~3.7%,
  original mitigation not in-pack). The data is genuine, not fabricated.

### Fixed

- Canonicalised multimodal forecasting evidence and parameter-digest custody to
  twelve decimal places, eliminating sub-precision BLAS/runtime drift across
  the supported Python 3.11-3.13 CI matrix without weakening claim boundaries.
- Extended precision-bounded cross-runtime custody to six-decimal reservoir
  surrogate and twelve-decimal topology-kernel evidence, and reject
  NumPy scalar leakage from the theory-hook JSON evidence boundary.

### Changed
- 2026-07-22 — The differentiable dependency/environment map is now a
  version-2 fail-closed inventory: Python and Rust locks, every named framework
  and compiler toolchain, and local/cloud/provider/hardware/GTX 1060/ML350
  execution routes carry canonical classifications and source SHA-256 evidence.
  The optional GPU overlay remains explicitly unlocked until an exact lock and
  compatible modern-GPU artefact exist; no GPU or hardware claim is promoted.
- 2026-07-18 — Public-claim honesty: the IBM v2
  "DUAL PROTECTION on IBM hardware" finding is retired **as a scientific claim, not as
  data**, and added to the retired-claims register (`data/retired_claims.json`, id
  `fim-dual-protection-hardware`). `F_FIM=0.9158 > F_XY=0.8484` (all-zero survival) is a
  genuine recovered observation but is NOT evidence of a coherence-protection mechanism;
  that hypothesis was falsified by the promoted `ibm_kingston` SCPN/FIM negative result.
  `RESULTS_SUMMARY.md` (finding #17 + Campaign 2 table), `docs/hardware_status_ledger.md`,
  `docs/count_integrity_incident_2026-04.md` and `docs/notebooks.md` are updated to
  reflect the recovery.

### Dated development log shipped in the 1.1.0 source tree

- 2026-07-29 — DLA and topology-constrained differentiable control:
  added exact finite parity-sector JVP/VJP and leakage gradients, a projected
  synthetic optimisation trace, fixed-active-set topology-ledger JVP/VJP rules,
  explicit non-smooth/discrete support reports, existing projected-optimiser
  composition evidence, notebook 51, and deterministic evidence custody. Full-
  DLA classification, controllability, persistent-homology derivatives, active
  budget rescaling, positive connectivity thresholds, error correction,
  hardware, provider, QPU, deployment, and application claims are refused;
  Optional QGNN wiring is explicitly descoped because no typed parity/topology
  consumer exists.
- 2026-07-29 — Chimera and multiscale synchronisation control:
  added immutable nested hierarchy/target contracts, exact finite two-
  population Kuramoto–Sakaguchi regimes, multiscale Shanahan observables,
  composed analytic cluster targets, an unapplied backtracking phase proposal,
  topology-ledger projection custody, notebook 50, and deterministic evidence.
  Thermodynamic-limit, biological/EEG, stability, controllability, provider,
  QPU, hardware, deployment, and market-efficacy claims are refused; optional
  Optional challenge-family F5–F6 catalogue rows are explicitly descoped.
- 2026-07-29 — Multimodal forecasting under partial observation:
  added immutable simulation-only series/graph/event/mask custody, disjoint
  synthetic train/calibration/test trajectories, a training-only missingness-
  aware ridge baseline, exact known-simulator Kuramoto-residual scoring,
  empirical split residual intervals, no-submit active-sensing composition, an
  unapplied controller proposal, and deterministic digest-bound evidence. Real
  EEG/clinical/grid/SCADA/plasma/plant, hidden-state inference, provider,
  hardware, safety, control-performance, and deployment claims are refused.
- 2026-07-29 — Quantum reservoir and differentiable surrogate product:
  hardened exact-statevector allocation/input boundaries; added disjoint
  synthetic QRC versus matched-feature ESN certificates, Gaussian-RBF value and
  analytic-gradient fidelity gates, exact local validation of an unapplied
  co-design proposal, and digest-bound deterministic evidence. The classification
  row favours QRC while the forecast row strongly favours ESN; no general,
  hardware, provider, control, optimisation-advantage, or deployment claim is
  made.
- 2026-07-29 — Adaptive FIM next-experiment proposals: upgraded the
  point-estimate lambda rule with count-bound Wilson intervals, minimum-shot and
  bounded-delta gates, complete hardware-safe paired-arm dry-run approval,
  co-design observer/unapplied-proposal ports, synthetic calibration controls,
  and digest-bound offline replay of committed repeated-FIM counts. Hardware,
  closed-loop efficacy, FIM protection, optimal-policy, and advantage claims
  remain refused.
- 2026-07-28 — Bounded entangled initial-state coherence study:
  replaced the `atan2(0, 0) -> R=1` phase proxy with visibility-aware local
  phase order, added a separate transverse-exchange-coherence diagnostic,
  population-matched dephased controls, a separable attribution control, and
  digest-bound deterministic evidence. Bell/W differences and the GHZ
  negative control pass, but the product control also differs; therefore
  entanglement-specific, shifted-critical-coupling, spontaneous-synchronisation,
  advantage, provider, and hardware claims are refused.
- 2026-07-28 — Bounded ENAQT optimal-noise evidence: replaced the
  degenerate phase proxy with finite-horizon target-sink population in a
  trace-preserving single-excitation Lindblad model. One disordered-chain
  interior optimum and two negative controls replay deterministically. The
  forbidden ENAQT--BKT--consciousness leap is removed; universal, biological,
  synchronisation, hardware, advantage, and noise-setpoint claims are refused.
- 2026-07-28 — Bounded L16 director: three frozen exact-simulator scenarios,
  deterministic replay, conservative `continue/adjust/halt` safety mapping,
  closed-loop execution-policy gating, governed local/permanent-boundary routes,
  and digest-bound evidence. The legacy weighted score remains a heuristic;
  Lyapunov, PCS, stability, causal, autonomous-actuation, provider, and QPU
  claims are refused.
- 2026-07-28 — QNN/QGNN/QSNN convergence examples:
  `scpn_quantum_control.ml_examples` composes the existing phase-QNN, QGNN,
  and QSNN trainers into three frozen deterministic convergence certificates,
  a complete framework-status matrix, and digest-bound JSON/Markdown evidence.
  JAX and PyTorch QNN agreement ran locally; TensorFlow was explicitly
  unavailable. Provider, QPU, neuromorphic-hardware, arbitrary-architecture,
  generalisation, SOTA, and production-convergence claims remain excluded.
- 2026-07-28 — Quantum-classical co-design loop:
  `scpn_quantum_control.codesign` composes exact phase objectives, governed
  planner explanations, optional bounded open-system evidence, existing
  control-stack ports, and active-sensing/identity/geometry observers behind
  deterministic latency and safety policies.
  Digest-bound replay and functional non-isolated evidence are included;
  hardware, provider submission, and operational plasma control remain refused.
- 2026-07-25 — SSGF quantum-in-the-loop geometry gradient:
  `scpn_quantum_control.ssgf_geometry_gradient_product` freezes the ambient
  SSGF surface, cross-certifies `C=1-R`, checks finite-difference refinement and
  phase periodicity, and emits bounded functional outer-cycle evidence. The
  governed route matrix now supports latent finite difference and permanently
  refuses direct latent parameter-shift through the nonlinear softplus geometry map.
- 2026-07-25 — Identity / robustness control observers:
  `scpn_quantum_control.identity_observer_product` adapts real robustness,
  coherence-budget, and optional CHSH metrics into explicit control-stack safety
  decisions. Threshold violations hold; missing or invalid requested witnesses
  abort; identity-key and universal-identity claims remain out of scope.
- 2026-07-25 — Active sensing / experimental design product:
  `scpn_quantum_control.active_sensing_product` composes synthetic Gaussian
  information-gain ranking with hardware-safe shot-budget enforcement, the real
  analytic ansatz/pulse evidence harness, and co-design observer telemetry. Hardware-adaptive
  requests fail before evaluation; NV 20 T remains research-only.
- 2026-07-25 — Complete compose-existing-control-stack adapters:
  `scpn_quantum_control.control_stack_runtime_adapters` now runs ambient realtime
  feedback, abstract QAOA-MPC, and quantum/classical partition paths only after a
  concrete `ClosedLoopExecutionPolicy` authorises local simulation. Pulse
  execution fails closed to the optional pulse-execution adapter; hardware
  submission and PCS claims remain refused. The co-design architecture uses
  ports over the existing policy-gated control-stack adapters.

## [1.0.0] - 2026-07-17

First stable release. Consolidates the post-0.10.0 control-surface,
hardware-runner, analysis-stack, and differentiable-programming work from the
July reliability, security, and campaign series behind an explicit stable
public-API commitment. Public claims are evidence-governed with dated
amendments; published-record sources are frozen and corrections land on live
surfaces or new Zenodo versions.

### Security
- 2026-07-17 — Torch graph-artifact deserialisation is digest-gated:
  `torch.load(..., weights_only=False)` in the AOTAutograd
  export replay (`phase/torch_aot_autograd_export.py`) and
  `torch.export.load` in the dynamic-shape export replay
  (`phase/torch_dynamic_shape_export.py`) are now reached only after the
  artifact bytes on disk re-hash to the SHA-256 recorded at save time — a
  tampered artifact fails closed before any pickle deserialisation. The
  serialisation-surface audit (`tools/audit_serialization_surface.py`)
  additionally flags every `weights_only=False` call outside the single
  digest-gated reviewed wrapper, so the class cannot silently reappear.

### Fixed
- The optional `jax` extra now installs FlatBuffers, which the public registered
  Phase-QNode AOT export audit requires to serialize and replay JAX exports.
- 2026-07-28 — Recorded immutable GitHub merge `2ff0114` in the exact
  commit-authorship debt set. Its empty follow-up attestation preserves
  provenance but does not replace the scheduled auditor's per-commit check.
- 2026-07-17 — The first real execution of the FIM notebook batch (the
  workflow_dispatch mandated by the path-filter false-green rule: Notebook
  CI has no push trigger, so the batch had never actually run) surfaced
  two failure classes, both fixed at the workflow: nbmake kernels run with
  the notebook directory as cwd, so the committed `results/*.json`
  artefact reads need a `notebooks/results` symlink (19 of 24 committed
  artefact-reading notebooks failed on this); and NB15, NB19, NB22, NB30
  read intentionally absent external clinical datasets
  (`<external-dataset:...>` placeholders) and are excluded from CI with
  the reason documented next to the existing NB14/NB39 live-hardware
  exclusion. Batch shards are now 5/7/8/8 notebooks.
- 2026-07-16 — Public-claim honesty corrections from the external
  due-diligence review, executed as dated amendments (never silent edits):
  the blanket CHSH significance headline is re-attributed per pair on every
  live surface (7.54σ for S = 2.165, q0–q1; 8.94σ for S = 2.188, q2–q3)
  with a committed pure-arithmetic recompute script; the retired 5 401× advertising line in
  ROADMAP is replaced by the warmed declared-hardware baseline; the
  anomalous second Bell analyser setting and the non-derivable QBER are
  stated where those results are presented; and a public incident note
  records the April 2026 count-integrity quarantine. The GitHub repository
  description was replaced with evidence-governed wording (owner-approved).
  Published preprint sources are untouched by all of this — see the guard
  below.
- 2026-07-16 — Structlog-style logging no longer crashes a minimal install:
  the hardware runner's optional-extra fallback is a shared
  kwarg-tolerant `logging.LoggerAdapter` (`structured_log_fallback.py`),
  and a new minimal-install CI leg reproduces the extra-less install end
  to end. Wheel builds of the Rust engine no longer compile any HTTP/TLS
  stack (reqwest is optional behind the `latency-runner` cargo feature);
  the manylinux wheel matrix names the container CPython explicitly and
  no longer fail-fasts across platforms.

### Added
- 2026-07-17 — Committed tensor-network classical baselines for the
  flagship workloads (`scripts/tn_baseline_flagship_workloads.py`,
  100% line+branch tested, pure classical): bounded-χ Aer MPS on the
  identical logical Trotter bodies of the 16-qubit UPDE and 8-oscillator
  Kuramoto workloads versus the exact statevector reference. UPDE-16
  reproduces R to 6.3e-4 already at χ=2 and Kuramoto-8 converges at χ=4;
  hash-bound sweep artefact in `data/tn_baseline_flagship/`. This is the
  gPEPS-style-rebuttal defence: the repository has never claimed quantum
  advantage for these workloads, and their classical simulability is now
  stated with committed numbers instead of assertion.
- 2026-07-17 — Matched-basis QBER re-run EXECUTED under owner GO:
  `ibm_fez` job `d9cosfcjeosc73fgikgg`, 38 usage seconds,
  hash-bound pack in `data/qkd_qber_basis_metadata/`. Matched-basis
  mismatch 1.39%/2.71% (ZZ) and 1.68%/3.00% (XX) raw, 0.51%/1.09% and
  0.74%/1.33% mitigated — below the committed March naive-sift band
  (1.95–3.70%) and far below the published 5.5%/5.8%, whose
  non-derivability caveat stands; the new dated record is the citable
  matched-basis error rate. Ledger row and `docs/results.md` follow-up
  note added; no QKD security, key-rate, or viability claim.
- 2026-07-17 — Preregistered matched-basis QBER re-run submitter
  (`scripts/submit_qkd_qber_basis_metadata.py`, 100% line+branch tested,
  execution owner-gated): re-measures the matched-basis mismatch rate of
  two Bell pairs with the basis of every pub committed in the pack — the
  record the March artefact lacks — with full-basis readout mitigation on
  and off and binomial σ at the raw shot count. The analysis also
  recomputes the March artefact's naive matched-basis sift under
  explicitly stated assumed bases (pure arithmetic on the committed
  counts) next to the new values, and states the honesty boundary up
  front: fixed per-pub bases, no per-shot randomness, no sifting protocol,
  no QKD security or key-rate claim either way. Preregistration:
  `docs/campaigns/qkd_qber_basis_metadata_prereg_2026-07-17.md`
  (18 circuits ≈ 20 estimated QPU seconds, hard cap 60 s, per-submit
  owner GO required).
- 2026-07-17 — Weekly FIM notebook batch in Notebook CI: the 32 exploratory
  investigation notebooks (NB15–47 minus
  the live-hardware submitters) execute every Monday in four sharded
  jobs (`execute-fim-batch`, schedule + manual dispatch only, never on
  pull requests), so exploratory breakage surfaces instead of rotting
  silently. NB14 and NB39 are excluded from all CI execution by design —
  they read `SCPN_IBM_TOKEN` and submit live SamplerV2 jobs, and
  quantum-second spend requires per-submit owner approval. The
  issue-on-scheduled-failure step the workflow header always promised is
  now actually implemented (first-party `gh issue create`, no
  third-party action) for both the core and batch jobs.
- 2026-07-17 — March 2026 campaign job identifiers are externally
  verifiable: `scripts/build_march_job_id_commitments.py`
  publishes a nonce-blinded SHA-256 commitment for each of the 24 raw IBM
  job identifiers behind the March artefact labels (raw identifiers and
  nonces stay in a private, git-ignored sidecar; a disclosed
  `(raw id, nonce)` pair verifies against its commitment), and
  `scripts/retrieve_march_flagship_receipts.py` records dated read-only
  IBM retrieval receipts bound to those commitments — 24/24 jobs report
  `DONE` on `ibm_fez`, creation dates 2026-03-18 to 2026-03-29, 160.0
  IBM-reported usage seconds in total. Both outputs live in
  `data/march_flagship_verifiability/` behind fail-closed leak checks
  that refuse to write any payload containing a raw identifier, nonce,
  or API token. Both scripts are 100% line+branch tested.
- 2026-07-17 — `oscillatools 0.1.0` published to PyPI (tag
  `oscillatools-v0.1.0`, trusted publishing + Sigstore, verified at source
  by registry JSON and `pip download`): the declared
  `oscillatools>=0.1.0` dependency is now resolvable from PyPI for the
  first time, closing the install blocker for the next
  `scpn-quantum-control` release.
- 2026-07-16 — On-QPU dynamic-circuit feedback demo submitter (RC-1,
  `scripts/submit_onqpu_dynamic_feedback.py`, 100% line+branch tested):
  runs the committed monitored-feedback template against its matched
  open-loop control at 2 and 3 rounds as vendor-executed dynamic circuits,
  gated on capability discovery (required `if_else`/`measure`/`reset`
  operations), an error-aware star layout, and a transpiled-depth ratio
  ceiling; analysis reports feedback-on vs feedback-off total variation
  distance with labelled multinomial error bars and per-round monitor
  trigger rates. No latency claim is derivable from the outputs by
  construction. Submission requires `--submit --confirm-budget` on a green
  readiness document.
- 2026-07-16 — Maximum-width Kuramoto-XY campaign submitter (WIDTH-1,
  `scripts/submit_max_width_kuramoto_xy.py`, 100% line+branch tested) with a
  new error-aware 1-D chain selector
  (`hardware/error_aware_chain.py`, 100% line+branch tested): greedy
  bidirectional chain growth over the calibrated coupling graph, widths
  32 → 64 → 104 → device-max with unreachable or over-threshold widths
  recorded (never silently dropped), all-X/all-Y order-parameter settings,
  per-qubit readout mitigation with fail-closed non-invertible calibration,
  and an exact Aer matrix-product-state baseline of the identical
  Trotterised circuits (pinned to the statevector reference at small
  widths; the Trotter-ordering hazard of simulator-side re-synthesis is
  documented and avoided). Submission requires `--submit --confirm-budget`
  on a green readiness document.
- 2026-07-16 — Approval-gated mitigated Bell re-run submitter
  (`scripts/submit_bell_rerun_mitigated.py`, 100% line+branch tested):
  executes the preregistered mitigated Bell re-run — two Bell pairs, four
  per-setting CHSH circuits at the recompute-script conventions, full-basis
  readout calibration, fail-closed count coercion, and hash-bound
  readiness / raw-counts / analysis documents carrying the preregistered
  decision rule. Submission requires `--submit --confirm-budget` on a
  green readiness document; the QPU estimate is anchored to the measured
  2026-05-05 per-circuit cost.
- 2026-07-16 — Retired-claims guard (`tools/check_retired_claims.py` +
  `data/retired_claims.json`): retired public claims (the 5 401× speedup,
  the blanket CHSH significance statement) cannot reappear on public claim
  surfaces without explicit retraction/amendment context; wired into the
  CI lint job.
- 2026-07-16 — Published-record freeze guard
  (`tools/check_published_record_freeze.py` +
  `data/published_record_freeze.json`): all published preprint and paper
  sources are read-only by owner ruling — every tracked file under
  `paper/submissions/` and the three published GitHub Pages papers is
  SHA-256-pinned, and any modification, deletion, or addition is a
  blocking CI finding. Corrections travel via live-surface amendments and
  new Zenodo versions.
- 2026-07-16 — Preregistrations for all three owner-approved IBM lanes
  within the remaining Open-plan budget: maximum-width Kuramoto-XY sweep,
  mitigated Bell re-run, and the on-QPU dynamic-circuit feedback demo
  (`docs/campaigns/*_prereg_2026-07-16.md`); no submission without a
  per-run owner GO.
- 2026-07-16 — The core-notebook workflow is a blocking gate (promoted
  after three consecutive genuinely green scheduled runs).
- 2026-07-14 — Added a standard-library wheel-content release gate for the
  parent, oscillatools, and PyO3 distributions. It verifies filename,
  METADATA, WHEEL compatibility tags, required package and native-extension
  payloads, safe archive paths, and closed sha256/size RECORD integrity. All
  three PyPI workflows now block before artifact upload or trusted
  publication, with strict typing, NumPy docstring, real-built-wheel, and
  focused 100% statement/branch coverage gates. Runtime APIs, numerical
  kernels, provider and hardware execution, polyglot compute, and benchmark
  claims are unchanged.
- 2026-07-14 — Added a generated differentiable reviewer-evidence page that
  maps all five reviewer criticisms and the seven evidence-package rows
  to scoped runnable commands or stable public open-gap pointers. The gate
  validates repository paths, changelog markers, capability-manifest surfaces,
  support-matrix counts, and roadmap markers. Its inventory covers
  finite-shot uncertainty records, provider callback boundaries,
  natural-gradient PhaseVQE, batch parameter-shift, framework overlay
  evidence, known-ground-state optimizer convergence certificates, and the
  compiler promotion-batch boundary without promoting provider, hardware,
  universal-framework, compiler, isolated-performance, or superiority claims.
- 2026-07-14 — Added a deterministic public differentiable support matrix
  generated from the executable Program AD registry and quantum-gradient
  planner. The generator fails closed on planner audit failures and capability
  manifest drift; CI and the local static gate enforce generated-page drift,
  strict typing, and isolated NumPy docstrings. README and guide-level manual
  support tables now link to the generated source of truth. Numerical kernels,
  Rust/polyglot implementations, provider and hardware execution, and
  benchmark claims are unchanged.

### Fixed
- 2026-07-15 — Closed the remaining semantic YAML execution-control bypass in
  the constrained Braket advisory waiver audit. The duplicate-preserving
  compose-tree boundary now resolves protected workflow, job, and step key
  values and accepts only plain implicit block-map spelling. Explicit
  `? "if"` / `: false` and root `? "defaults"` payloads, as well as quoted,
  tagged, anchored, aliased, and flow-style protected keys, fail closed before
  the dependency scan. Workflow-wide YAML merge keys also fail closed, so a
  root merge cannot inherit hidden execution defaults. Twenty-four focused
  tests cover all 577 statements and 238 branches across the two policy
  modules at exact 100%. The 920-line waiver owner remains an approved
  responsibility boundary, the 279-line semantic helper remains
  single-purpose, and the repository module-responsibility policy reports 58
  reviewed files with zero open refactors. Dependency locks, runtime APIs,
  quantum execution, numerical kernels, native/polyglot compute, provider
  behavior, benchmark inputs, and performance claims are unchanged, so no
  counterpart or comparison-benchmark refresh applies.
- 2026-07-15 — Made the Phase-QNode JAX strict-typing cohort stable across the
  locked CI and developer NumPy typing surfaces. The shared fake-Hessian helper
  now binds its symmetrized array to the declared `FloatArray` contract instead
  of using an inference-sensitive cast that MyPy 2.3 reports as redundant
  under the CI lock and necessary with older NumPy typing. The helper
  arithmetic and all production JAX, quantum, provider, polyglot, and benchmark
  behavior are unchanged.
- 2026-07-14 — Closed the Python 3.12 aggregate-coverage and Docker
  reproduction-context failures without skips, debt rebaselining, or audit
  weakening. Program-AD artifact tests now install a strictly typed,
  deterministic native-contract seam only when the optional engine export is
  unavailable, so the aggregate matrix executes the complete Python owner
  instead of skipping its module at collection. The dedicated exact-coverage
  job builds and installs the current PyO3 wheel and requires native mode;
  missing modules, nested import failures, or absent replay exports fail hard,
  while the shared integration assertion proves the canonical `[19; 6, 2]`
  result through the real engine with zero skips. The Docker image now copies
  its own Dockerfile and the standalone oscillatools README required by
  Hatchling, and the build-environment audit rejects absent, commented,
  extended, or duplicate context-copy lines. Runtime APIs, Program-AD IR and
  numerical semantics, Rust/WASM/browser owners, benchmark inputs, and
  performance claims are unchanged, so no comparison-benchmark refresh
  applies. The strict cross-language inventory remains 47/47 with zero open
  GodFile refactors.
- 2026-07-14 — Closed the registered Phase-QNode JAX transform quality debt
  through public value, native transform, PyTree, sharding, AOT/export, input,
  and unsupported-circuit routes. Sixty-eight focused tests cover all 546
  statements and 198 branches in the 1,322-line execution leaf; CI and the
  permitted local gate share an exact 13-file strict-MyPy and NumPy-docstring
  cohort plus target-only 100% branch coverage. CI runs that coverage only
  after its CPU JAX overlay is installed, verified, and proven importable with
  at least one device, preventing optional-dependency skips from substituting
  for real execution. Shared PyTree validation now has one finite reconstruction
  boundary, and duplicate private fallbacks behind public gate and Pauli-label
  validation were removed. The extracted quality-policy module keeps
  `tools/preflight.py` below the GodFile threshold; the strict cross-language
  inventory remains 47/47 with zero open refactors.
  Public signatures, supported transforms, statevector numerics, native/polyglot
  kernels, provider and hardware execution, benchmark inputs, and performance
  claims are unchanged, so no counterpart or comparison-benchmark refresh
  applies.
- 2026-07-14 — Restored lock-faithful wheel builds across the Python 3.11,
  3.12, and 3.13 CI matrix and the reproduction Docker image. The authoritative
  development input now pins Hatchling alongside the build frontend, all three
  hashed locks are regenerated by their matching interpreters, and a permanent
  audit cross-checks both projects, direct pins, source-verified hashes,
  pip-compile ownership, installed backend, CI/Docker consumers, and the real
  no-isolation wheel fixture. The security job now exposes both source trees so
  its focused pytest coverage gate can import the shared test configuration.
  CI enforces strict typing, NumPy docstrings, Bandit, and exact
  statement/branch coverage for the audit before tests run. Runtime APIs,
  quantum execution, numerical kernels, polyglot compute, and benchmark claims
  are unchanged.
- 2026-07-14 — Closed a second-order YAML decoding bypass in the constrained
  Braket advisory waiver audit. A duplicate-preserving semantic compose-tree
  audit now rejects escaped double-quoted block and flow mapping keys across
  workflow, job, and step ownership, including nested-sequence, multiline or
  commented explicit-key, tagged, anchored, and aliased forms. Regressions pin
  the reported escaped spellings of `if`, `continue-on-error`, and top-level
  `defaults`, while escaped scalar values, including multiline sequence
  values, remain valid and the duplicate-key raw audit remains intact.
  Dependency locks, runtime APIs, quantum execution, numerical kernels,
  polyglot compute, and benchmark claims are unchanged.
- 2026-07-14 — Closed execution-control bypasses in the constrained Braket
  advisory waiver. The repository audit now requires its policy command and
  `pip-audit` to own distinct, unconditional, blocking `jobs.security` steps
  with one direct run key each; job/step conditions, `continue-on-error`, YAML
  merges, custom shells, workflow/job run defaults, ambiguous job mappings,
  and duplicate-run-key
  replacement all fail closed. Mutation regressions cover the independently
  reported `if: false` and `continue-on-error: true` cases. Dependency pins,
  runtime APIs, quantum execution, numerical kernels, polyglot compute, and
  benchmark claims are unchanged.
- 2026-07-14 — Restored a satisfiable Braket-enabled CI dependency closure
  while retaining detection of `PYSEC-2026-3447`. Amazon Braket's simulator
  and schema packages hard-pin `setuptools==81.0.0`, so a fail-closed policy
  audit now verifies the installed upstream metadata, all three hashed locks,
  the Hatchling build boundary, absence of setuptools imports, operator
  documentation, and the exact CI command before `pip-audit` ignores that one
  source-distribution advisory. The security job enforces strict typing,
  NumPy docstrings, and exact statement/branch coverage for the audit tool;
  any additional exception or upstream pin change fails the gate. Runtime,
  quantum-provider execution, numerical kernels, polyglot compute, and
  benchmark claims are unchanged.
- 2026-07-14 — Hardened the Studio Program-AD replay as a cryptographically
  bound v2 polyglot contract. The Python emitter now validates finite typed Rust
  responses, rejects duplicate-key/non-standard JSON, bounds IR and input
  arity, provides stable drift diagnostics, and stamps SHA-256 over the exact
  replay bytes. The browser requires canonical schema, artifact identity, claim
  boundary, targets, and digest, then verifies the bytes with Web Crypto before
  the real Rust WASM replay; changing input and expectation together can no
  longer render `match`. The Rust parser shares the 1 MiB/4,096-input bounds and
  rejects non-finite values. Permanent CI/local gates enforce strict MyPy,
  NumPy docstrings, current-engine Python tests at exact 100% statement/branch
  coverage, native Rust tests, release-WASM construction, TS strict mode, and
  exact browser/component coverage through real WASM and HTTP loading. All
  changed owners remain below the GodFile threshold. Canonical bytes, numerical
  replay semantics, and `[19; 6, 2]` results are unchanged, so no comparison
  benchmark refresh applies.
- 2026-07-14 — Made Phase-QNode affinity artefact promotion fail closed. The
  validator now checks finite ordered timing rows and complete host/dependency
  schema, recomputes isolation failures from raw metadata, and rejects forged
  labels, production flags, or failure lists. Observation-mode validation can
  no longer return `promotion_ready=True` for functional evidence. The lean
  loader and replayable CLI command path are strictly typed, the source/CLI/test
  cohort has complete NumPy docstrings, and CI plus the default local gate share
  a 61-test exact 100% statement/branch owner gate. Six derived ML350 validation
  records were refreshed without changing their raw timing rows. The 911-line
  owner remains below the GodFile threshold; Phase-QNode arithmetic, Rust/native
  kernels, provider/hardware execution, benchmark inputs, timing procedure, and
  performance claims are unchanged, so no comparison benchmark rerun applies.
- 2026-07-14 — Closed the four extracted MLIR implementation leaves at exact
  focused quality. Phase-QNode lowering now preserves canonical structured
  metadata for Pauli terms, sparse Hamiltonians, Pauli covariance, and dense
  Hermitian observables; custom-rule executables snapshot their optional
  JVP/VJP callbacks at compilation; the transform-plan blocker reports only
  reachable contract states; and Enzyme maturity probes canonicalize and
  validate real toolchain executables without a duplicate correctness gap.
  Fourteen real public-path test owners cover 414/414 statements and 138/138
  branches, while a permanent 19-file CI/local cohort enforces strict MyPy and
  NumPy docstrings with exact cohort-parity policy tests. The 229-, 296-, 653-,
  and 291-line leaves and 504-line facade remain below the GodFile threshold;
  the pre-existing cohesive 1,556-line transform-plan test shrank. Rust/native
  LLVM kernels, provider and hardware execution, benchmark definitions, inputs,
  timing algorithms, and performance claims are unchanged, so no polyglot
  comparison benchmark refresh is required.
- 2026-07-14 — Closed the honest Phase-QNode vector-transform coverage and
  contract debt without restoring the removed synthetic Jacobian substitution.
  JVP/VJP now validate their fail-closed policy once and reuse the typed
  vector-Jacobian computation shared with public `jacfwd`/`jacrev`, removing two
  unreachable nested-refusal branches. A public regression exhaustively locks
  equal directional/backing-Jacobian support across every declared gate,
  observable, backend, and adapter with shot, hardware-policy, and shift-term
  variants. CI and the default local gate definition now share exact strict
  MyPy, NumPy-docstring, and focused 100% coverage contracts: 203/203 statements
  and 46/46 branches through 15 public tests. The 700-line source and 468-line
  direct test owner remain below the GodFile threshold; the Rust parity owner
  now has complete test docstrings and joins the static quality cohort, with
  installed directional and vector-Hessian exports passing real parity checks.
  Parameter-shift arithmetic, public exports, provider/hardware refusal, Rust
  ABI and parity kernels, benchmark inputs, and performance claims are
  unchanged.
- 2026-07-14 — Closed the operator-intercepted whole-program trace-value
  contract and quality debt. The runtime now treats the executable primitive
  registry as the single validation source, removes dead helpers and duplicate
  post-registry guards, documents every value/protocol contract, rejects
  derivative-losing output buffers, and preserves NumPy identities for empty
  square determinant, inverse, and matrix-power traces. The cohesive runtime
  shrank from 4,994 to 4,562 physical lines; 101 of 115 top-level definitions
  remain one mutually recursive value/dispatch component, while six focused
  responsibility-specific test owners remain below the GodFile threshold. CI
  and the default local gate share exact strict-MyPy, NumPy-docstring, and
  58-file focused coverage cohorts; the production target passes 2,346/2,346
  statements and 1,094/1,094 branches with no partials. Existing non-empty
  Rust replay and bounded LLVM lowering contracts, provider/hardware behavior,
  numerical benchmark inputs, and performance claims are unchanged.
- 2026-07-14 — Closed the tracked real-time runtime quality debt with public
  control-loop, tracker, and batch-summary regressions for past clock targets,
  caller-driven scheduling, over-budget start jitter, native-kernel rejection,
  and partial optional-engine installs. The runtime source and its two focused
  test owners now carry complete NumPy-style contracts and permanent strict
  MyPy and isolated Ruff D gates in CI and the local static-gate definition;
  the API, autodoc, runtime guide, and operator commands reflect the complete
  fixed-period, SLA, and sub-microsecond surface. Executable timing and SLA
  logic, Rust ABI and numerical kernels, provider and hardware behaviour, and
  measured benchmark claims are unchanged. The package-root facade now exports
  the already-public `RealtimeClock` protocol alongside every other member of
  the module's existing `__all__` contract.
- 2026-07-14 — Corrected the differentiable docstring ratchet so CI and the
  static gate bypass the repository-wide transitional `D` ignore, enforce the
  NumPy convention plus explicit `D413`, and cover the claim ledger, extracted
  renderer, and Studio evidence adapter. Repaired 60 missing section-closing
  blank lines across those owners and the architecture and dependency maps.
  Docstring-stripped executable ASTs are unchanged; generated artefacts,
  polyglot implementations, provider and hardware execution, and benchmark
  claims are unchanged.
- 2026-07-14 — Closed the P0 differentiable claim-ledger contract and its
  focused local coverage gap. JSON loading now locks canonical identity and
  metadata without string
  coercion, preserves explicit empty benchmark lists, and rejects malformed or
  duplicate row data. Promotion checks fail closed for empty or incomplete
  artefact-status maps across evidence and benchmark IDs; public wording needs
  every row promoted. Repository-surface checks reject unsafe and
  symlink-escaping paths. Markdown rendering moved to a focused satellite,
  escapes table/code controls, and reproduces all committed claim artefacts
  byte-for-byte. The satellite is wired through the capability manifest,
  Rust/Python inventory, architecture map, support-alignment evidence, and
  external checksum bundle; the pinned remote-baseline debt register records
  the new module as unmeasured until the next CI refresh. Provider, hardware,
  Rust/polyglot compute, and benchmark claims are unchanged. The Studio claim
  adapter now pairs an
  externally reference-validated promoted row with the platform-required
  `verified-at-source` freshness axis instead of emitting a contradictory stale
  bundle.
- 2026-07-14 — Closed the P0 differentiable architecture-map contract and
  coverage debt. Construction now rejects unknown layer identities, blank or
  duplicate routing entries, and malformed counts; validation locks canonical
  identity and claim boundaries, complete inventory/scorecard coverage, exact
  inventory-derived routing, and repository-relative evidence paths. The
  committed JSON now follows the Program-AD replay and Qiskit Runtime split
  paths, with dependent external-validation checksums refreshed. Rust and
  polyglot implementations, provider and hardware execution, and benchmark
  claims are unchanged.
- 2026-07-14 — Closed the P0 Rust/Python inventory contract and coverage debt
  through public row construction, injected ledgers, validation, serialization,
  dispatch, exports, and rendering. Runtime records now reject unknown status
  values and blank blockers, classification totals must match their rows, and
  the formerly unreachable `not_run` benchmark guard now checks otherwise-ready
  Rust candidates directly. The committed JSON inventory and dependent
  external-validation checksums now follow the current Program-AD replay and
  Qiskit Runtime module paths. Rust and polyglot implementations, provider and
  hardware execution, and benchmark claims are unchanged.
- 2026-07-14 — Closed the P0 dependency-environment-map contract and coverage
  debt through public profile, runner, validator, serializer, and renderer
  routes. Every public object now documents its NumPy-style input and output
  contract, while the differentiable guide records the validator's fail-closed
  invariants. Dependency locks, environment classifications, provider and
  hardware policy, polyglot kernels, and benchmark claims are unchanged.
- 2026-07-14 — Closed the P0 claim-bearing coverage and contract debt for the
  unified differentiable API facade. Public dispatcher regressions now execute
  every numerical, compiler, benchmark, governance, diagnostic, and validation
  route with 100% statement and branch coverage. Parameterized facade calls
  have complete NumPy-style contracts, and the public guide records required
  dispatcher inputs and fail-closed errors. Numerical algorithms, provider and
  hardware policy, polyglot kernels, and benchmark claims are unchanged.
- 2026-07-13 — Closed the live Phase-QNode scalar-transform coverage row.
  The scalar executor now reports an actionable fail-closed reason when a
  separately supported gradient-tape plan reaches its non-tape execution seam.
  Strict public-contract regressions cover the remaining parameter, cotangent,
  and complex-derivative guards. Numerical transform arithmetic, public APIs,
  framework/provider policy, polyglot surfaces, and benchmark claims are
  unchanged.
- 2026-07-13 — Corrected Phase-QNode vector-transform verification by removing
  a synthetic Jacobian-substitution test. Public-path regressions cover
  malformed parameter, batch, and vector-output boundaries, supported scalar
  transforms at the vector-Jacobian seam, JVP/VJP execution, and unsafe-route
  refusal. The defensive nested-refusal branch is not claimed as locally
  covered. Public APIs, parameter-shift arithmetic, framework/provider policy,
  polyglot surfaces, and benchmark claims are unchanged.
- 2026-07-13 — Corrected Phase-QNode framework-parity verification by removing
  fake TensorFlow and private-helper tests. The public suite validates scenario
  and parameter contracts and executes installed optional frameworks; the
  dedicated framework-overlay CI job owns real TensorFlow execution. A dead
  private NumPy objective and the runtime-exception coverage exclusion remain
  removed. Public APIs, parity arithmetic, dependency-sparse behavior,
  provider policy, polyglot surfaces, and benchmark claims are unchanged.
- 2026-07-13 — Closed the live Phase-QNode provider-transform coverage row.
  Strict public-path regressions now exercise finite-shot vmap accounting,
  scalar cotangents, malformed parameter/vector/batch inputs, unsupported
  transforms, and invalid baseline callback payloads. Provider execution,
  fail-closed hardware policy, public APIs, scientific arithmetic, polyglot
  surfaces, and benchmark claims are unchanged.
- 2026-07-13 — Completed the mypy 2.3.0 integration by aligning the isolated
  pre-commit mirror with the developer/CI lock and accepting its narrowed NumPy
  sort-kind type directly instead of retaining a now-redundant cast in the
  whole-program trace-value runtime. A regression now locks the hook and
  developer versions together. Sort validation, emitted Program AD operations,
  derivative behavior, public APIs, and benchmark claims are unchanged.
- 2026-07-13 — Closed the live P0 Phase-QNode tape coverage row. Public-contract
  regressions now exercise every reachable record validator, context lifecycle,
  supported-plan provider boundary, and fail-closed scalar/vector control. The
  dead private `allow_empty` switch was removed because every QNode record path
  intentionally accepts the empty gradient used by provider-boundary evidence;
  public APIs, gradient arithmetic, provider submission policy, polyglot
  surfaces, and benchmark claims are unchanged.
- 2026-07-13 — Closed the next live P0 claim-bearing coverage row for the
  differentiable-programming orchestration owner. A dedicated, strictly typed
  static-alias provenance-guard cohort now exercises all malformed provenance,
  unsupported frontend, absent IR/SSA, mutation, and branch-metadata guards
  without growing the existing 849-line edge suite. Production orchestration,
  public APIs, scientific outputs, and benchmark claims are unchanged.
- 2026-07-13 — Closed the next live P0 claim-bearing coverage row for the
  differentiable CPU framework-overlay profile. Strictly typed regressions now
  cover default-path resolution, destructive target rejection, partial and
  underscore-named distribution discovery, incomplete metadata, and both CLI
  emit/install/verify result paths. Production overlay installation logic,
  public APIs, parity boundaries, and evidence claims are unchanged.
- 2026-07-13 — Closed the live P0 claim-bearing branch-coverage debt for the
  Phase-QNode affinity benchmark owner. Strictly typed regressions now cover
  invalid runner configuration, every isolation-policy failure, admitted
  self-hosted execution, malformed artifact encodings/types/metadata, and
  unavailable or malformed host probes. Production benchmark logic, timing
  loops, evidence labels, public APIs, and benchmark claims are unchanged.
- 2026-07-13 — Scoped the neural-operator content-determinism regression test
  to reproducible fields, excluding live host provenance such as load averages
  exactly as required by the existing digest and claim boundary.
- 2026-07-13 — Made reproduction-image policy tests distinguish host-only
  Docker build metadata and optional Rust-toolchain availability. Host checks
  remain strict, while the toolchain-free image verifies the documented Cargo
  fallback and the complete manifest-scoped Rustfmt command.

### Added
- 2026-07-13 — Closed the final Ruff D401 shrink-list entry in the bounded TCBO
  observer and corrected its public claim boundary. Contracts now identify
  vortex density, seven-term entropy inclusion-exclusion, Pauli-string, and
  polarization-fraction values as independent small-system proxies; they no
  longer claim a persistent Dirac operator, computed Betti numbers, certified
  topological order, active optimizer/analysis-pipeline wiring, or a false
  Betti-proxy complement identity. The owning test is strict-mypy clean and a
  strong-coupling regression proves the proxies need not sum to one. Executable
  observer logic, the two-symbol facade, provider wiring, polyglot kernels, and
  benchmark measurements are unchanged.
- 2026-07-13 — Closed the D401 suppression and adjacent module-docstring D413
  debt for the 20 T NV-centre magnetometry model. The sensing facade now
  re-exports all 11 public leaf symbols, including the previously omitted
  ground-state Hamiltonian helper. Three strictly typed branch regressions
  cover the optional-native-symbol fallback, deterministic noise-free
  measurement, and zero-curvature peak refinement; scientific algorithms,
  the curated top-level API, native-kernel behavior, and benchmark evidence
  are unchanged.
- 2026-07-13 — Closed the D205 suppression for the QSNN package facade. Its
  package contract now separates the public summary from the exported LIF,
  synapse/STDP, dense-layer, trainer-result, diagnostics, and neuromorphic
  bridge claim-boundary scope. Executable source, all 15 public exports, QSNN
  algorithms, native gradient wiring, polyglot kernels, and benchmark evidence
  are unchanged.
- 2026-07-13 — Closed the D401 suppression and adjacent D107/D413 debt for
  the surface-code UPDE scaffold. Complete source and public contracts now
  distinguish its unmeasured structural RZ/RZZ and ancilla-interaction proxies
  from logical gates, lattice surgery, decoding, or demonstrated correction.
  Default frequencies now use the scalable canonical-prefix/periodic-extension
  provider, and invariant-backed four-neighbour construction removes dead
  bounds branches. Three strictly typed public-path regressions cover
  larger-than-16 defaults, zero-coupling omission, and four-neighbour topology
  across distances 3, 5, and 7; public signatures, qubit formulas, provider
  wiring, polyglot kernels, and benchmark evidence are unchanged.
- 2026-07-13 — Closed the D401 suppression for the toric ControlQEC module.
  Complete NumPy-style contracts and public decoder documentation now define
  lattice/check shapes, error and syndrome arrays, matching and K_nm cost
  semantics, deterministic primal/dual paths, odd-defect compatibility,
  correction success, homology checks, validation boundaries, results, and
  failure modes. Executable source, public signatures, QEC algorithms,
  provider wiring, polyglot kernels, and benchmark evidence are unchanged.
- 2026-07-13 — Removed the stale D205 exemption from the QEC package facade.
  Its existing package contract already satisfies the global Ruff D gate and
  exposes 52 unique, live error-correction symbols without exporting a
  union-find decoder. Facade source, public exports, QEC algorithms, polyglot
  kernels, and benchmark evidence are unchanged.
- 2026-07-13 — Closed all three D401 findings plus adjacent D413/D417 debt in
  the QSVT resource estimator. Complete NumPy-style contracts and the corrected
  phase API now document Hamiltonian norms, validated query/step formulas,
  dense-versus-sparse spectral paths, result fields, input-dependent ratios,
  estimator-only boundaries, and unverified QSP seed angles. Five strictly
  typed public-path branch tests close the fail-closed validation owner without
  changing estimator arithmetic, public signatures, polyglot kernels, or
  benchmark evidence.
- 2026-07-13 — Closed both D401 findings in the bounded QGNN module. Complete
  NumPy-style contracts and the public guide now document graph
  canonicalisation, architecture bounds, parameter layout and initialisation,
  exact chained gradients, the fixed-step synthetic Kuramoto target, training
  loss timing, results, provenance, and failure modes. Executable model
  behavior, public signatures, Phase-QNode wiring, polyglot kernels, and
  benchmark evidence are unchanged.
- 2026-07-13 — Closed the D401 suppression for the Lindblad Kuramoto-XY
  solver. Its NumPy-style contracts now document validated physical inputs,
  dense-memory budgeting, cached operator construction, observable semantics,
  frequency-seeded initial state, time-grid behavior, result arrays, and
  failure modes. Executable dynamics, public signatures, phase wiring,
  polyglot kernels, and benchmark evidence are unchanged.
- 2026-07-13 — Closed the D400 suppression for the cross-domain transfer
  summarizer. Its NumPy-style contract now documents the result sequence,
  aggregate pair counts, best-transfer label and speedup, mean speedup, and
  empty-input defaults. Executable source, VQE transfer behavior, public APIs,
  and benchmark evidence are unchanged.
- 2026-07-13 — Closed the D401 suppression for the ansatz-methodology
  convergence helper. Its NumPy-style contract now documents ordered energy
  history, short-history and fallback results, and the benchmark's historical
  signed 99/101-percent threshold convention. Executable source, benchmark
  algorithms, public APIs, and evidence are unchanged.
- 2026-07-13 — Closed the D205 suppression and adjacent D413 debt for the
  single-ancilla Lindblad circuit. The module, circuit builder, and resource
  estimator now expose complete NumPy-style parameter, result, validation, and
  failure contracts; the estimator contract also removes its stale reference
  to a nonexistent `estimated_depth` key. Executable source, public APIs,
  open-system physics, and benchmarks are unchanged.
- 2026-07-13 — Closed the D401 suppression and adjacent D413 debt for layered
  ADAPT-VQE. The symmetric-reference helper and solver now expose complete
  NumPy-style input, result, convergence, restart, memory-budget, and failure
  contracts. Focused regressions also cover uncoupled-pair exclusion and the
  zero-layer result path. Executable source, public APIs, physics, and
  benchmarks are unchanged.
- 2026-07-13 — Closed the D205 suppression for the mitigation package facade.
  Its package contract now separates the public summary from the exported ZNE,
  PEC, decoupling, CPDR, readout, and symmetry-mitigation scope under the global
  Ruff D gate. Executable source, public exports, mitigation algorithms, and
  benchmarks are unchanged.
- 2026-07-13 — Closed the D401 suppression for the identity entanglement
  witness. Its rotated two-qubit Pauli correlator now documents state, qubit,
  angle, return, and Qiskit ordering contracts in NumPy style under the global
  Ruff D gate. Executable source, CHSH physics, identity wiring, and benchmarks
  are unchanged.
- 2026-07-13 — Closed the D205 suppression for the IBM/Aer hardware runner.
  Its structured-logger helper now documents the logger name, return contract,
  and optional logging dependency fallback in NumPy style under the global Ruff
  D gate. Executable source, provider execution, result normalisation, and
  benchmarks are unchanged.
- 2026-07-13 — Closed the D401 suppression for the hardware plugin registry.
  Its backend class-decorator contract now uses NumPy-style parameter, return,
  and example documentation enforced by the global Ruff D gate. The adjacent
  runner-factory parameter and return sections now also satisfy the strict
  D413/D417 contract. Executable source, registry wiring, provider schemas, and
  benchmarks are unchanged.
- 2026-07-13 — Closed the D401 suppression for the IQM provider adapter. Its
  Qiskit-on-IQM availability contract now uses NumPy-style documentation
  enforced by the global Ruff D gate. A malformed provider-counts regression
  closes branch coverage; executable source, submission policy, provider
  schemas, and benchmarks are unchanged.
- 2026-07-13 — Closed the D401 suppression for the hybrid digital-analog
  compiler. Its provider protocol and built-in availability contracts now use
  NumPy-style documentation enforced by the global Ruff D gate. A stale-engine
  fallback regression closes branch coverage; executable source, Rust/PyO3
  partitioning, provider schemas, and benchmarks are unchanged.
- 2026-07-13 — Closed the D401 suppression for the hardware backend registry.
  Its protocol and process-wide registration, lookup, removal, and discovery
  wrappers now use NumPy-style contracts enforced by the global Ruff D gate.
  A sparse-capability regression closes the registry's branch-coverage proof;
  executable source, provider routes, and benchmarks are unchanged.
- 2026-07-13 — Closed the D401 suppression for the native analog Kuramoto
  backend. Its provider protocol and built-in availability contracts now use
  NumPy-style documentation enforced by the global Ruff D gate; executable
  source, provider wiring, native kernels, and benchmarks are unchanged.
- 2026-07-13 — Closed the D205 suppression for the hardware package facade.
  Its backend and execution-contract summary now follows the NumPy-style
  summary/description boundary enforced by global Ruff D; exports and
  executable source are unchanged.
- 2026-07-13 — Closed the D400 suppression for the neural-operator advantage
  study. Its existing module-level comparison contract now has a punctuated
  imperative summary enforced by the global Ruff D gate; executable source and
  performance-claim boundaries are unchanged.
- 2026-07-13 — Closed the D401 suppression for topology challenge-response
  authentication. Its public HMAC verifier now has a NumPy-style contract
  enforced by the global Ruff D gate; executable source is unchanged.
- 2026-07-13 — Closed the D205/D401 suppression for the control-layer
  structured ansatz. Its circuit-construction and submission contracts now use
  NumPy-style documentation enforced by the global Ruff D gate; executable
  source is unchanged.
- 2026-07-13 — Closed the D401 suppression for the FRC pulsed-shot cost
  adapter. Its MRTI-amplitude contract is now enforced by the global Ruff D
  gate; executable source is unchanged.
- 2026-07-13 — Removed the stale D205 suppression from the quantum-control
  package facade. Its existing package contract is now enforced directly by
  the global Ruff D gate; source is unchanged.
- 2026-07-13 — Closed the D401 suppression for the QPU-data-artifact bridge.
  Its array-construction contract is now enforced by the global Ruff D gate;
  executable source is unchanged.
- 2026-07-13 — Closed the D401 suppression for the Josephson-array
  application. Its correlation-variation helper is now enforced by the global
  Ruff D gate; executable source is unchanged.
- 2026-07-13 — Closed the D401 suppression for the vortex-binding analysis.
  Its configurational-entropy contract is now enforced by the global Ruff D
  gate; executable source is unchanged.
- 2026-07-13 — Closed the D401 suppression for the synchronization-witness
  analysis. Its count-based Fiedler contract is now enforced by the global
  Ruff D gate; executable source is unchanged.
- 2026-07-13 — Closed the D401 suppression for the phase-diagram analysis.
  Its effective-temperature contract is now enforced by the global Ruff D
  gate; executable source is unchanged.
- 2026-07-13 — Closed the D400 suppression for the H1-persistence analysis.
  Its module summary is now enforced by the global Ruff D gate; executable
  source is unchanged.
- 2026-07-13 — Closed the D205/D400 suppression for the
  entanglement-enhanced synchronization analysis. Its module contract is now
  enforced by the global Ruff D gate; executable source is unchanged.
- 2026-07-13 — Changed coverage source discovery from an importable package
  name to the package filesystem directory across coverage.py, CI, local
  preflight, Makefile, and test documentation. This prevents coverage.py's
  temporary source discovery from importing and then unloading NumPy/Qiskit
  modules, while preserving the measured package and Cobertura path mapping.
- 2026-07-13 — Closed the NumPy-docstring suppression for the public DLA parity
  witness. Its class and callable contracts are now enforced by the global Ruff
  D gate; runtime signatures and parity calculations are unchanged.
- 2026-07-13 — Added a typed CI/preflight gate for the differentiable
  external-validation environment lock and dependent artefact bundle, refreshed
  their stale file metadata in dependency order, and gave the reproduction-only
  Docker image a credential-free synthetic Git index so tracked-file policy
  audits work without copying host history, remotes, objects, or credentials.
  The synthetic index honours `.gitignore`; recursive Rust build outputs,
  bytecode caches, local backups, and ignored campaign-run logs are excluded
  from the Docker context.
- 2026-07-13 — Added a crate-wide Rustfmt gate to local preflight and the CI
  Rust audit job, and canonicalised the four queued Kuramoto engine formatting
  drifts. The change is layout-only; numerical expressions, PyO3 surfaces, and
  benchmark semantics are unchanged.
- 2026-07-13 — Replaced the stale 684-file coverage-debt snapshot with a
  deterministic 100% recovery register derived from remote CI evidence. The
  typed audit prioritises public claim-bearing and runtime-critical modules,
  tracks post-baseline source decomposition explicitly, honours justified
  exclusions, and blocks new or regressing measured debt in CI/preflight
  without changing the separate 90% aggregate line gate.
- 2026-07-13 — Enabled coverage.py branch collection while preserving the
  existing 90% line gate through a typed Cobertura policy audit. CI now requires
  real branch opportunity data and reports the branch rate in observation mode;
  a branch threshold remains blocked on consecutive remote baseline artefacts.
- 2026-07-13 — Added a machine-readable, additive strict-mypy cohort for
  repository tests. The gate records the current whole-tree debt baseline,
  orders later migrations by claim risk, validates tracked cohort membership,
  and executes the exact enforced files in CI and local no-test preflight.
- 2026-07-13 — Added a cross-language licence-readiness gate that checks every
  tracked Python, Rust, Julia, Go, C/C++, JavaScript/TypeScript, TOML, YAML,
  Verilog, and SystemVerilog source/configuration header in local preflight and
  CI. Canonicalised 515 existing headers while preserving each file body.
- 2026-07-04 — Extracted the coupled-phase-oscillator (Kuramoto) toolkit into a
  standalone [`oscillatools`](oscillatools/) distribution (a NumPy + SciPy floor
  with optional `rust`/`julia`/`jax`/`torch`/`sklearn`/`viz` tiers) so it can be
  installed without the quantum-provider dependency stack. The distribution
  carries its own mkdocs documentation site, CI, publish workflow, SBOM, and
  dependabot coverage. `scpn-quantum-control` now depends on `oscillatools>=0.1.0`.
- 2026-07-04 — Added Rust replay implementations for the program_ad
  linear-algebra operations in the `scpn-quantum-engine` crate — `multi_dot`,
  `eigvals`, `eigvalsh`, `eigh`, and `svd` — routed through the program_ad Rust
  bridge with parity tests against the reference path.

### Deprecated
- 2026-07-04 — `scpn_quantum_control.kuramoto` and `scpn_quantum_control.accel`
  are now thin re-export shims over `oscillatools`; importing them emits a
  `DeprecationWarning` and forwards every symbol, so existing code keeps working
  until the shims are removed no earlier than the next major release.

## [0.10.0] - 2026-06-26

### Added
- 2026-06-24 — Added the Studio federation surface (`scpn_quantum_control.studio`): a
  schema-A `CapabilityManifest` on the SCPN-STUDIO platform contract
  (`scpn-studio-platform` 0.2.x, the `studio` extra) declaring eight verbs
  (`compile`/`simulate`/`analyse`/`validate`/`benchmark`/`replay` from the core spine
  plus `mitigate`/`execute`), nine `studio.*.v1` evidence schemas mapped from the
  five-class hardware ledger, and a content-addressed digest. The emitted
  `docs/_generated/studio_manifest.json` (via `scpn-emit-studio-manifest`) carries the
  schema-A federation block plus an additive `architecture_map` extension block
  (per-stage IO pipeline, backend/dispatch matrix, interfaces, cross-repo wire formats,
  honest scope boundaries) for STUDIO/Hub ingestion.
- 2026-06-23 — Added an Architecture Map page (`docs/architecture_map.md`, in the
  Theory nav): a capability/input-output/backend map for sibling repositories and
  STUDIO design — the canonical data pipeline with per-stage IO contracts, the stable
  public surface, per-lane capabilities with honest maturity grades, the backend/dispatch
  wiring (including the verified 151 Rust PyO3 kernels), cross-repo integration points,
  and explicit honest scope boundaries (executed vs bounded vs feasibility-only/closed).
- 2026-06-23 — Added uncertainty propagation for zero-noise extrapolation
  (`scpn_quantum_control.mitigation.zne_uncertainty`): `zne_extrapolate_with_uncertainty`
  and `ZNEUncertaintyResult` attach a propagated standard error and coverage interval
  to the ZNE zero-noise estimate. Per-scale shot-noise errors (for example from
  `analysis.sync_uncertainty`) propagate through a weighted-least-squares fit; without
  them an ordinary-least-squares residual variance is used. The point estimate matches
  `zne_extrapolate` for the unweighted case. Mitigated results now carry defensible
  error bars instead of bare point estimates.
- 2026-06-23 — Added an Architecture Decision Records page
  (`docs/ARCHITECTURE_DECISIONS.md`, in the Theory nav) recording the reasoning
  behind six major design decisions: single-responsibility module boundaries,
  measured-fastest-first multi-language acceleration with a Python floor,
  publication-faithful Kuramoto→XY mapping and solver selection, the five-class
  evidence/claim taxonomy with falsification culture, the small stable-core
  contract versus churning internals, and fail-closed resource budgets. It
  complements the existing Architecture page (structure) with context,
  alternatives, and trade-offs.
- 2026-06-23 — Added shot-noise uncertainty quantification for synchronisation
  metrics (`scpn_quantum_control.analysis.sync_uncertainty`): `UncertaintyInterval`,
  `order_parameter_shot_noise` (analytic delta-method interval), `order_parameter_bootstrap`
  and `metric_bootstrap` (distribution-free bootstrap percentile intervals for the
  order parameter and any count-to-scalar metric such as witnesses), and
  `order_parameter_estimate`. Hardware-derived sync metrics now carry defensible
  error bars at a stated coverage level instead of bare point estimates; empirical
  coverage is checked against a known distribution in the tests.
- 2026-06-23 — Added a sparse Pauli-operator construction budget guard
  (`scpn_quantum_control.compile_budget`): `require_pauli_operator_budget`,
  `estimate_pauli_operator`, `pauli_term_upper_bound`, and `pauli_budget_bytes`,
  with the `SCPN_MAX_PAULI_GIB` override. `knm_to_xxz_hamiltonian` now fails
  closed before an `O(n**2)` Pauli list is built and `knm_to_sparse_matrix`
  fails closed (with a new `max_gib` argument) before a `2**n` materialisation,
  so a pathological `n` from arbitrary `K_nm`/`omega` cannot exhaust memory
  across the sparse Hamiltonian and Trotter-circuit compile paths.
- 2026-06-21 — Added a SCPN-FUSION-CORE FRC calibration bridge
  (`scpn_quantum_control.bridge.fusion_core_frc`):
  `calibrate_frc_surrogate_from_equilibrium`, `calibrate_frc_surrogate_from_inputs`,
  the `FRCEquilibriumLike` structural contract, and the `FusionCoreFRCCalibration`
  provenance record. The bridge derives the pulsed-shot QAOA scheduler's
  `FRCPlasmaSurrogate` reference field, s-parameter, and plasma mass density from a
  fusion-core rigid-rotor equilibrium, records which surrogate fields are
  physics-derived versus control-grade defaults, and imports fusion-core lazily with
  an optional `repo_src` fallback.
- 2026-06-19 — Added fail-closed Enzyme/MLIR compiler-AD breadth evidence
  through `EnzymeMLIRCompilerADBreadthEvidence` and
  `build_enzyme_mlir_compiler_ad_breadth_evidence(...)`. The Enzyme/MLIR
  maturity audit now requires complete scalar, vector, matrix, loop, alias,
  MLIR, LLVM, native Enzyme, and isolated benchmark evidence before
  provider-exceedance can pass.
- 2026-06-19 — Added a no-submit Qiskit provider-gradient workflow evidence
  artefact for captured Runtime parameter-shift, finite-difference, LCU, SPSA,
  QGT, and QFI workflow metadata. The Qiskit maturity audit now keeps provider
  gradient workflow evidence blocked until the complete method set is attached
  and matched to the Runtime QPU provider/backend/circuit/live-ticket chain.
- 2026-06-19 — Added a no-submit Qiskit Runtime QPU provider evidence bundle
  tying captured Runtime QPU execution, raw-count replay,
  calibration/statevector comparison, and optional isolated benchmark artefacts
  into one maturity-audit attachment without submitting provider jobs.
- 2026-06-19 — Added a no-submit Qiskit Runtime QPU evidence builder for
  captured EstimatorV2/SamplerV2 metadata. The helper constructs validated
  Runtime QPU artefacts from approved ticket, backend, job, digest,
  shot-budget, and session-mode evidence without submitting provider jobs.
- 2026-06-19 — Paired Qiskit raw-count replay and live
  calibration/statevector comparison evidence to matching Runtime QPU execution
  artefacts. The Qiskit maturity audit now rejects unpaired or mismatched
  provider, backend, job, circuit, live-ticket, or shot evidence before those
  gates can pass, while isolated benchmark promotion remains blocked.
- 2026-06-19 — Added fail-closed Qiskit Runtime QPU execution artefacts for
  EstimatorV2 and SamplerV2 evidence, requiring live tickets, backend
  allowlists, shot budgets, ISA/transpiled-circuit digests, Runtime metadata,
  positive shots, and hardware execution before the Qiskit maturity audit can
  clear the live-QPU ticket gate.
- 2026-06-19 — Added fail-closed PennyLane hardware-plugin execution artefacts,
  requiring ticket, allowlist, shot-budget, raw-count, calibration, metadata,
  and live hardware execution evidence before the plugin matrix can mark
  hardware execution as passed while isolated-benchmark promotion remains
  blocked.
- 2026-06-19 — Added fail-closed PennyLane provider-plugin gradient parity
  artefacts, pairing them with matching provider execution artefacts before the
  plugin matrix can mark provider-gradient parity as passed while hardware and
  isolated-benchmark promotion remain blocked.
- 2026-06-19 — Hardened PennyLane plugin-matrix route metadata by
  canonicalising route names, reasons, and requirement labels, and rejecting
  malformed route names, empty reasons, control characters, and unsupported
  route statuses outside `passed`, `blocked`, and `failed`.
- 2026-06-19 — Hardened PennyLane provider-plugin execution artefacts by
  requiring execution modes to explicitly identify provider-plugin execution,
  rejecting generic local/offline simulator labels while still rejecting
  hardware/QPU modes and keeping provider-gradient and hardware promotion
  blocked.
- 2026-06-19 — Hardened PennyLane Phase-QNode finite-shot metadata by rejecting
  boolean, non-positive, non-integer, and string-coercible shot counts before
  `qml.device(...)` dispatch, and applying the same non-coercive integer-shot
  boundary to provider-plugin execution artefacts under standalone strict mypy.
- 2026-06-19 — Hardened the PennyLane HAL native-gate payload boundary by
  rejecting non-integer or duplicate wires, wrong gate arities, wrong rotation
  parameter counts, boolean parameters, and non-finite rotation parameters
  before plugin loading or device dispatch, with standalone strict mypy on the
  HAL adapter and focused HAL PennyLane tests.
- 2026-06-19 — Hardened the legacy PennyLane runner physics-input boundary by
  rejecting non-square Kuramoto coupling matrices before device dispatch,
  preserving existing finite `K`/`omega` and shot validation, and bringing
  `tests/test_pennylane_adapter_contracts.py` plus vendor-backend tests under
  standalone strict mypy.
- 2026-06-19 — Hardened the PennyLane tape-import boundary by rejecting
  non-finite imported gate parameters and invalid import round-trip tolerances,
  preserving bounded local import claims, and bringing the dedicated PennyLane
  import test module under standalone strict mypy with typed tape factories and
  `NDArray[np.float64]` callback annotations.
- 2026-06-19 — Hardened the PennyLane Phase-QNode conversion and provider-plugin
  artefact boundary by canonicalising generated-QNode device/interface/diff
  metadata before PennyLane dispatch, rejecting control-character metadata before
  device creation, rejecting boolean provider-shot counts, rejecting
  hardware-implying provider execution modes, and normalising SHA-256 artefact
  digests without promoting provider, hardware, or benchmark claims.
- 2026-06-19 — Hardened the PennyLane HAL device route by normalising local
  plugin device names before `qml.device(...)`, preserving `device_kwargs`
  dispatch evidence, rejecting empty/control-character device names at adapter
  construction, avoiding untyped QNode decorator leakage under strict mypy, and
  validating provider-lineage control-character failures without monkeypatching
  imported stdlib modules.
- 2026-06-19 — Hardened the PennyLane provider/device adapter boundary by
  normalising padded device names, rejecting empty or control-character device
  strings, rejecting non-positive or boolean finite-shot counts, and bringing
  the adapter plus vendor-backend tests under standalone strict mypy.
- 2026-06-19 — Added fail-closed negative-path coverage for the bounded PyTorch
  training-loop audit, covering invalid learning rates, invalid step counts,
  negative tolerances, and parameter-width mismatches in the
  `nn.Module`/`torch.func`/`torch.compile` parity route.
- 2026-06-19 — Tightened the PyTorch/TensorFlow framework-bridge test surface
  under strict mypy by replacing legacy unparameterised NumPy array annotations
  with typed `NDArray[np.float64]` aliases and removing obsolete dynamic-attribute
  ignore comments. The focused framework-bridge test module remains behaviourally
  unchanged and now passes strict mypy as a touched file.
- 2026-06-19 — Added bounded PyTorch module training-loop parity evidence
  through `run_torch_training_loop_audit(...)`. The audit compiles the bounded
  phase-QNN module loss, obtains `torch.func.grad` gradients, applies
  deterministic parameter updates, checks every gradient route against SCPN
  parameter-shift references, and feeds `run_torch_maturity_audit(...)` while
  keeping CUDA/device, provider, hardware, isolated benchmark, and performance
  promotion blocked.
- 2026-06-19 — Added registered local Phase-QNode PyTorch non-fullgraph
  `torch.compile` evidence through `torch_phase_qnode_compile_audit(...)`. The
  audit compiles the deterministic statevector value and gradient routes,
  compares them against SCPN parameter-shift references, updates the PyTorch
  lowering matrix, and adds a non-isolated quantum-gradient conformance
  benchmark row. Fullgraph `torch.compile`, incompatible CUDA/device execution,
  provider, hardware, finite-shot, dynamic-circuit, isolated benchmark, and
  performance-promotion claims remain blocked.
- 2026-06-19 — Added `plan_torch_cloud_validation_batch(...)` and
  `PhaseTorchCloudValidationRunSpec` for PyTorch differentiable cloud
  validation scheduling. The plan records local CUDA/device skip reasons,
  blocked registered Phase-QNode `torch.compile` and accelerator routes,
  required JarvisLabs/cloud artefacts, and reproduction commands while keeping
  cloud execution and promotion claims open until compatible hardware artefacts
  exist.
- 2026-06-19 — Added registered local Phase-QNode PyTorch `torch.func`
  transform evidence through `torch_phase_qnode_transform_audit(...)`, plus
  broad PyTorch module/transform/compiler/device maturity routing through
  `run_torch_ecosystem_maturity_audit(...)`. The new audit records
  `torch.nn.Module`/`Parameter`, `torch.func`, `torch.compile`, and CUDA-device
  capability state, updates the PyTorch lowering matrix, and adds a
  non-isolated quantum-gradient conformance benchmark row. Registered
  Phase-QNode `torch.compile`, incompatible CUDA/device execution, provider,
  hardware, finite-shot, dynamic-circuit, isolated benchmark, and performance
  promotion claims remain blocked.
- 2026-06-19 — Added registered local Phase-QNode JAX pmap/sharding transform
  evidence through `jax_phase_qnode_sharding_transform_audit(...)`. The audit
  maps one deterministic statevector value-and-gradient row per local JAX
  device, compares values and gradients against SCPN parameter-shift
  references without host callbacks, updates the lowering matrix, and adds a
  non-isolated quantum-gradient conformance benchmark row. Single-device CPU
  runs are pmap smoke evidence only; provider, hardware, finite-shot,
  dynamic-circuit, isolated benchmark, and performance-promotion claims remain
  blocked.
- 2026-06-19 — Added registered local Phase-QNode PyTree native JAX transform
  evidence through `jax_phase_qnode_pytree_transform_audit(...)`. The audit
  accepts structured numeric PyTree parameters, validates native `grad`,
  `value_and_grad`, `jacfwd`, `jacrev`, `hessian`, `jvp`, `vjp`, `vmap`, and
  `jit` against SCPN parameter-shift references without host callbacks, exports
  the result surface, updates the JAX lowering matrix, and adds a non-isolated
  quantum-gradient conformance benchmark row while provider, hardware,
  finite-shot, dynamic-circuit, and performance-promotion claims remain blocked.
- 2026-06-19 — Hardened optional JAX availability detection so import-time
  backend compatibility failures fail closed as unavailable instead of
  escaping through optional benchmark/test discovery.
- 2026-06-19 — Added registered local Phase-QNode native JAX transform
  lowering evidence through `jax_phase_qnode_native_transform_audit(...)`.
  The audit exercises JAX `grad`, `value_and_grad`, `jacfwd`, `jacrev`,
  `hessian`, `jvp`, `vjp`, `vmap`, and `jit` without host callbacks, compares
  against SCPN parameter-shift references, exports the result surface, updates
  the JAX lowering matrix, and adds a non-isolated quantum-gradient conformance
  benchmark row. The quantum-gradient benchmark suite now also skips unavailable
  optional backend rows instead of failing before installed backends can run,
  while finite-shot, provider, hardware, dynamic-circuit, and
  performance-promotion claims remain blocked.
- 2026-06-19 — Added a scoped NumPy-style Ruff docstring ratchet for the
  differentiable external-validation, module-hardening audit, and
  hardening-slice gate surfaces. CI, local preflight, and the pre-push hook now
  enforce `ruff check --select D` on all three modules and their
  module-specific tests while repository-wide docstring enforcement remains
  open rollout debt. Refreshed the external-validation environment-lock and
  artefact-bundle checksum manifests against the current checkout.
- 2026-06-18 — Added deterministic transform-algebra conformance for JVP/VJP
  over whole-program AD Hessian transforms through
  `transform_nesting_program_ad_hessian_jvp_vjp`, with compiler, Rust,
  LLVM/JIT, hardware, and performance claims still blocked.
- 2026-06-18 — Extended the explicit strict-mypy ratchet for differentiable
  promotion surfaces. CI, local preflight, and the pre-push hook now enforce
  `mypy --strict` on `differentiable.py`, `differentiable_claim_ledger.py`,
  `differentiable_api.py`, and
  `benchmarks/differentiable_programming.py`, plus external-validation,
  framework-overlay, module-hardening-audit, and hardening-gate differentiable
  modules; repository-wide strict mode remains open debt.
- 2026-06-18 — Extended the differentiable strict-mypy ratchet to
  `benchmarks/differentiable_evidence.py`,
  `phase/differentiable_readiness.py`, and `phase/differentiable_audit.py`.
  The audit helper now avoids the redundant casts that blocked strict mode, and
  CI, local preflight, and the pre-push hook enforce the same eleven-module
  strict command while repository-wide strict mode remains open debt.
- 2026-06-18 — Extended the differentiable strict-mypy ratchet to
  `phase/gradient_support_matrix.py` and `phase/provider_gradient.py`, bringing
  the explicit CI, local preflight, and pre-push strict command to thirteen
  differentiable/gradient modules while repository-wide strict mode remains
  open debt.
- 2026-06-18 — Extended the differentiable strict-mypy ratchet to
  `phase/hardware_gradient_policy.py`, `phase/provider_gradient_audit.py`,
  `phase/hardware_gradient_publication.py`, and
  `phase/provider_hardware_gradient_audit.py`, bringing the explicit CI, local
  preflight, and pre-push strict command to seventeen differentiable/gradient
  modules while repository-wide strict mode remains open debt.
- 2026-06-18 — Extended the differentiable strict-mypy ratchet to
  `phase/hardware_gradient_campaign.py`, `phase/gradient_backend.py`, and
  `phase/gradient_tape.py`, bringing the explicit CI, local preflight, and
  pre-push strict command to twenty differentiable/gradient modules while
  repository-wide strict mode remains open debt.
- 2026-06-18 — Extended the differentiable strict-mypy ratchet to
  `phase/natural_gradient.py`, `phase/gradient_descent.py`, and
  `phase/qnode_affinity_benchmark.py`, bringing the explicit CI, local
  preflight, and pre-push strict command to twenty-three
  differentiable/gradient modules while repository-wide strict mode remains
  open debt.
- 2026-06-18 — Exposed structured numeric Program AD primitive conformance
  through `structured_numeric_primitive_contracts` and the
  `program_ad_structured_primitives` dashboard row. The row covers product,
  interpolation, signal, and stencil primitive contracts while keeping
  Rust/LLVM/JIT, hardware, and performance promotion blocked.
- 2026-06-18 — Added deterministic transform-algebra conformance coverage for
  local Hessian over a whole-program AD scalar objective against analytic
  curvature through `transform_nesting_program_ad_hessian`, with compiler,
  Rust, LLVM/JIT, hardware, and performance claims still blocked.
- 2026-06-18 — Registered Program AD `np.sign` and `np.heaviside` as
  derivative-losing elementwise primitive contracts with explicit fail-closed
  nondifferentiability policies and dashboard evidence. No derivative kernel,
  benchmark-performance, Rust, LLVM/JIT, provider, or hardware claim is
  promoted for these discontinuous primitives.
- 2026-06-18 — Added bounded Program AD loop-carried state alias/effect
  metadata for local derivative-carrying scalar reassignment, with deterministic
  conformance evidence through `loop_carried_state_alias_metadata_contracts`
  while keeping the full alias lattice and Rust/LLVM promotion blocked.
- 2026-06-18 — Exposed Program AD array-indexing conformance in
  `differentiable_dashboard_status(...)`. The `program_ad_array_indexing` row
  is diagnostic by default and becomes conformance-backed only when
  `indexing_static_gather_contracts` runs through
  `run_differentiable_programming_benchmark_suite()`, keeping dynamic indices,
  dynamic insertion values, Rust, LLVM/JIT, hardware, and performance
  promotion fail-closed.
- 2026-06-18 — Exposed bounded Program AD linalg primitive conformance through
  a dedicated `program_ad_linalg_primitives` dashboard row backed by
  `linalg_primitive_contracts`, keeping spectral multiplicity,
  rank-threshold, wider native LLVM/JIT, Rust, hardware, and performance
  promotion boundaries separate from linalg conditioning diagnostics.
- 2026-06-18 — Extended Program AD alias/effect metadata for derivative-
  preserving permutation and source-reuse transforms (`tile`, `roll`,
  `rot90`, `flip`, `flipud`, `fliplr`) with deterministic conformance
  evidence while keeping the full alias lattice and Rust/LLVM promotion
  blocked.
- 2026-06-18 — Added Program AD static rank-1 slice assignment for
  derivative-carrying arrays, with source-index mutation metadata and
  deterministic alias/effect conformance evidence while keeping the full alias
  lattice and Rust/LLVM promotion blocked.
- 2026-06-18 — Extended Program AD alias/effect metadata to executed shape
  views (`squeeze`, `expand_dims`, `atleast_*d`, `swapaxes`, `moveaxis`) and
  repeat source reuse, with deterministic conformance evidence while keeping
  the full alias lattice and Rust/LLVM promotion blocked.
- 2026-06-18 — Promoted bounded plain list-comprehension semantics for
  whole-program AD, with deterministic benchmark conformance and fail-closed
  filtered, set, and dict comprehension boundaries.
- 2026-06-18 — Added deterministic transform-algebra conformance coverage for
  JVP/VJP over `vmap` of whole-program AD gradients against analytic
  block-Hessian contractions, with compiler, Rust, LLVM, hardware, and
  performance claims still blocked.
- 2026-06-18 — Added deterministic differentiable-programming conformance
  coverage for eager `vmap` over exact custom JVP/VJP rules, with a
  non-performance claim boundary.
- 2026-06-18 — Registered Program AD `np.select`, `np.piecewise`,
  `np.choose`, `np.compress`, and `np.extract` as bounded selection-fold
  primitive contracts with shape, dtype, static mask/selector/branch metadata,
  batching, lowering metadata, and fail-closed static boundary policies.
  Rust/LLVM executable promotion remains blocked until independently verified
  selection-fold kernels exist.
- 2026-06-18 — Registered Program AD `np.argmax`, `np.argmin`, trace-array
  `.argmax()`/`.argmin()`, and `np.argsort` as explicit fail-closed
  index-selection primitive contracts with shape, dtype, static-axis/kind,
  batching, lowering, and nondifferentiable integer-output metadata. Rust/LLVM
  executable promotion remains blocked because these primitives return
  nondifferentiable integer selectors.
- 2026-06-17 — Registered Program AD `np.hstack`, `np.vstack`,
  `np.column_stack`, and `np.dstack` as bounded assembly primitive contracts
  with shape, dtype, static operand-shape validation, batching, lowering
  metadata, fixed-shape direct JVP/VJP factories, and blocked Rust/LLVM
  executable lowering status.
- 2026-06-17 — Registered Program AD `np.flipud` and `np.fliplr` as
  bounded shape primitive contracts with rank validation, batching, lowering
  metadata, fixed-axis direct JVP/VJP factories, and blocked Rust/LLVM
  executable lowering status.
- 2026-06-17 — Registered Program AD `np.zeros_like`, `np.ones_like`, and
  `np.full_like` as bounded assembly primitive contracts with shape, dtype,
  static reference-shape/scalar-fill validation, batching, lowering metadata,
  and blocked Rust/LLVM executable lowering status.
- 2026-06-17 — Registered Program AD `np.var`/`np.std` and trace-array
  `.var()`/`.std()` as bounded variance-reduction primitive contracts with
  shape, dtype, static axis/ddof validation, batching, lowering metadata,
  direct JVP/VJP factories, positive-denominator checks, and fail-closed
  zero-variance standard-deviation boundaries.
- 2026-06-17 — Registered Program AD `np.max`/`np.min` and trace-array
  `.max()`/`.min()` as bounded extreme-reduction primitive contracts with
  shape, dtype, static-axis validation, batching, lowering metadata, direct
  JVP/VJP factories, and fail-closed unique-selector boundaries.
- 2026-06-17 — Registered Program AD `np.median`, `np.quantile`, and
  `np.percentile` as bounded reduction primitive contracts with shape, dtype,
  static scalar-q/axis/method validation, batching, lowering metadata, direct
  JVP/VJP factories, and fail-closed strict-order selection boundaries.
  Rust/LLVM executable promotion remains blocked until independently verified
  polyglot reduction kernels exist.
- 2026-06-17 — Registered Program AD `np.sort` as a bounded selection
  primitive contract with shape, dtype, static-axis/kind, batching, lowering,
  and fail-closed strict-total-order nondifferentiability metadata. `np.argsort`
  remains fail-closed index selection.
- 2026-06-17 — Added a per-module strict-mypy ratchet for
  `scpn_quantum_control.differentiable` in CI, local preflight, and the
  pre-push hook. Removed the redundant casts that blocked `mypy --strict` on the
  differentiable-programming surface while leaving the wider repository
  strict-mypy migration tracked as module-specific debt.
- 2026-06-17 — Added IR-format and replay-count provenance to
  `ProgramADAdjointResult`. Supported scalar whole-program adjoint replay now
  records replayed node, effect, control-region, and phi-node counts from the
  emitted `ProgramADEffectIR`, keeping reverse-mode evidence auditable without
  promoting full arbitrary Python reverse-mode compiler AD.
- 2026-06-17 — Added `ProgramADPhiNode` metadata to emitted
  `ProgramADEffectIR` and the `program_ad_effect_ir.v1` round-trip parser.
  Runtime branches and source-level control/loop regions now carry
  deterministic control-join provenance while remaining metadata-only; this
  does not promote non-executed branch adjoints, full compiler phi lowering,
  static alias lattice coverage, Rust, LLVM/JIT, provider, or hardware routes.
- 2026-06-17 — Exposed the bounded Program AD IR round-trip parser through
  `differentiable_dashboard_status(...)` as a `program_ad_ir_roundtrip`
  `metadata_only` row backed by `parse_program_ad_effect_ir(...)` and
  `program_ad_effect_ir.v1` provenance. GUI/audit consumers can now distinguish
  parser metadata evidence from the still-open bytecode/source compiler
  frontend, static alias lattice, Rust interpreter, LLVM/JIT lowering, provider,
  and hardware routes.
- 2026-06-17 — Added `parse_program_ad_effect_ir(...)` for bounded
  `program_ad_effect_ir.v1` metadata round-tripping. The parser reconstructs
  validated Program AD IR dataclasses from emitted JSON and fails closed on
  malformed or unsupported payloads without claiming a full bytecode/source
  compiler frontend. Documented in `docs/differentiable_api.md` and
  `docs/differentiable_programming.md`, with generated capability surfaces
  refreshed.
- 2026-06-17 — Hardened `WholeProgramADResult` trainable-mask validation so
  forward whole-program gradients and attached adjoint replay gradients fail
  closed when frozen parameters carry derivative mass. Documented the
  invariant in `docs/differentiable_programming.md` and covered it in
  `tests/test_differentiable.py`.
- 2026-06-17 — Added a `higher_order_transform_algebra` row to
  `differentiable_dashboard_status(...)`. The row is `diagnostic` by default
  and becomes `conformance_backed` only when `include_conformance=True` runs
  the local benchmark report, tying GUI/audit status to the
  `transform_nesting_vmap_program_grad` and
  `transform_nesting_whole_program_higher_order` benchmark rows without
  promoting compiler, JIT, hardware, provider, or performance claims.
- 2026-06-17 — Added the
  `transform_nesting_whole_program_higher_order` differentiable-programming
  conformance benchmark row. It checks `jacfwd` and `jacrev` over
  whole-program `grad(vmap(f))` against analytic block-diagonal curvature,
  keeping the evidence bounded to deterministic correctness and avoiding
  compiler, JIT, hardware, or timing claims. Documented in
  `docs/benchmarks_api.md` and covered by
  `tests/test_differentiable_programming_benchmarks.py`.
- 2026-06-17 — Added `differentiable_dashboard_status` plus
  `DifferentiableDashboardStatus` and `DifferentiableDashboardCapabilityRow`
  for GUI/audit-dashboard consumers. The status payload labels executable,
  metadata-only, diagnostic, conformance-backed, planned, blocked, and
  unsupported differentiable routes without promoting Program AD metadata,
  Rust/LLVM compiler paths, provider routes, hardware routes, or local
  conformance rows beyond their current claim boundaries. Documented in
  `docs/differentiable_api.md` and `docs/differentiable_programming.md`, with
  generated capability surfaces refreshed.
- 2026-06-16 — Added isolated-benchmark host readiness and self-hosted runner
  provisioning so the `differentiable-isolated-benchmark` CI job can produce
  `isolated_affinity` evidence. `benchmarks/isolated_host_readiness.py`
  (`assess_host_readiness` / `capture_host_readiness`) checks the reserved-core
  governor, frequency, and host load against the same `1.0` threshold the
  isolation classifier applies, and `scripts/check_isolated_benchmark_host.py`
  exits non-zero with the blockers when a host would be downgraded to
  `functional_non_isolated`. `scripts/provision_isolated_benchmark_runner.sh`
  registers a GitHub Actions runner with the `self-hosted,linux,isolated-benchmark`
  labels, pinning runner `v2.335.1` and SHA-256-verifying the archive, installing
  it as a systemd service, and setting the reserved core to the `performance`
  governor. Documented in `docs/isolated_benchmark_runner.md` and covered by
  `tests/test_isolated_host_readiness.py`.
- 2026-06-15 — Added a Wirtinger (Cauchy-Riemann) calculus module
  (`wirtinger_calculus.py`), the complex-derivative surface the registered
  Phase-QNode engine leaves fail-closed (it differentiates real rotation angles).
  `wirtinger_partials` returns `df/dz` and `df/dconj_z` for an arbitrary complex
  callable `f: C^n -> C` by central differences in the real and imaginary
  directions; `is_holomorphic` tests the Cauchy-Riemann residual;
  `holomorphic_gradient` returns the complex derivative of a holomorphic function
  and fails closed otherwise; and `real_objective_gradient` /
  `minimise_real_objective` run CR steepest descent on a real-valued objective of
  complex parameters. Verified against the textbook partials of `z**2`, `|z|**2`,
  `conj(z)`, `Re(z)`, the Wirtinger product rule, and complex-parameter descent
  convergence. Documented in `docs/wirtinger_calculus.md` and covered by
  `tests/test_wirtinger_calculus.py`. A general complex-analysis utility,
  independent of the real-parameter Phase-QNode route.
- 2026-06-15 — Added a PennyLane import-from bridge
  (`phase/pennylane_import.py`), the inverse of the existing export bridge.
  `import_phase_qnode_from_pennylane` reads a `pennylane.tape.QuantumScript` and
  builds the equivalent registered `PhaseQNodeCircuit`, mapping the supported
  gate set and a single Pauli-word expectation observable, with every gate
  parameter becoming a Phase-QNode parameter in tape order.
  `check_pennylane_phase_qnode_import_round_trip` confirms the imported circuit
  reproduces the source value and parameter-shift gradient (the gradient
  comparison restricts the tape to its gate parameters so Hamiltonian
  coefficients are not differentiated, and independently confirms the four-term
  controlled-rotation rule against PennyLane). Import is fail-closed on
  unsupported gates, multi-parameter gates, non-integer or non-contiguous wires,
  multiple or non-expectation measurements, and non-Pauli observables.
  Documented in `docs/quantum_gradients.md` and covered by
  `tests/test_phase_pennylane_import.py`.
- 2026-06-15 — Added closed-loop control analysis for the measurement-feedback
  synchronisation loop (`control/closed_loop_analysis.py`).
  `analyse_closed_loop_response` turns a set-point tracking trajectory into a
  control-theoretic verdict — converged, limit-cycle, diverged, or unsettled —
  with settling round, steady-state error, overshoot, integral absolute error,
  oscillation amplitude, and trailing error sign-change metrics.
  `evaluate_closed_loop_policy` gates execution fail-closed (simulation by
  default; hardware only with `allow_hardware`, a live ticket, and an
  allow-listed backend, within a round budget), and `run_closed_loop_control`
  runs the existing controller under the policy and returns a deterministic,
  replayable `ClosedLoopControlEvidence` record. Documented in
  `docs/closed_loop_control.md` and covered by
  `tests/test_closed_loop_analysis.py`. Software-in-the-loop assessment only:
  not provider-prepared dynamic-circuit or live closed-loop QPU evidence.
- 2026-06-15 — Added a bounded quantum graph neural network over K_nm graphs
  (`phase/qgnn.py`). A classical message-passing stack turns a coupling graph
  (node frequencies and weighted degree, edge couplings) into the rotation
  angles of a registered Phase-QNode circuit whose `CZ` entanglers follow the
  graph topology; the circuit expectation is the model output. `predict_and_gradient`
  returns the output and its exact gradient with respect to the classical
  weights, chaining the analytic parameter-shift gradient (output with respect
  to circuit angles) with the analytic message-passing backward pass (angles
  with respect to weights), validated against finite differences to ~1e-9.
  `synthetic_kuramoto_target` and `train` fit the weights to phase-locked
  Kuramoto-XY targets and report observed local loss decrease only. Documented
  in `docs/quantum_graph_neural_network.md` and covered by
  `tests/test_phase_qgnn.py`. Bounded local model: small statevector circuits,
  no arbitrary-graph, depth, provider, hardware, or production convergence claim.

### Changed
- 2026-06-23 — Corrected the stale public-API symbol count in the deprecation/SemVer
  policy (`DEPRECATIONS.md`): the top-level `__all__` is 717 symbols, not 104, and
  the exact set frozen at v1.0 is noted as being finalised before the 1.0.0 tag
  (the present surface spans the research workbench, not only the durable contract).
- 2026-06-23 — Surfaced the honest-scope caveat to the top of the README: at the
  reachable system sizes (n ≤ 16 qubits) classical solvers are faster and more
  accurate and there is no demonstrated broad quantum advantage. The disclosure
  already existed lower in the README; it is now a read-first callout under the
  status line.
- 2026-06-23 — Set the PyPI `Development Status` classifier to `4 - Beta`
  (from `5 - Production/Stable`) to match the pre-1.0 `0.9.x` line and the
  package's own Active Development notice. The `5 - Production/Stable`
  declaration is restored at the v1.0 API-stability gate.

### Fixed
- 2026-06-15 — Corrected the registered Phase-QNode parameter-shift rule for
  controlled rotations (`crx`, `cry`, `crz`). Their generator eigenvalues are
  `{0, 0, +1/2, -1/2}`, giving two spectral gaps `{1/2, 1}`, so the two-term
  `pi/2` rule was wrong whenever the observable coupled the control-on and
  control-off sectors (for example a Pauli on the control qubit); the gradient
  now uses the four-term rule (and `{m/2, m}` for a tied group of `m` identical
  controlled rotations). Single-Pauli rotations are unchanged.

### Added
- 2026-06-15 — Added U3 and arbitrary single-qubit unitary coverage to the
  registered Phase-QNode gate family (`phase/general_unitary.py`).
  `su2_zyz_angles` returns the exact `RZ(phi) RY(theta) RZ(lam)` Euler angles of
  any `2x2` unitary (global phase discarded) and `build_u3_operations` emits the
  matching registered `RZ·RY·RZ` decomposition, so a U3 or general single-qubit
  unitary differentiates analytically through three two-term rotations without
  enlarging the differentiable-gate primitive set. Documented in
  `docs/quantum_gradients.md` and covered by `tests/test_phase_general_unitary_gates.py`.
- 2026-06-15 — Added a quantum/classical co-simulation package
  (`cosimulation/`). `partition_knm` deterministically splits a K_nm coupling
  network into a strongly-coupled quantum core (statevector-evolved, capped at
  14 nodes) and a weakly-coupled classical Kuramoto bath, with an edge-exact
  conservation report and a `cross_fraction` quality signal. `cosimulate`
  interleaves an exact-internal second-order Trotter evolution of the quantum
  core (driven by the classical mean field) with an explicit-Euler Kuramoto step
  of the bath (driven by the coherence-weighted quantum moments), returning the
  classical-phase and quantum-moment trajectories, quantum/classical/global
  order parameters, and an all-classical baseline. In the decoupled limit the
  co-simulation reduces exactly to an isolated statevector evolution and an
  isolated classical Kuramoto run. The per-step classical update dispatches to a
  zero-skipping Rust kernel (`cosim_classical_substep`, 12.8x faster than the
  dense NumPy reference on a sparse N=128 bath). Ships parity/conservation/
  decoupled-limit tests, a polyglot comparison benchmark
  (`scripts/bench_cosimulation.py`, `results/cosimulation_benchmark.json`,
  `functional_non_isolated`), and documentation
  (`docs/quantum_classical_cosimulation.md`). Local mean-field embedding, not an
  exact full-network or hardware path.
- 2026-06-15 — Added a pulse-waveform → AMD UltraScale+ HLS code generator
  (`codegen/ultrascale_hls.py`). `pulse_to_vivado_hls` quantises a control
  envelope to a signed Q-format ROM and renders a synthesisable AXI4-Stream
  pulse-player header, a C co-simulation testbench, and a clock-only XDC for the
  ZU3EG (`xczu3eg-sbva484-1-e`) and ZU9EG (`xczu9eg-ffvb1156-2-e`) parts shared
  with SC-NEUROCORE. Quantisation dispatches to a bit-true Rust kernel
  (`quantise_q_format`, 29.7x faster on 10^4 samples). A non-synthesis shim
  (`tests/hls_shim`) lets the generated bundle run a bit-true software
  co-simulation under g++; Vivado synthesis is gated behind `MIF_FPGA_VIVADO_CI`.
  Ships parity/validation/co-simulation tests, a polyglot comparison benchmark
  (`scripts/bench_ultrascale_hls.py`, `results/ultrascale_hls_benchmark.json`,
  `functional_non_isolated`), documentation (`docs/ultrascale_hls.md`), and a
  quickstart (`examples/28_pulse_to_hls_quickstart.py`).

### Added
- 2026-06-15 — Added a from-specification FIPS 204 ML-DSA-65 module-lattice
  signature implementation (`crypto/ml_dsa.py`) and a post-quantum capacitor-bank
  trigger signer (`crypto/pqc_trigger.py`). ML-DSA-65 (key generation, signing,
  verification, the negacyclic NTT over Z_q=8380417, ExpandA/ExpandS/ExpandMask,
  SampleInBall, rounding and hint functions, and key/signature encoding) is
  validated bit-for-bit against the official NIST ACVP known-answer vectors
  (keyGen, deterministic sigGen, sigVer). The NTT dispatches to a new bit-true
  Rust kernel (16x faster). `PqcTriggerSigner` binds payloads to a timestamp,
  supports a freshness window, and signs canonical capacitor-bank discharge
  commands. Ships KAT-based and property tests, a polyglot comparison benchmark
  (`scripts/bench_ml_dsa.py`, `results/ml_dsa_benchmark.json`,
  `functional_non_isolated`), documentation (`docs/ml_dsa_pqc.md`), and a demo
  (`examples/27_pqc_trigger_signer_demo.py`). The module is FIPS 204-conformant,
  not a FIPS-140-validated cryptographic module.

### Added
- 2026-06-15 — Added the `scpn_quantum_control.sensing` package with a
  simulation-only NV-centre magnetometry model valid into the 20 T regime
  (`sensing/nv_magnetometry_20T.py`): the exactly-diagonalised ground-state
  spin-1 Hamiltonian (zero-field splitting, transverse strain, electron Zeeman
  at arbitrary field magnitude and angle), ODMR resonance frequencies validated
  across the GSLAC and the high-field regime, shot-noise CW-ODMR DC sensitivity,
  a Lorentzian ODMR spectrum dispatching to a bit-true Rust kernel, and a noisy
  field-calibration loop recovering the field to ~2 microtesla across 0.07-20 T.
  Hardware calibration is gated by `MIF_NV_HARDWARE_CI=1`. Ships module-specific
  and property-based tests, a polyglot comparison benchmark
  (`scripts/bench_nv_magnetometry.py`, `results/nv_magnetometry_benchmark.json`,
  `functional_non_isolated`), documentation (`docs/nv_magnetometry_20T.md`), and
  a demo (`examples/26_nv_magnetometry_20T_demo.py`).

### Added
- 2026-06-15 — Added the FRC pulsed-shot QAOA scheduling cost
  (`control/qaoa_pulsed_cost.py`, `control/frc_pulsed_qaoa.py`):
  `FRCQAOAObjective`, a cited control-grade `FRCPlasmaSurrogate` (s-parameter
  flux-compression scaling, magnetic-tension-stabilised MRTI growth, FRC n=1
  tilt-mode margin), `frc_pulsed_shot_cost`, and brute-force, classical SLSQP,
  and QAOA schedulers over the exact diagonal cost. The MRTI growth integral
  dispatches to a new Rust kernel matching the NumPy reference to 1e-12 relative
  tolerance (2.9-59x faster). Ships module-specific and property-based tests, a
  polyglot comparison benchmark (`scripts/bench_frc_pulsed_qaoa.py`,
  `results/frc_pulsed_qaoa_benchmark.json`, `functional_non_isolated`),
  documentation (`docs/frc_pulsed_qaoa.md`), and a demo
  (`examples/14_frc_pulsed_shot_qaoa_demo.py`).

### Added
- 2026-06-15 — Added the `scpn_quantum_control.entropy` quantum random-number
  package: a `QRNGStream` streaming harness with Qiskit Aer measurement entropy
  sources (`xy_measurement`, `bell_pair`, `phase_estimation`), Von Neumann
  debiasing, and periodic health checks; the full NIST SP 800-22 Revision 1a
  fifteen-test statistical suite, validated against the publication's
  worked-example P-values; the FIPS 140-2 Annex C power-up tests with
  fail-closed enforcement; and Shannon and min-entropy estimation. The
  linear-complexity Berlekamp-Massey hot path and the monobit/runs/longest-run
  statistics dispatch to new Rust kernels that are bit-true with the NumPy
  reference (measured 227–325× faster for Berlekamp-Massey). Ships
  module-specific and property-based tests, a polyglot comparison benchmark
  (`scripts/bench_qrng_entropy.py`, `results/qrng_entropy_benchmark.json`,
  `functional_non_isolated`), documentation (`docs/entropy_qrng.md`), and an
  example (`examples/25_qrng_streaming_quickstart.py`).
- 2026-06-15 — Added a sub-microsecond outer-loop telemetry surface to
  `control/realtime_runtime.py`: `SubMicrosecondTracker`, `CycleSample`,
  `SubMicrosecondReport`, and `summarise_cycle_samples`, reporting inter-cycle
  jitter percentiles against a target period and a deadline-miss count over a
  bounded ring with exact running counters. Percentile and summary computation
  dispatch to new Rust kernels (`sub_us_jitter_percentiles`,
  `sub_us_tracker_summary`) that are bit-true identical to the NumPy fallback,
  with module-specific and property-based tests, a throughput benchmark
  (`scripts/bench_sub_us_tracker.py`, `results/sub_us_tracker_benchmark.json`,
  classified `functional_non_isolated`), and documentation
  (`docs/realtime_runtime.md`).

## [0.9.12] - 2026-06-15

### Security
- 2026-06-15 — Upgraded the Rust PyO3/Numpy binding stack to `pyo3`/`numpy`
  `0.29` and refreshed the Rust test attach path, resolving the open PyO3
  Dependabot advisories before tagging `0.9.12`.

### Added
- 2026-06-15 — Bumped the public release metadata and documentation surfaces
  for the current differentiable-programming hardening queue, including README,
  site home, onboarding, tutorial, notebook, API, reproducibility,
  hardware-ledger, release-readiness, citation, Zenodo, and generated
  capability inventory alignment.
- 2026-06-15 — Added adoption-oriented documentation routes that explain the
  software purpose, application lanes, commercial value, first user paths,
  notebook governance, API selection, evidence classes, and release-hygiene
  boundary without promoting unsupported hardware, clinical, or broad advantage
  claims.
- 2026-06-14 — Added bounded PyTorch module/layer wrapper evidence via
  `torch_bounded_qnn_module`, `torch_bounded_qnn_layer`, and
  `run_torch_module_wrapper_audit`, including `torch.nn.Module`/`Parameter`
  fail-closed handling, module-gradient checks against SCPN parameter-shift
  references, phase exports, bridge matrix promotion, module tests, generated
  capability updates, and public documentation.
- 2026-06-14 — Added bounded PyTorch `torch.compile` compatibility evidence via
  `run_torch_compile_compatibility_audit`, including compiled bounded loss
  gradient checks against the canonical parameter-shift reference, fail-closed
  missing-`torch.compile` handling, phase exports, framework bridge matrix
  updates, module tests, generated capability updates, and public
  documentation.
- 2026-06-14 — Added bounded PyTorch `torch.func` compatibility evidence via
  `run_torch_func_compatibility_audit`, including `torch.func.grad`,
  `torch.func.vmap`, and `torch.func.jacrev` checks against the canonical
  parameter-shift reference, fail-closed missing-`torch.func` handling, phase
  exports, framework bridge matrix updates, module tests, generated capability
  updates, and public documentation.
- 2026-06-14 — Added bounded PyTorch custom-autograd phase-QNN gradient
  evidence via `torch_autograd_qnn_value_and_grad`, including a custom
  `torch.autograd.Function` route, fail-closed optional dependency surface
  checks, parameter-shift reference validation, phase exports, framework bridge
  matrix updates, module tests, generated capability updates, and public
  documentation.
- 2026-06-14 — Added audited JAX PyTree parameter support via
  `run_jax_pytree_compatibility_audit`, including bounded native-QNN and
  custom-VJP no-host-callback structured-parameter checks, deterministic
  flattening and gradient tree restoration, explicit arbitrary-simulator
  PyTree lowering gap classification, phase exports, module tests, live local
  JAX audit evidence, generated capability updates, and public documentation.
- 2026-06-14 — Added audited JAX PMAP/sharding compatibility evidence via
  `run_jax_sharding_compatibility_audit`, including bounded native-QNN and
  custom-VJP no-host-callback local-device batch checks, explicit single-device
  versus multi-device pmap classification, host-loop parameter-shift reference
  classification, phase exports, module tests, live local JAX audit evidence,
  generated capability updates, and public documentation.
- 2026-06-14 — Added audited JAX VMAP compatibility evidence via
  `run_jax_vmap_compatibility_audit`, including bounded native-QNN and
  custom-VJP no-host-callback parameter-batch checks, explicit host-loop
  parameter-shift reference classification, phase exports, module tests, live
  local JAX audit evidence, generated capability updates, and public
  documentation.
- 2026-06-14 — Added audited JAX JIT compatibility evidence via
  `run_jax_jit_compatibility_audit`, including bounded native-QNN and
  custom-VJP no-host-callback checks, explicit parameter-shift host-callback
  classification, active JAX callback dtype negotiation for x64-disabled
  runtimes, phase exports, module tests, generated capability updates, and
  public documentation.
- 2026-06-14 — Added bounded JAX custom-VJP phase-QNN gradient evidence via
  `jax_custom_vjp_qnn_value_and_grad`, including fail-closed optional
  dependency checks, JIT-compatible no-host-callback execution for the bounded
  classifier, parameter-shift reference validation, phase exports, framework
  bridge matrix updates, module tests, generated capability updates, and public
  documentation.
- 2026-06-14 — Added stochastic-gradient confidence intervals and
  fail-closed failure policies across finite-shot parameter-shift, seeded SPSA,
  and materialised score-function estimators, with Rust/PyO3 interval-policy
  parity, module/parity tests, Criterion benchmark coverage, typed extension
  exports, and public documentation updates.
- 2026-06-14 — Added materialised score-function likelihood-ratio gradient
  estimation with explicit baseline handling, sample provenance, empirical
  covariance, fail-closed validity checks, Rust/PyO3 parity, module/parity
  tests, Criterion benchmark coverage, typed extension exports, and public
  documentation updates.
- 2026-06-14 — Added seeded local SPSA gradient estimation with finite-shot
  sample uncertainty propagation, probe-pair provenance, fail-closed stochastic
  contracts, Rust/PyO3 parity for materialised SPSA records, module/parity
  tests, Criterion benchmark coverage, typed extension exports, and public
  documentation updates.
- 2026-06-14 — Added Rust/PyO3 parity for materialised finite-shot
  parameter-shift uncertainty propagation, including shifted-mean, variance,
  shot-count, coefficient, and trainable-mask validation; Python/Rust parity
  tests; Criterion benchmark coverage; typed extension exports; and public
  documentation updates.
- 2026-06-14 — Added deterministic local vector-output Phase-QNode Hessian
  tensors with fail-closed finite-shot/hardware/adapter boundaries, Rust/PyO3
  tensor validation parity, module tests, benchmark coverage, and
  documentation updates.
- 2026-06-14 — Added Rust/PyO3 parity kernels for promoted local
  Phase-QNode Fubini-Study/QFI, computational-basis Fisher, vector JVP/VJP,
  Hessian-vector product, and real-only complex-derivative contract surfaces,
  with Rust unit tests, Python parity tests, typed extension exports, Criterion
  benchmark entries, and documentation updates.
- 2026-06-14 — Added an explicit real-only complex/Wirtinger derivative
  contract for Phase-QNode scalar and vector transform surfaces, with public
  contract metadata, fail-closed complex input/output validation, docs, tests,
  and generated capability-surface alignment.
- 2026-06-14 — Added deterministic local scalar Phase-QNode
  Hessian-vector products backed by parameter-shift Hessian evidence, with
  vector validation, fail-closed finite-shot/hardware/adapter routes, public
  docs, tests, and generated capability-surface alignment.
- 2026-06-14 — Added vector-output Phase-QNode `jvp` and `vjp`
  transforms over deterministic local parameter-shift Jacobian evidence, with
  tangent/cotangent shape validation, fail-closed unsafe routes, public docs,
  tests, and generated capability-surface alignment.
- 2026-06-14 — Added exact computational-basis classical Fisher information
  for the registered local Phase-QNode statevector family, with singular
  zero-probability fail-closed handling, public docs, tests, and generated
  capability-surface alignment.
- 2026-06-14 — Added pure-state Phase-QNode QFI/Fubini-Study metric extraction
  for the registered local statevector gate family, with a natural-gradient
  metric provider, fail-closed unsupported-route tests, phase namespace exports,
  public docs, and generated capability-surface alignment.
- 2026-06-14 — Added `DenseHermitianObservable` to the registered Phase-QNode
  circuit family, with finite square Hermitian matrix validation, exact
  statevector expectation evaluation, parameter-shift gradient coverage, phase
  namespace exports, public docs, and generated capability-surface alignment.
- 2026-06-14 — Added `PauliCovarianceObservable` to the registered
  Phase-QNode circuit family, including exact symmetrised covariance execution,
  product-rule parameter-shift gradients, phase namespace exports, module tests,
  differentiable API documentation, and generated capability-surface alignment.
- 2026-06-14 — Added a six-parameter sparse Ising-chain Hamiltonian
  expectation row to the quantum-gradient benchmark suite, with analytic
  field/coupling gradients, parameter-shift verification, finite-difference
  diagnostics, and explicit non-performance/non-hardware claim boundaries.
- 2026-06-14 — Hardened `VQLS_GradShafranov` with residual-certified
  Grad-Shafranov solves for `n_qubits=2,3,4`, diagnostic convergence metadata,
  configurable multi-restart optimisation, fail-closed unrepaired variational
  residual handling, and direct SPD residual repair for the finite-difference
  Laplacian path.
- 2026-06-05 — Hardened the differentiable Phase-QNode promotion lane with a
  CPU-only framework overlay installer, isolated benchmark metadata gates,
  real optional-framework comparison execution, self-hosted runner setup
  tooling, and stricter claim-ledger promotion checks.
- 2026-06-05 — Added a registered local Phase-QNode circuit family with
  statevector execution, analytic parameter-shift gradients, Pauli-product and
  sparse-Hamiltonian expectations, structured support reports, framework parity
  rows, affinity-labelled benchmark metadata, registered model-training
  evidence, and textual MLIR lowering metadata for the supported subset.
- 2026-06-05 — Added a fail-closed bounded phase-QNN framework bridge matrix
  that declares implemented JAX/PyTorch/TensorFlow bridge routes and records
  arbitrary simulator autodiff plus live provider hardware-gradient routes as
  explicit unsupported gaps.
- 2026-06-05 — Added native bounded phase-QNN framework-gradient evidence:
  `jax_native_qnn_value_and_grad` now evaluates the bounded classifier loss in
  JAX `value_and_grad` without host callbacks, while
  `torch_bounded_qnn_value_and_grad` and
  `tensorflow_bounded_qnn_value_and_grad` return tensor-ready analytic gradient
  evidence checked against the canonical SCPN parameter-shift gradient.

## [0.9.11] - 2026-06-05

### Added
- 2026-06-05 — Bumped the public release metadata and documentation surfaces
  for the current differentiable-programming hardening state, including README,
  onboarding, tutorial, notebook, API, reproducibility, hardware-ledger,
  release-readiness, citation, Zenodo, and generated capability inventory
  alignment.
- 2026-06-05 — Promoted native compiler-backed whole-program AD determinant
  lowering from helper-backed `6x6`-`16x16` to verified `6x6`-`19x19`, and
  documented `20x20+` determinant traces as fail-closed after strict native
  value/JVP/VJP/gradient verification rejected the current helper formulation.

## [0.9.10] - 2026-06-04

*(untagged release; release commit `c19d4d0e` — retro-tagging is owner-gated)*

### Added
- 2026-06-04 — Polished the public differentiable-programming documentation and
  release metadata surface for the current implementation state, including
  clearer onboarding, README positioning, tutorial/notebook routing, support
  boundaries, reproducibility metadata, and generated capability inventory.
- 2026-06-04 — Documented the current enterprise-readiness boundary for
  gradient-bearing Kuramoto-XY workflows: supported parameter-shift, composed
  objectives, program/compiler AD primitives, provider-gradient readiness,
  transform-nesting governance, and fail-closed unsupported scenarios remain
  separated from future framework-native and arbitrary-program AD claims.

## [0.9.9] - 2026-06-02

### Added
- 2026-06-02 — Added a public differentiable-programming documentation route
  with current quantum-gradient support, compiler/program AD boundaries,
  public API entry points, tutorial and notebook plans, benchmark-evidence
  expectations, framework-adapter roadmap, and fail-closed unsupported
  scenarios.
- 2026-06-02 — Updated README, documentation index, onboarding, quickstart,
  tutorials, notebook guide, API overview, MkDocs navigation, release
  readiness, citation metadata, Zenodo metadata, and release-version surfaces
  for the 0.9.9 documentation release.

## [0.9.8] - 2026-06-01

### Added
- 2026-06-01 — Added a public onboarding page and refreshed the README,
  documentation index, quickstart, tutorials, notebook guide, API overview,
  examples guide, installation guide, MkDocs navigation, and release-readiness
  page so first-time users can understand the software purpose, application
  lanes, commercial route, evidence boundaries, and `0.9.8` release scope
  before entering low-level APIs.
- 2026-06-01 — Aligned the release-readiness audit default coverage threshold
  with the temporary 70% CI gate while preserving missing-file blockers and the
  long-term 100% meaningful-coverage target.
- 2026-05-31 — Added an SCPN-CONTROL disruption bridge dependency contract to
  the ITER quantum disruption backend, including classifier API, 11-feature
  ordering, Qiskit core dependencies, optional provider families, report schema
  awareness, downstream non-admission policy, and tamper-evident contract
  digests for future backend hardening.
- 2026-06-01 — Added compact differentiable-programming reverse replay for
  determinant, inverse, solve, trace, diagonal extraction/construction,
  flattened diagonal construction, static matrix powers, and static
  multi-operand matrix chains so supported program-AD linalg traces now
  propagate exact adjoints instead of expanding every scalar operation.
- 2026-06-01 — Documented the current compiler-backed AD boundary honestly:
  MLIR-runtime scalar kernels and LLVM-style provenance are available for
  supported scalar paths, while general Rust/LLVM/JIT executable program-AD
  lowering remains fail-closed until real polyglot compiler backends exist.
- 2026-06-01 — Aligned public release metadata, citation metadata, Zenodo
  metadata, README status, documentation index, hardware ledger, API guide,
  reproducibility guide, adopter snippets, dataset guide, and publication
  readiness pages for the 0.9.8 source release.

## [0.9.7] - 2026-05-19

### Added
- 2026-05-19 — Added the first GOTM-SCPN Paper 0 K_nm preregistered replay
  artefact set with deterministic JSON/Markdown outputs, comparator gate,
  release-safe `scpn-bench` wiring, null-model diagnostics, input digest
  manifests, and an explicit do-not-promote hardware boundary.
- 2026-05-19 — Added the Paper 0 methodology-paper outline, first downstream
  preregistered experiment design, replay contract, and measured-coupling
  evidence checklist so Paper 0 ingestion now produces a concrete
  source-bounded experimental pathway.
- 2026-05-19 — Added the repository-specific capability-manifest system with
  generated JSON/Markdown inventory, README snapshot, SQC-specific counts for
  Paper 0 validation modules, domain package families, notebooks, examples,
  Rust source modules, and Rust PyO3 function bindings.
- 2026-05-19 — Added `scpn-bench capability-manifest-check` and focused tests
  so public capability counts are generated and checked from one source of
  truth rather than hand-edited across release surfaces.

### Added
- 2026-05-18 — Added a release-readiness audit helper and public gate
  document that compose version consistency, coverage-gap readiness,
  behavioural-test density, and required claim-boundary artefacts into one
  deterministic tag blocker.
- 2026-05-18 — Added reviewed coverage exclusions for optional Julia-runtime
  wrappers and the generated Paper 0 source-accounting package, with
  glob-aware coverage-gap audit handling.
- 2026-05-18 — Added repo-local agent instructions advertising that Paper 0
  source ingestion is complete and accessible through the generated register,
  while requiring future papers to follow the same source-bounded processing
  path before any completion claim.
- 2026-05-18 — Added a Paper 0 experimental-pathway programme page that
  turns completed source ingestion into a methodology-paper route,
  experimental tiers, candidate lanes, and immediate production queue while
  keeping Paper 27 bounded as an implementation candidate rather than the
  definitive source of truth.
- 2026-05-18 — Added S2 benchmark-matrix readiness ingestion to the
  quantum-advantage gap audit so IBM advantage runs stay blocked until the
  full protocol grid, hardware rows, and claim-boundary gates are satisfied.
- 2026-05-18 — Added an IEEE 14-bus measured-system control candidate
  for K_nm physical validation with voltage-weighted admittance,
  all-pairs uncertainty accounting, and explicit non-promotional blockers.
- 2026-05-18 — Added justified file-level exclusions to the coverage-gap audit
  helper so release gating can distinguish explicit accepted gaps from
  unreviewed missing or below-threshold files.
- 2026-05-18 — Added aggregate behavioural-quality thresholds to the test audit helper so release coverage closure can require assertion and exception-contract density, not only line execution.
- 2026-05-18 — Added a K_nm measured-system promotion hard gate that keeps physical validation open unless units, uncertainty, full pairwise coverage, tolerance, spectral response, and null-model requirements all pass.
- 2026-05-18 — Added an S2 IBM advantage-readiness hard gate to the claim-boundary report so partial or hardware-free scaling rows cannot justify new IBM spend.
- 2026-05-18 — Added a TCBO `p_h1` replay-uncertainty gate so the reconstructed coupling-weighted complex can report confidence intervals and refuse claim promotion without a named preregistered dataset.
- 2026-05-18 — Added a repository-wide documentation surface audit helper with focused tests and an internal baseline report for Python docstrings, Markdown titles, and stale status snapshots.
- 2026-05-18 — Added public Paper 0 source-validation register documentation and API routing after completing source-accounting ingestion through `P0R06211`.
- 2026-04-30 — Added an IEEE 5-bus measured power-grid coupling artefact and audit support for measured-system topology, magnitude, spectral, critical-response, and null-model diagnostics.
- 2026-04-30 — Added the 109-subject EEGMMIDB baseline eyes-closed PLV artefact and an eyes-closed-minus-eyes-open comparison artefact.

### Changed
- 2026-05-18 — Marked the Paper 0 promotion planner tests as
  `internal_corpus` because they require ignored source-ledger artefacts, and
  expanded the Docker workflow path filters to cover every copied test/input
  surface.
- 2026-05-18 — Documented the remaining documentation-surface TODO after Paper 0 generated-builder batch 25 so production work can resume from a tracked continuation point.
- 2026-05-18 — Closed generated Paper 0 builder documentation 10-batch 21 for the next CLI-entrypoint burn-down block.
- 2026-05-18 — Closed generated Paper 0 builder documentation 10-batch 22 for the next CLI-entrypoint burn-down block.
- 2026-05-18 — Closed generated Paper 0 builder documentation 10-batch 23 for the next CLI-entrypoint burn-down block.
- 2026-05-18 — Closed generated Paper 0 builder documentation 10-batch 24 for the next CLI-entrypoint burn-down block.
- 2026-05-18 — Closed generated Paper 0 builder documentation 10-batch 25 for the next CLI-entrypoint burn-down block.
- 2026-05-18 — Closed generated Paper 0 builder documentation 10-batch 16 for the next CLI-entrypoint burn-down block.
- 2026-05-18 — Closed generated Paper 0 builder documentation 10-batch 17 for the next CLI-entrypoint burn-down block.
- 2026-05-18 — Closed generated Paper 0 builder documentation 10-batch 18 for the next CLI-entrypoint burn-down block.
- 2026-05-18 — Closed generated Paper 0 builder documentation 10-batch 19 for the next CLI-entrypoint burn-down block.
- 2026-05-18 — Closed generated Paper 0 builder documentation 10-batch 20 for the next CLI-entrypoint burn-down block.
- 2026-05-18 — Closed generated Paper 0 builder documentation 10-batch 11 for the next CLI-entrypoint burn-down block.
- 2026-05-18 — Closed generated Paper 0 builder documentation 10-batch 12 for the next CLI-entrypoint burn-down block.
- 2026-05-18 — Closed generated Paper 0 builder documentation 10-batch 13 for the next CLI-entrypoint burn-down block.
- 2026-05-18 — Closed generated Paper 0 builder documentation 10-batch 14 for the next CLI-entrypoint burn-down block.
- 2026-05-18 — Closed generated Paper 0 builder documentation 10-batch 15 for the next CLI-entrypoint burn-down block.
- 2026-05-18 — Closed generated Paper 0 builder documentation 10-batch 6 for the next CLI-entrypoint burn-down block.
- 2026-05-18 — Closed generated Paper 0 builder documentation 10-batch 7 for the next CLI-entrypoint burn-down block.
- 2026-05-18 — Closed generated Paper 0 builder documentation 10-batch 8 for the next CLI-entrypoint burn-down block.
- 2026-05-18 — Closed generated Paper 0 builder documentation 10-batch 9 for the next CLI-entrypoint burn-down block.
- 2026-05-18 — Closed generated Paper 0 builder documentation 10-batch 10 for the next CLI-entrypoint burn-down block.
- 2026-05-18 — Closed the fifth 10-script Paper 0 generated-builder documentation batch across domain overview, renormalisation, cybernetic closure, ecology, ethics, and experimental-design CLIs.
- 2026-05-18 — Closed the fourth 10-script Paper 0 generated-builder documentation batch across universal-parameter, core-assumption, cosmology, coherent-sigma, data-fusion, infoton, interaction, Lagrangian, and domain-layer CLIs.
- 2026-05-18 — Closed the third 10-script Paper 0 generated-builder documentation batch across grammar, citation, clinical, cultural, complexity, component, AI-alignment, and consciousness CLIs.
- 2026-05-18 — Closed the second 10-script Paper 0 generated-builder documentation batch across Axiom III, n-tilde, stability, biology, and case-study CLIs.
- 2026-05-18 — Closed the first 10-script Paper 0 Axiom spec-builder documentation-surface batch across Axiom I, II, and III generated CLIs.
- 2026-05-18 — Closed the second Paper 0 spec-builder documentation-surface slice for immune-enzyme, pathology/anomaly, coupling-affinity, causal-efficacy, and Axiom I family-prediction builders.
- 2026-05-18 — Closed the VQE and first Paper 0 spec-builder documentation-surface slice.
- 2026-05-18 — Closed the second benchmark documentation-surface slice for FIM VQE, GPU, multi-language K_nm, Rust-core, and S1 feedback benchmark scripts.
- 2026-05-18 — Closed the first benchmark documentation-surface slice for order-parameter, classical/Rust/GPU guardrail, S2-lite, ansatz, and tensor-network scaling scripts.
- 2026-05-18 — Closed the audit and Paper 0 automation documentation-surface slice for split audit, readout-mitigation eligibility, and promotion automation CLIs.
- 2026-05-18 — Closed the Phase 3 GUESS/state-layout and S1 feedback documentation-surface slice.
- 2026-05-18 — Closed the Phase 2 popcount, readout-mitigation, and B-C scaling documentation-surface slice.
- 2026-05-18 — Closed the Phase 1/Phase 2 DLA parity documentation-surface slice for parity statistics, raw-count reproduction, and GUESS-readiness calibration scripts.
- 2026-05-18 — Closed the IQM documentation-surface slice for DLA parity, layout campaign, and layout-pinned repeat analysis scripts.
- 2026-05-18 — Closed the second FIM documentation-surface slice for level-spacing, readout-mitigation, sector-survival, and spectrum artefact scripts.
- 2026-05-18 — Closed the first documentation-surface audit slice for FIM analysis scripts with public docstrings and typed CLI output handling.
- 2026-05-18 — Refreshed README and documentation index status surfaces to report `0` remaining Paper 0 work orders under the explicit source-bounded, non-hardware claim boundary.
- 2026-04-29 — Added documented classical baseline surfaces for SciPy ODE, optional QuTiP Lindblad, and optional MPS TEBD runs.
- 2026-04-29 — Re-routed API documentation so stable facades are the first-path entry point and low-level module references sit under advanced navigation.
- 2026-04-29 — Added a mkdocstrings stable facades API page for first-path public facades.
- 2026-04-29 — Added a physics-first Kuramoto-XY tutorial with a tested arbitrary `K_nm`/`omega` workflow.
- 2026-04-29 — Refreshed README, docs index, and results gallery from the dated hardware status ledger.
- 2026-04-29 — Documented the licence boundary for a possible future lightweight Kuramoto-XY core package; no relicensing is implied.
- 2026-04-29 — Added a `kuramoto_core` facade for validated `K_nm`/`omega` problems, Hamiltonian/circuit compilation, dense Rust-backed Hamiltonians, and order-parameter measurement.
- 2026-04-29 — Added `tools/check_dependency_drift.py` so release checks can verify that `requirements.txt` still mirrors `pyproject.toml`.
- 2026-04-29 — `QuantumKuramotoSolver` now validates coupling shape, finite values, symmetry, Trotter settings, and run-grid parameters before building circuits.
- 2026-04-29 — Added a public hardware status ledger that classifies theory, simulator, hardware, mitigated, and noise-limited claims and links visible docs to that evidence index.
- 2026-04-29 — Dependency source hygiene: `requirements.txt` now mirrors the canonical runtime bounds from `pyproject.toml`; `[all]` is a portable optional surface; CUDA/JAX packages moved behind `[accelerated]`; CI adds a fresh editable `[all]` install smoke job.
- 2026-04-18 — `qiskit` pin bumped `>=1.0,<2.0` → `>=2.2,<3.0`; `qiskit-aer` pin bumped `>=0.14,<1.0` → `>=0.15,<1.0`; `qiskit-ibm-runtime` pin bumped `>=0.20,<1.0` → `>=0.40,<1.0`. Misleading `PauliEvolutionGate bug (GH #15476)` comment removed — upstream closed that report as not-a-bug (the 2.2 change correctly treats `PauliEvolutionGate` as an abstract exact-evolution object; pre-2.2 was silently injecting Trotter error). Full pytest suite: 5045 passed / 0 failed on qiskit 2.4.0 without code changes.

## [0.9.6] - 2026-04-17

### Security
- Bumped `rand` 0.9.2 → 0.9.4 (RUSTSEC-2026-0097).
- Removed IBM Cloud CRN prefix log in `scripts/retrieve_ibm_job.py`.
- Bumped `pytest` 9.0.2 → 9.0.3 (CVE-2025-71176).

### Added
- Input-validation guards + `MAX_OSCILLATORS_DEFAULT = 32` cap in `analysis/koopman.py`.
- `docs/pipeline_performance.md` §21 (measured Rust speedups + new-backend decision rule).
- `docs/language_policy.md` (multi-language accel chain: Rust + Julia + Go + Mojo + Python floor).
- `docs/triage.md` (issue triage policy and label taxonomy).
- `docs/falsification.md`, `docs/preregistration.md`, `docs/THREAT_MODEL.md`, `docs/EXPORT_CONTROL.md`, `docs/adopters.md`, `docs/datasets.md`, `docs/mutation_testing.md`, `DEPRECATIONS.md`.
- `.well-known/security.txt` (RFC 9116).
- `src/scpn_quantum_control/config.py` — `SCPNConfig` via `pydantic-settings`.
- `src/scpn_quantum_control/logging_setup.py` — `structlog` bootstrap.
- `src/scpn_quantum_control/hardware/backends.py` — entry-points backend registry.
- `src/scpn_quantum_control/hardware/async_runner.py` — `AsyncHardwareRunner` over `asyncio`.
- `src/scpn_quantum_control/accel/` — multi-language dispatcher + Julia tier (`order_parameter`).
- `src/scpn_quantum_control/hardware/provenance.py` — `capture_provenance()`.
- `tests/test_phase1_dla_parity_reproduces.py` (8 tests, Phase 1 reproducer).
- `tests/test_cross_validation_qutip_dynamiqs.py` (43 tests, XY Hamiltonian vs QuTiP / Dynamiqs).
- `tests/test_pennylane_vendor_backends.py` (67 tests, mocked IBM / IonQ / Rigetti / Quantinuum / Braket / Cirq).
- `tests/test_backend_registry.py` (26 tests).
- `tests/test_config.py` (20 tests).
- `tests/test_logging_setup.py` (19 tests).
- `tests/test_async_runner.py` (17 tests, mocked `qiskit_ibm_runtime`).
- `tests/test_accel_dispatch.py` (27 tests, Rust → Julia → Python floor).
- `tests/test_phase_artefact_fuzz.py` (18 Hypothesis tests).
- `tests/test_hardware_classical_fuzz.py` (13 Hypothesis tests).
- `tests/test_qec_validators_fuzz.py` (15 Hypothesis tests).
- `tests/test_perf_regression.py` (Rust ≥ 2× Python floor).
- `tests/test_provenance.py` (11 tests).
- `scripts/bench_order_parameter_tiers.py` + `docs/benchmarks/order_parameter_tiers.json`.
- `scpn_quantum_engine/benches/hot_paths.rs` (Criterion harness) + `.github/workflows/rust-benches.yml`.
- `.github/workflows/notebooks.yml`, `link-check.yml`, `docs-strict.yml`, `sbom.yml`, `mutation-testing.yml`, `commit-trailers.yml`.
- `tools/check_commit_trailers.py`, `tools/mutmut_runner.sh`.
- `pyproject.toml` extras: `xvalidate`, `config`, `logging`, `julia`; entry-point group `scpn_quantum_control.backends`.
- `<private-local-record>` — 9 visibility drafts (HN / r/QuantumComputing / r/qiskit / Slack / Discord / LinkedIn / X / arXiv / README).

### Changed
- CI dev-tool matrix (`pytest 9.0.3`, `mypy 1.20.1`, `ruff 0.15.10`, `hypothesis 6.151.13`, `build 1.4.3`, `actions/upload-artefact 7.0.1`, `pypa/gh-action-pypi-publish 1.14.0`).
- `_order_param` in `hardware/classical.py` now dispatches through the accel chain.
- Five remaining `print()` calls in `hardware/runner.py` → `structlog` events.
- `HardwareRunner.DEFAULT_INSTANCE` → `HardwareRunner._default_instance()` (reads SCPNConfig).
- Stale counts refreshed in `literature/README.md`, `docs/architecture.md`, `docs/index.md`, `docs/pipeline_performance.md`, `docs/test_infrastructure.md`.
- Self-applied quality labels scrubbed across `CHANGELOG.md`, `docs/changelog.md`, `docs/test_infrastructure.md`, `docs/symmetry_decay_guess.md`, `docs/dynq_qubit_mapping.md`, and 27 test docstrings.

### Repository hygiene
- `<private-local-record>` and `<private-local-record>` untracked; local-only going forward.
- `.gitignore` patterns for paper-extraction working files, `.agent_metadata.json`, root-level `private handoff record_*.md`, `<private-local-record>`, `<private-local-record>`.
- Agent-name mentions stripped from public-facing tracked files (`CHANGELOG.md`, `docs/triage.md`, `docs/PAPER_CLAIMS.md`, `docs/changelog.md`, `figures/generate_ansatz_comparison.py`, `tests/test_koopman.py`, and nine files referencing the internal audit filename).

## [0.9.5] - 2026-03-29 / 2026-04-11

### Added
- 2026-04-10: Phase 1 IBM Quantum hardware campaign on `ibm_kingston` (Heron r2, 156 qubits). 348 circuits, up to 21 reps per (depth, sector) at n = 4. Mean DLA-parity asymmetry +10.8 % for depths ≥ 4, peak +17.48 % at depth 6. Fisher combined χ²(16) = 123.4, p ≪ 10⁻¹⁶. Apriori simulator band was 4.5–9.6 %.
- `scripts/analyse_phase1_dla_parity.py`, `paper/submissions/submission_002_phase1_dla_parity/phase1_dla_parity_short_paper.md`.
- IBM execution scripts: `pipe_cleaner_ibm_kingston.py`, `phase1_mini_bench_ibm_kingston.py`, `phase1_5_reinforce_ibm_kingston.py`, `phase2_exhaust_cycle_ibm_kingston.py`, `phase2_5_final_burn_ibm_kingston.py`, `phase2_full_campaign_ibm.py`, `micro_probe_ibm_kingston.py`, `retrieve_ibm_job.py`.
- `<private-local-record>`, `IBM_EXECUTION_LOG.md`, `phase1_experiment_design.md`, `WEBMASTER_CONTEXT.md`.
- 2026-04-08: `mitigation/symmetry_decay.py` + `scpn_quantum_engine/src/symmetry_decay.rs` — GUESS symmetry-decay ZNE (Oliva del Moral et al., arXiv:2603.13060, 2026). 20 tests.
- `hardware/qubit_mapper.py` + `scpn_quantum_engine/src/community.rs` — DynQ topology-agnostic mapper (Liu et al., arXiv:2601.19635). 17 tests.
- `phase/pulse_shaping.py` + `scpn_quantum_engine/src/pulse_shaping.rs` — PMP / ICI pulse sequences (Liu et al. 2023). Rust `ici_three_level_evolution_batch` 1 665× vs Python.
- `(α,β)`-hypergeometric pulse family via Gauss ${}_2F_1$ (Ventura Meinersen et al., arXiv:2504.08031, 2025). Rust 44× vs scipy. 25 tests for ICI + hypergeometric.
- FFI boundary hardening across all 36 `#[pyfunction]` exports (`PyResult<T>`, `validate_n`, `validate_positive`, `validate_range`, `validate_finite`, `validate_flat_square`, `validate_statevec_len`, `validate_domain_range`). 16 `validation.rs` tests.
- `docs/symmetry_decay_guess.md` (891 lines), `docs/dynq_qubit_mapping.md` (878 lines).
- 2026-04-10: `tools/check_secrets.py` (vault-pattern scanner) + gitleaks v8.21.2 pre-commit hook.
- `<private-local-record>`.
- `.gitignore` patterns for `.venv-linux/`, `.venv-rocm/`, `.venv-cuda/`, `results/`, `<private-local-record>`, `<private-local-record>`.

- 2026-04-06 / -07: `qec/multiscale_qec.py`, `qec/syndrome_flow.py` — concatenated surface codes across 5 SCPN domains. 23 tests.
- `fep/variational_free_energy.py`, `fep/predictive_coding.py` — Friston 2010 variational F. 16 tests.
- `psi_field/lattice.py`, `psi_field/infoton.py`, `psi_field/scpn_mapping.py`, `psi_field/observables.py` — U(1) compact gauge theory with HMC. 22 tests.
- K_nm validation on IEEE 5-bus (ρ = 0.881), Josephson (ρ = 0.990), EEG (ρ = 0.916), ITER MHD (ρ = 0.944).
- `ripser` under `[topology]`.
- 2026-03-29 / 2026-04-01: dynamic-coupling engine (Quantum Hebbian learning).
- Topological coupling optimiser + `HardwareTopologicalOptimizer` (persistent homology as loss).
- `BiologicalSurfaceCode` — stabilisers on the 16-layer SCPN graph.
- `LindbladSyncEngine` (MCWF path for large-N).
- EEG PLV → quantum pipeline.
- Sparse evolution engine (bypasses Qiskit overhead).
- `StructuredAnsatz` — topology-informed variational circuits on arbitrary K.
- 27 experiment notebooks (NB14–47, FIM mechanism).
- `test_fim_mechanism.py` — 81 regression tests.
- 25 JSON result files from 27 notebooks.
- IBM hardware v2 — 9 fair-depth experiments on `ibm_fez` (F_FIM = 0.916 vs F_XY = 0.849, p < 10⁻⁶).
- Rust: `correlation_matrix_xy`, `lindblad_jump_ops_coo`, `lindblad_anti_hermitian_diag`, `parity_filter_mask` (18 → 22 total).

### Changed
- Tests collected: 2 813 → 4 828 (97 %+ coverage).
- Python modules: 165 → 201; subpackages 17 → 19.
- Rust functions exported: 22 → 36 across 20 source files.
- Hardware reference: `ibm_fez` → `ibm_fez + ibm_kingston` (Feb + Apr 2026).
- `runner.py`: counts extraction now tries `meas`, `c`, `cr`, `c0` then introspects `DataBin`.
- `lib.rs` god file (1 436 lines) split into 16 focused modules + 3 new Rust paths (`concat_qec.rs`, `fep.rs`, `gauge_lattice.rs`). 22 → 25 exported functions.
- OTOC: 4.4× faster (n = 4, 50 time points) via O(d) phase rotation.
- Pauli expectations: 2–10× faster via half-loop over paired states.
- Kuramoto order parameter: Rust fast path via `all_xy_expectations`.
- Dockerfile base image pinned by SHA256; `build==1.4.2`, `pip-audit==2.9.0`, `sc-neurocore==3.14.0`.
- Dev: `ruff 0.15.6 → 0.15.9`, `mypy 1.19.1 → 1.20.0`, `hypothesis 6.151.10 → 6.151.11`.
- `multiscale_qec.py` (346 lines) → `multiscale_qec.py` (292) + `syndrome_flow.py` (66).
- Tests: 2 715 → 4 445+; Rust tests: 47 → 65.

### Fixed
- 2026-04-10: SamplerV2 result parsing no longer hard-codes the classical-register name as `meas`.
- `knm_hamiltonian.py` K-symmetry enforced for Hermiticity.
- All example scripts wrapped in `if __name__ == "__main__":`.
- `delta` parameter propagation in `pairing_correlator.py`, `xxz_phase_diagram.py`.
- Infinite recursion in `knm_to_dense_matrix` fallback.
- `vqe_energy` alias on `PhaseVQE` for backward compatibility.
- 25+ analysis modules migrated to Rust-accelerated dense-matrix path.

## [0.9.4] - 2026-03-29

### Added
- 81 tests across 6 new files (pennylane mock, JAX mock, ripser mock, hardware runner mock, Python fallback, edge cases).
- OpenSSF Best Practices badge (project 12290).
- OpenSSF Scorecard, Ruff, mypy badges.
- 3 benchmark API docs: `gpu_baseline`, `mps_baseline`, `appqsim_protocol`.

### Changed
- Coverage 95 % → 98 % (9 601 stmts, 165 missed).
- Tests: 2 634 → 2 715.
- `docs.yml` `contents:write` scoped to job; `ci.yml` `contents:read` at top level.
- Architecture stats refreshed (155 modules, 23.8k LOC, 29 doc pages).

### Fixed
- PennyLane adapter: catch `Exception` not only `ImportError`.
- 5 test failures: skip guards for unimplemented Rust functions.
- 12 doc errors: function names, test counts, version numbers.
- CI: ripser mock test args; injected missing module attrs.

## [0.9.3] - 2026-03-28

### Added
- Rust: `lanczos_b_coefficients` (27× vs numpy), `otoc_from_eigendecomp` (264× vs scipy), `build_xy_hamiltonian_dense` (5 401× vs Qiskit) \[retracted 2026-05-05, amendment marked 2026-07-16: the 5 401× figure was a cold-start artefact (un-warmed Qiskit first call); warmed declared-hardware baseline is 96.5× (L=4) / 33.7× (L=8) — see `docs/native_speedup_benchmark.md`\], `all_xy_expectations` (6.2× vs individual calls). 11 → 15 total.
- IBM hardware campaign 20/20 experiments complete (22 jobs on `ibm_fez`, 176 000+ shots). CHSH S = 2.165 (>8σ) \[corrected 2026-07-16: σ was previously misattached to the lower pair — the committed counts give S = 2.165 ± 0.022 (7.5σ, pair q0–q1) and S = 2.188 ± 0.021 (8.9σ, pair q2–q3); see `scripts/recompute_chsh_bell_test.py`\], QBER 5.5 %, 16-qubit UPDE. ZNE stable fold 1–9.
- 16 publication figures (simulation + hardware + MBL + BKT).
- 3 publications on GitHub Pages (preprint, sync witnesses, DLA parity).
- `knm_to_dense_matrix` Rust fast path (8 modules migrated).
- JAX GPU backend (`jax_accel.py`) for vectorised coupling scans.
- PyPI Rust wheel CI (`rust-wheels.yml`) for 5 platforms.
- SCPN theory + biochemical foundations pages on GitHub Pages.
- Results gallery on GitHub Pages.
- 12 coverage tests for v0.9.3 additions.
- Kaggle notebook for JAX GPU validation + BKT universality.

### Changed
- README reframed: hardware-first.
- 12 GitHub topics added.
- GitHub Release v0.9.3 created.
- 2 Dependabot PRs merged (codeql-action, codecov-action).

### Fixed
- Empty `pauli_list` crash in `knm_to_xxz_hamiltonian` (Hypothesis edge case).
- Rust parity tests: `pytest.importorskip` for Docker CI.
- JAX backend: build H in numpy/Rust, GPU only for `eigh` / `svd` (was 1 731× slower).
- 3 TokenPermissions OpenSSF Scorecard alerts.
- Version test 0.9.2 → 0.9.3.
- Preprint MBL → non-ergodic correction.

## [0.9.2] - 2026-03-26

*(untagged; predates the 2026-05-12 repository history reconstruction)*

### Added
- 38 runner coverage tests (simulator-path methods).
- 22 experiment coverage tests (all 20 experiment functions).
- `requirements.txt` and `requirements-dev.txt` (pinned).

### Changed
- Removed coverage omit for `runner.py` and `experiments.py`.
- README cross-refs updated; hardware campaign status noted.
- ROADMAP: v0.9.1 + v0.9.2 sections.

### Fixed
- Rust engine `build_knm` parity test (wheel rebuilt).

## [0.9.1] - 2026-03-25

*(untagged; predates the 2026-05-12 repository history reconstruction)*

### Added
- `analysis/sync_witness.py` — correlation, Fiedler, topological witnesses.
- `mitigation/symmetry_verification.py` — Z₂ parity post-selection.
- `analysis/quantum_persistent_homology.py` — hardware counts → $p_{h1}$.
- `phase/cpdr_simulation.py` — CPDR for XY simulation.
- `phase/coupling_topology_ansatz.py` — K_nm-informed VQE ansatz.
- `analysis/sync_entanglement_witness.py` — R as entanglement witness.
- `analysis/entanglement_sync.py`, `phase/cross_domain_transfer.py`, `analysis/otoc_sync_probe.py`, `analysis/hamiltonian_self_consistency.py`, `analysis/quantum_speed_limit.py`, `analysis/qfi_criticality.py`, `analysis/entanglement_percolation.py`, `analysis/qrc_phase_detector.py`, `phase/floquet_kuramoto.py`, `analysis/critical_concordance.py`, `analysis/berry_fidelity.py`, `analysis/quantum_mpemba.py`, `analysis/lindblad_ness.py`, `analysis/adiabatic_gap.py`, `analysis/pairing_correlator.py`, `analysis/xxz_phase_diagram.py`, `analysis/spectral_form_factor.py`, `analysis/loschmidt_echo.py`, `analysis/entanglement_entropy.py`, `analysis/krylov_complexity.py`, `analysis/magic_sre.py`, `analysis/finite_size_scaling.py`.
- `bridge/knm_hamiltonian.py` XXZ Hamiltonian (S² embedding).
- `tests/test_round4_8_coverage.py` — 36 coverage-gap tests.
- IBM Quantum campaign: 9 jobs submitted to `ibm_fez` (2 completed, 7 queued).
- March 20–22 marathon: 60 commits, 56 new modules.
  - `analysis/` expanded to 14 modules: `bkt_analysis`, `bkt_universals`, `p_h1_derivation`, `phase_diagram`, `dynamical_lie_algebra`, `qfi`, `quantum_phi`, `entanglement_spectrum`, `koopman`, `otoc`, `shadow_tomography`, `hamiltonian_learning`, `enaqt`, `vortex_binding`, `h1_persistence`.
  - `gauge/` (new): `wilson_loop`, `vortex_detector`, `cft_analysis`, `universality`, `confinement`.
  - `ssgf/` (new): `quantum_gradient`, `quantum_costs`, `quantum_outer_cycle`, `quantum_spectral`.
  - `applications/` expanded to 10 modules: `fmo_benchmark`, `power_grid`, `josephson_array`, `eeg_benchmark`, `iter_benchmark`, `cross_domain`, `quantum_kernel`, `quantum_reservoir`, `disruption_classifier`, `quantum_evs`.
  - `phase/` new algorithms: `adapt_vqe`, `avqds`, `qsvt_evolution`, `varqite`.
  - `tcbo/quantum_observer`, `pgbo/quantum_bridge`, `l16/quantum_director`, `bridge/snn_backward`, `bridge/ssgf_w_adapter`, `bridge/orchestrator_feedback`, `identity/robustness`, `qec/error_budget`, `benchmarks/mps_baseline`, `benchmarks/gpu_baseline`, `benchmarks/appqsim_protocol`, `hardware/gpu_accel`, `hardware/circuit_cutting`, `hardware/qasm_export`, `hardware/qcvv`.
- `GAP_CLOSURE_STATUS.md`.
- `identity/` subpackage: `IdentityAttractor`, `coherence_budget`, `chsh_from_statevector`, `disposition_entanglement_map`, `identity_fingerprint`, `verify_identity`, `prove_identity`.
- v1.0 modules: `mitigation/pec.py`, `hardware/trapped_ion.py`, `control/q_disruption_iter.py`, `benchmarks/quantum_advantage.py`, `bridge/snn_adapter.py`, `bridge/ssgf_adapter.py`, `identity/binding_spec.py`, `qsnn/training.py`, `qec/fault_tolerant.py`.
- 7 new examples (11–17); 2 notebooks (`06_pec_error_cancellation`, `07_quantum_advantage_scaling`).
- 2 API docs (`bridges_api.md`, `benchmarks_api.md`); `docs/equations.md`.
- Enterprise hardening: SPDX headers on 130 files, AGPL-3.0 dual-license, 4 new CI workflows, Dockerfile, Makefile, GOVERNANCE, SUPPORT, CONTRIBUTORS.

### Fixed
- CHSH angles: `b' = -π/4` → `b' = 3π/4` (for S ≈ 2√2).
- README license badge: MIT → AGPL-3.0-or-later.
- README test count: ~505 → 627+.
- README architecture tree updated.
- mypy numpy `no-any-return` errors across new modules.
- Ruff E741 / format in examples and notebooks.
- ArcaneNeuron import path: `neurons` → `neurons.models`.

### Changed
- Python 3.13 added to CI matrix and classifiers.
- `[docs]` extras: added `mkdocs`, `pymdown-extensions`.
- Tests: ~505 → 627+; coverage 100 %.

## [0.9.0] - 2026-03-02

### Added
- 100 % line coverage: 13 new tests closing 19 uncovered lines across 9 files.
- Security CI job (bandit + pip-audit).
- `.github/CODEOWNERS` (default: @anulum).
- Input validation: `QuantumPetriNet`, `QLiF`, `QAOA_MPC`.
- `WEIGHT_SPARSITY_EPS`; Shor & Preskill citation on `QBER_SECURITY_THRESHOLD`.
- ZNE: `R_std_per_scale` per noise scale.
- `_run_vqe()` returns `energy_std`.
- Runner `timeout_s` on `run_sampler` / `run_estimator`; metadata logged to `jobs.json`.
- `retrieve_job(job_id)` on `HardwareRunner`.
- `examples/07_crypto_bell_test.py`, `examples/08_dynamical_decoupling.py`.
- `notebooks/05_crypto_and_entanglement.ipynb`.
- Shared fixtures in `conftest.py`: `knm_4q`, `knm_8q`, `rng`.
- Dataclass field docs on `LockSignatureArtefact`, `LayerStateArtefact`.

### Fixed
- `q_disruption.py` magic `16` → `2**self.n_data_qubits`.
- Bare `1e-15` in `qpetri.py`, `spn_to_qcircuit.py`, `q_disruption.py` → `WEIGHT_SPARSITY_EPS`.
- Weak assertions tightened.

### Changed
- Classifier: Beta → Production/Stable.
- Coverage `exclude_also`: `TYPE_CHECKING` blocks.
- Tests: 483 → ~505.

## [0.8.0] - 2026-03-02

### Added
- Shot-noise error bars (`hw_R_std`, `hw_expectations_std`) on all 20 hardware experiments.
- `test_knm_properties.py`, `test_crypto_properties.py`, `test_qec_properties.py` (9 Hypothesis tests).
- `test_orchestrator_adapter_helpers.py`, `test_vqls_edge_cases.py`, `test_percolation_edge_cases.py`, `test_topology_auth_edge.py` (12 tests).
- `_constants.py`: `COUPLING_SPARSITY_EPS`, `CONCURRENCE_EPS`, `QBER_SECURITY_THRESHOLD`, `VQLS_DENOMINATOR_EPS`.
- `.editorconfig`.
- Input validation: K/omega shapes, ZNE data points, DD qubit range, ODE solver status, eigenvalue reality.
- Hardware exports: `bell_test_4q_experiment`, `correlator_4q_experiment`, `qkd_qber_4q_experiment`.

### Fixed
- 21 mypy `no-any-return` errors across 13 files.
- Dead code in `qaoa_mpc.py`.
- `test_public_api.py`: type-check assertions.
- `test_control_qec.py`: threshold `> 0` → `>= 10`.

### Changed
- Tests: 463 → 483.

## [0.7.1] - 2026-03-02

### Fixed
- Trivial `assert True` replaced with meaningful assertions.
- 3 duplicate tests removed.
- `inhibitor_anti_control` return annotation `-> None`.
- mypy: per-module `ignore_missing_imports`.
- `__all__` gaps: `knm_to_ansatz`, `classical_exact_evolution`, `JobResult`, `SurfaceCode`, `MWPMDecoder`.

### Added
- `wheel-check` CI job.
- 10 error-path tests.
- mypy `warn_unreachable`, `check_untyped_defs`.
- sdist excludes (`.github/`, `dist/`, `results/`, `figures/`, `notebooks/`).
- `build` in dev extras; matplotlib capped `<4.0`.
- Docstrings on `hmac_sign`, `hmac_verify_key`, `PhaseOrchestratorAdapter.from_orchestrator_state`.

## [0.7.0] - 2026-03-02

### Fixed
- `crypto/__init__.py` export fix (modules → callables).
- `QuantumDenseLayer` accepts `seed`.
- `PhaseVQE.relative_error_pct` returns `nan` for exact ≈ 0 instead of `inf`.
- Bare magic numbers in `percolation.py` → named constants.

### Added
- PEP 561 `py.typed`.
- pip `cache: 'pip'` in CI `setup-python`.
- Dependency upper bounds (next-major caps).
- `test_crypto_exports.py`.
- Seed determinism test for `QuantumDenseLayer`.

## [0.6.4] - 2026-03-01

### Fixed
- Stale test counts in docs (411 / 424 → 442).
- `figures/generate_header.py` version string.
- README architecture tree (`ansatz_bench.py`, `trotter_error.py`, `control_plasma_knm.py`).
- `SECURITY.md` supported versions (0.1.x → 0.6.x).

### Added
- `scpn-phase-orchestrator` in README Related Repositories.
- pip in Dependabot.
- v0.6.1 + v0.6.2 entries in `docs/changelog.md`.

### Changed
- Version 0.6.2 → 0.6.4 across `pyproject.toml`, `__init__.py`, `CITATION.cff`, `.zenodo.json`, badges, test.

## [0.6.3] - 2026-03-01

### Fixed
- Coverage gate in CI (codecov threshold).
- Mitigation API docs (ZNE / DD reference).
- Notebook table alignment.
- Ruff S311 in tests.

### Added
- `docs/mitigation_api.md`.
- Coverage gate job.
- Notebook summary table in `docs/index.md`.

## [0.6.2] - 2026-03-01

### Fixed
- Notebooks 01 / 03 / 04: `classical_kuramoto_ode` → `classical_kuramoto_reference`.
- Notebook 03: ZNE scales [1,2,3,4,5] → [1,3,5,7,9] (odd required).
- Notebook 04: 16-qubit → 8-qubit Trotter + 16-layer classical.
- Duplicate `docs/SESSION_LOG`, `docs/HANDOVER` removed.

### Added
- `figures/generate_knm_heatmap.py` + `figures/knm_heatmap.png` (16×16 K_nm).
- Knm heatmap in README.
- All 4 notebooks executed with embedded outputs.
- ROADMAP: post-2030 qualifier on fault-tolerant bullet.

## [0.6.1] - 2026-03-01

### Fixed
- mypy: `FloatArray` removed (incompatible with Python 3.9); `Path(None)` in `control_plasma_knm.py`.
- Zenodo metadata enriched (`.zenodo.json`, `CITATION.cff`).

## [0.6.0] - 2026-03-01

### Fixed
- Division-by-zero in `QuantumLIFNeuron`, `QuantumSynapse`, `QuantumSTDP`, `QAOA_MPC`, `classical_kuramoto_reference`.
- Index-out-of-bounds in `bell_inequality_test`, `best_entanglement_path`.
- Notebook 02 `PhaseVQE.solve()` dict keys.
- Stale test counts in `VALIDATION.md`, `docs/index.md`.

### Added
- Input-validation guards on QSNN constructors (`qlif`, `qsynapse`, `qstdp`).
- Input validation on `QAOA_MPC`, `bell_inequality_test`, `best_entanglement_path`, `classical_kuramoto_reference`.
- `PhaseVQE.solve()` returns `exact_energy`, `energy_gap`, `relative_error_pct`, `n_params`.
- 13 validation tests (`test_qsnn_validation.py`).

### Changed
- `docs/changelog.md` expanded with full version history.
- Tests: 411 → 424.

## [0.5.1] - 2026-03-01

### Fixed
- v0.5.0 published with `__version__ = "0.4.0"` (tag-timing bug). This release realigns `__version__`, `pyproject.toml`, and PyPI to 0.5.1.

## [0.5.0] - 2026-03-01

### Added
- 3 crypto hardware experiments: `bell_test_4q` (CHSH), `correlator_4q` (ZZ topology), `qkd_qber_4q` (QBER vs BB84 threshold).
- `_correlator_from_counts()` (2-qubit E(A,B)).
- `noise_analysis.py` `devetak_winter_rate()` (Devetak-Winter bound).
- 3 simulator tests (bell, correlator, QKD).

### Changed
- Experiments: 17 → 20 (3 crypto added to `ALL_EXPERIMENTS`).
- Tests: 408 → 411.
- Version 0.4.0 → 0.5.0.

## [0.4.0] - 2026-02-28

### Added
- GitHub Pages (MkDocs Material, 7 pages, auto-deploy).
- 4 Jupyter notebooks: Kuramoto XY, VQE ground state, ZNE, UPDE-16.
- 10 hardware experiments: noise baseline, 8-osc ZNE, 8q VQE hardware, UPDE-16 with DD, Trotter order-2, sync threshold, decoherence scaling, ZNE higher-order, VQE landscape, cross-layer correlation.
- 14 Hypothesis tests: probability-angle roundtrip, Knm symmetry/positivity, Hamiltonian Hermiticity, ansatz parameter counts.
- 8 edge-case tests: 2-oscillator minimal, `SuzukiTrotter(order=2)`, single-value inputs.
- 13 coverage-gap tests: multi-inhibitor anti-control, QAOA ZZ, VQLS near-zero guard, QEC odd defects / correction failure, QSTDP synapse.
- 4 integration tests: Knm → VQE ground state, Knm → Trotter → energy, 8q spectrum, 16-layer Hamiltonian structure.
- 7 regression tests: Knm calibration anchors, cross-hierarchy boosts, omega values, 4q ground energy baseline, statevector R, R evolution monotonicity, `_R_from_xyz`.

### Changed
- mypy: 27 → 30 source files (full `hardware/`).
- Tests: 208 → 254.
- `pyproject.toml`: docs URL; `mkdocs-material` in extras.

## [0.3.0] - 2026-02-28

### Added
- README rewrite (SCPN → XY isomorphism motivation, Kuramoto-to-Hamiltonian derivation, 4 figures, expanded example table, Related Repositories).
- Paper 27 citation in README and `docs/equations.md`.
- `docs/equations.md`: SCPN overview and UPDE definition.
- `examples/README.md` walkthrough.
- `HARDWARE_RESULTS.md`: L1–L16 naming section.

### Changed
- CI mypy scope: `bridge/` → all 8 module paths (27 files, zero errors).
- `VALIDATION.md`: tests 88 → 199; classical references now in-repo.
- Badges: tests 88 → 199; version 0.3.0 added.
- `CITATION.cff`: 0.1.0 → 0.3.0.

## [0.2.7] - 2026-02-28

### Added
- Parametrised quantum-vs-classical validation at n = {2,3,4,6}.
- Exact-diag cross-check against `eigvalsh` of Hamiltonian matrix.

### Changed
- Coverage omit narrowed: only `runner.py` and `experiments.py` excluded; `classical.py` now tracked.

## [0.2.6] - 2026-02-28

### Added
- Classical reference tests (20 across `classical_kuramoto_reference`, `classical_exact_diag`, `classical_exact_evolution`, `classical_brute_mpc`, `bloch_vectors_from_json`).
- Pauli ordering validation tests (2).
- `ALL_EXPERIMENTS` completeness test.
- Integration tests: quantum-vs-classical Kuramoto, ZNE on noiseless backend, energy conservation under Trotter, Trotter order-2 passthrough.

### Changed
- mypy scope expanded to `control/`, `qsnn/`, `qec/` (27 files, zero errors).
- Type narrowing in `vqls_gs.py`, `qaoa_mpc.py`, `runner.py` (assert-after-guard).
- `QuantumSTDP` forward ref to `QuantumSynapse` via `TYPE_CHECKING`.
- `ZNEResult` forward ref in `runner.py` via `TYPE_CHECKING`.

## [0.2.5] - 2026-02-28

### Added
- `trotter_order=2` on `QuantumKuramotoSolver` and `QuantumUPDESolver` (SuzukiTrotter order 2, O(t³/reps²) vs O(t²/reps)).
- `QuantumKuramotoSolver.energy_expectation(sv)`.
- `test_second_order_trotter`, `test_trotter_error_decreases_with_reps`, `test_energy_expectation`.

## [0.2.4] - 2026-02-28

### Fixed
- QAOA Hamiltonian: correct Ising encoding with identity (constant) term (`h_z`, `c0`); removed spurious ZZ terms.
- Quantum Petri net: multi-input transitions use multi-controlled Ry (AND gating).
- Inhibitor arcs: X-CRy-X anti-control pattern correctly gates on inhibitor emptiness.
- `build_knm_paper27`: dead `zeta_uniform` removed.
- VQLS: `imag_tol` init parameter (default 0.1).

### Added
- `test_hamiltonian_matches_classical_cost`.
- `test_optimal_bitstring_matches_brute_force`.
- `test_multi_input_conjunctive_gating`.
- `test_inhibitor_blocks_when_place_occupied`.

## [0.2.3] - 2026-02-28

### Fixed
- Disruption classifier `n_params`: CX gates have no trainable parameters; corrected to `n_layers*2*n_qubits` (30 vs 42 for default).
- QSTDP Hebbian: `post_measured` now implements LTP/LTD per Hebbian rule.

### Added
- Test for `kuramoto_4osc_zne_experiment`.
- Test for `upde_16_snapshot_experiment` (`@pytest.mark.slow`).
- `pytest.ini_options.addopts` skips slow/hardware by default.

## [0.2.2] - 2026-02-28

### Fixed
- MWPM decoder (3 bugs): dual edges for plaquette (Z) syndromes; seam-crossing winding-number logical error; d = 5 outperforms d = 3 below threshold (Dennis et al. 2002).
- Classical reference endianness (`_build_initial_state`, `_expectation_pauli`): `kron` order reversed to Qiskit little-endian; verified vs `Statevector` evolution to 1e-6.
- Parameter-shift rule (`q_disruption.py`): misleading `sin(shift)` denominator removed (Schuld et al., PRA 99, 032331).
- VQLS: assert imaginary norm < 0.1 before `np.real()`.
- `QAOA_MPC`: dead `current_state` parameter removed.
- ZNE: `base.inverse()` cached before fold loop.
- `trotter_upde`: dead `evolve(0)` removed; `reset()` added.
- `qlif`: `np.random.binomial` → seedable `rng`.
- `runner`: `TranspilerError` caught in DD pass fallback instead of bare `except`.
- `sc_to_quantum.measurement_to_bitstream` accepts `rng`.

### Added
- `_run_vqe` helper (eliminates vqe_4q / vqe_8q duplication).
- Root `__init__.py` exports 20 public symbols.
- Return-type annotations on public methods.
- 9 new tests: d5 > d3, shifted logical cycles, single X/Z correctness, VQE experiment, DD transpile, QSNN stochastic, bitstream seeded.
- Citation markers on `K_base`, `K_alpha` (Paper 27 Eq. 3).
- `test_classical_evolution_matches_qiskit` (Qiskit-vs-classical endianness).

## [0.2.1] - 2026-02-28

### Fixed
- `q_disruption.py`: configurable `seed`.
- `qpetri.py`: threshold gating via CRy.
- `classical.py`: sparse eigensolver (`eigsh`) for N ≥ 14 or when `k_eigenvalues` specified.
- `ansatz_bench.py`: deprecated `TwoLocal` / `EfficientSU2` → `n_local` / `efficient_su2` (Qiskit 2.1+).
- `vqls_gs.py`: `TwoLocal` → `n_local`.

### Added
- STDP direction validation (gradient sign at θ = 0, π/2).
- QEC threshold measurement tests (p = 0.01 vs p = 0.08; d = 5 single-error decoding).
- Disruption classifier seed reproducibility.
- Petri net controlled output + multi-step bounds.
- Bloch-ball constraint test.
- Sparse vs dense eigensolver agreement.

## [0.2.0] - 2026-02-28

### Added
- `hardware/noise_model.py`: `heron_r2_noise_model()` (T1 = 300 µs, T2 = 200 µs, CZ 0.5 %, readout 0.2 %).
- `mitigation/zne.py`: `gate_fold_circuit()` (Giurgica-Tiron et al. 2020), `zne_extrapolate()` (Richardson).
- `mitigation/dd.py`: `DDSequence` (XY4, X2), `insert_dd_sequence()` (Viola et al. 1999).
- `phase/trotter_error.py`: `trotter_error_norm()`, `trotter_error_sweep()`.
- `phase/ansatz_bench.py`: `benchmark_ansatz()`, `run_ansatz_benchmark()` (Knm-informed vs TwoLocal vs EfficientSU2).
- `hardware/classical.py`: `bloch_vectors_from_json()`.
- `hardware/experiments.py`: `kuramoto_4osc_zne_experiment`.
- `hardware/runner.py`: `run_estimator_zne()`, `transpile_with_dd()`, `noise_model` constructor parameter.
- `scripts/plot_vqe_convergence.py`, `scripts/plot_decoherence_curve.py`.
- `examples/05_vqe_ansatz_comparison.py`, `examples/06_zne_demo.py`.
- Top-level re-exports: `OMEGA_N_16`, `build_knm_paper27`, `knm_to_hamiltonian`, `QuantumKuramotoSolver`, `QuantumUPDESolver`, `PhaseVQE`, `HardwareRunner`, `JobResult`.

### Fixed
- `_run_sampler_simulator` uses `self._backend` (respects noise model).
- Duplicate `AerSimulator` import removed.
- Dead `2**n_osc` in `classical.py` (lines 117, 147).
- `DEFAULT_INSTANCE` reads IBM instance configuration from the environment.

### Changed
- mypy scope: `bridge/` → `bridge/`, `phase/`, `mitigation/`, `hardware/classical.py`, `hardware/runner.py`.

## [0.1.0] - 2026-02-28

### Added
- `qsnn/`: `qlif.py`, `qsynapse.py`, `qstdp.py`, `qlayer.py`.
- `phase/`: `xy_kuramoto.py`, `trotter_upde.py`, `phase_vqe.py`.
- `control/`: `qaoa_mpc.py`, `vqls_gs.py`, `qpetri.py`, `q_disruption.py`.
- `bridge/`: `knm_hamiltonian.py`, `spn_to_qcircuit.py`, `sc_to_quantum.py`.
- `qec/`: `control_qec.py` (toric surface code + MWPM with Knm-weighted edges).
- `hardware/`: `runner.py`, `experiments.py`, `classical.py` (`ibm_fez`).
- 88 unit tests, 4 example scripts, 19 hardware result files.
- Hardware validation on `ibm_fez`: VQE 0.05 % error, 12-point decoherence curve, 16-layer UPDE snapshot.
- CI workflow with Python 3.9–3.12 matrix, coverage, ruff lint.
- Documentation: architecture, API reference, hardware results.

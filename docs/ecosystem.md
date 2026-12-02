<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- © Concepts 1996–2026 Miroslav Šotek. All rights reserved. -->
<!-- © Code 2020–2026 Miroslav Šotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->
<!-- SCPN Quantum Control — Group and project map -->

# Quantum Group and Project Map

SCPN Quantum Computing Systems gives researchers, control engineers and
independent reviewers a way to follow a coupled-system model from its first
simulation through to the exact evidence behind a result. Start with
[Quickstart](quickstart.md) for a local run, the [architecture map](architecture_map.md)
for callable interfaces, or the [hardware status ledger](hardware_status_ledger.md)
to find the evidence behind a reported experiment.

**Portfolio updated 2 December 2026.** SCPN-QUANTUM-CONTROL is the permanent
public workbench. The portfolio plan gives 16 component destinations
and nine supporting tools distinct responsibilities. Those names describe
delivery boundaries. The current package, its independently released suppliers
and projects under development are listed below.

![Group project map. The released workbench, oscillator library and native engine sit above sixteen component destinations and nine evidence tools. Contracts and four tools have development material. Quantum Lab is reserved.](assets/scpn_quantum_group_map.svg)

[Full-size group map](assets/scpn_quantum_group_map.svg)

## Projects and releases

A **released** project or package has a public distribution. **In development**
means the project has source or development tooling without a released
standalone product. A **local scaffold** has repository structure and development tooling while its
domain implementation still awaits qualification. A **planned name** reserves a
project identity. Related workbench features can be available even
when their future standalone destination is planned.

### Workbench, released libraries and workspace

| Project | Responsibility | Version and status |
| --- | --- | --- |
| [SCPN-QUANTUM-CONTROL](https://github.com/anulum/scpn-quantum-control) | Integrated modelling, classical and quantum simulation, compilation, gradients, provider workflows, analysis and Quantum Studio. | **Released**, [1.3.0](https://pypi.org/project/scpn-quantum-control/1.3.0/). Active development continues after this release. |
| [oscillatools](https://pypi.org/project/oscillatools/0.1.1/) | Classical oscillator dynamics, integrators, observables, sensitivities and control-oriented numerics. | **Released**, 0.1.1. Independent distribution maintained alongside the workbench. |
| [scpn-quantum-engine](https://pypi.org/project/scpn-quantum-engine/0.3.0/) | Optional Rust implementation of numerical kernels, with Python reference paths in the supported workbench profiles. | **Released**, 0.3.0. Independent distribution maintained alongside the workbench. |
| QUANTUM_LAB | Reserved workspace for quantum research. | **Planned name**. No assigned product version. |

The group has **26 registered repositories**: the Workbench, 16 component
destinations and nine tools. QUANTUM_LAB is a separate reservation.
The two released libraries above are distributions maintained alongside the
Workbench. Counting distributions as repositories would count their source twice.

### Sixteen component destinations

This is the destination inventory. Each responsibility connects to the
[workbench's current capability map](architecture_map.md). An extracted
package, tested installation and supported migration guide are separate
milestones. Component versions will be set at their own releases.

| Destination | Responsibility | Version and status |
| --- | --- | --- |
| SCPN-QC-CONTRACTS | Versioned parameter, result, semantic and evidence contracts. | **In development**. Development tooling and an interface inventory exist. No domain package version. |
| SCPN-QC-CORE | Generic Kuramoto-XY model and Hamiltonian computation, configuration and resource budgets. | **Local scaffold**. Domain implementation planned. No standalone version. |
| SCPN-QC-AD | Automatic differentiation, transform contracts, batching and optimisation. | **Local scaffold**. Domain implementation planned. No standalone version. |
| SCPN-QC-SIM | Classical and quantum dynamics, open systems, tensor networks and co-simulation. | **Local scaffold**. Domain implementation planned. No standalone version. |
| SCPN-QC-COMPILER | Model and circuit frontends, intermediate representations, interchange and code generation. | **Local scaffold**. Domain implementation planned. No standalone version. |
| SCPN-QC-QNODE | Quantum tapes, gradient execution and interfaces to numerical and machine-learning frameworks. | **Local scaffold**. Domain implementation planned. No standalone version. |
| SCPN-QC-HAL | Provider-neutral workloads, capabilities, jobs, results and optional provider adapters. | **Local scaffold**. Domain implementation planned. No standalone version. |
| SCPN-QC-MITIGATION | Methods for reducing specified noise effects and reporting their limits. | **Local scaffold**. Domain implementation planned. No standalone version. |
| SCPN-QC-QEC | Quantum error correction and fault-tolerant resource reporting. | **Local scaffold**. Domain implementation planned. No standalone version. |
| SCPN-QC-CONTROL | Feedback, co-design, chimera and topology-aware control. | **Local scaffold**. Domain implementation planned. No standalone version. |
| SCPN-QC-ANALYSIS | Observables, synchronisation, topology and result interpretation. | **Local scaffold**. Domain implementation planned. No standalone version. |
| SCPN-QC-LEARN | Forecasting, kernels, surrogates and quantum variational learning. | **Local scaffold**. Domain implementation planned. No standalone version. |
| SCPN-QC-APPS | Domain application adapters, quantum randomness, cryptography and sensing. | **Local scaffold**. Domain implementation planned. No standalone version. |
| SCPN-QC-BENCH | Benchmark workloads, comparison harnesses and run reproduction. | **Local scaffold**. Domain implementation planned. No standalone version. |
| SCPN-QC-STUDIO | Visual model, circuit, result and evidence workflows through the shared Studio platform. | **Local scaffold**. Domain implementation planned. No standalone version. [Quantum Studio](studio_workbench.md) is available in the workbench. |
| SCPN-QC-RESEARCH | Paper-specific models, data and experimental SCPN adapters. | **Local scaffold**. Domain implementation planned. No standalone version. |

### Nine supporting tools

These sibling tools have separate acceptance criteria and consume declared
interfaces. A witness reports the scope it evaluated and retains the inputs
needed to check that report.

| Tool | Responsibility | Version and status |
| --- | --- | --- |
| QPU-RESULT-PACK | Capture or import raw outcomes, retain provenance and derive reviewable summaries. | **In development**. Repository foundations and scoped development surfaces exist. No standalone release version. |
| TRANSPILE-WITNESS | Compare circuit semantics, layout and global phase against scoped verification engines. | **In development**. Source paths exercise QCEC and PyZX. The full certificate workflow has no standalone release version. |
| NOISE-MODEL-WITNESS | Compare model predictions and replay observations for matched circuits and shot identities, with uncertainty and calibration scope. | **Local scaffold**. Domain implementation planned. No standalone version. |
| MITIGATION-WITNESS | Assess declared mitigation panels against independent known answers, uncertainty and a matching calibration window. | **In development**. Development metadata is 0.1.0.dev0. The complete witness operations and command-line release are pending. |
| VENDOR-CLAIM-RECOMPUTER | Recompute a published benchmark claim such as quantum volume or logical error from declared definitions and original data. | **Local scaffold**. Domain implementation planned. No standalone version. |
| DECODER-WITNESS | Compare decoder results on released shot data with stated noise conditions, lossless adapters and uncertainty. | **Local scaffold**. Domain implementation planned. No standalone version. |
| GRADIENT-WITNESS | Compare software derivatives with analytic, parameter-shift and finite-difference references over declared cases. | **Local scaffold**. Domain implementation planned. No standalone version. |
| CONFORMANCE-WITNESS | Check specific interchange, adapter and provenance clauses against their normative definitions and actual entry points. | **Local scaffold**. Domain implementation planned. No standalone version. |
| QUANTIZATION-WITNESS | Independently recompute a circuit design’s transition frequency from identified physical parameters and compare it with a supplied spectrum. | **In development**. The first local analytic profile covers one lossless LC mode. Multi-mode quantization, measured spectroscopy and a standalone release are future gates. |

The workbench already ships an [offline verifier for named hardware result
packs](hardware_result_packs.md). That existing interface has its own documented
claims. The standalone QPU-RESULT-PACK project is still in development.
SCPN-QC-MITIGATION owns mitigation methods. MITIGATION-WITNESS evaluates a
particular use of such methods. SCPN-QC-BENCH owns domain benchmarks.
VENDOR-CLAIM-RECOMPUTER checks a published claim against its declared protocol.

## From a model to reviewable evidence

1. State the model, parameter conventions and observable. For the
   [Kuramoto-XY workbench route](kuramoto_core_facade.md), start with a coupling
   matrix and natural-frequency vector and keep their units and ordering.
2. Compile through an identified version and preserve the program, transformations,
   target layout and measurement mapping. Run a classical reference or simulator
   with its own provenance. An authorised hardware route records the actual
   device, jobs, shots and calibration context.
3. Retain raw results and identify derivations by their inputs, commands, versions
   and hashes. A [result pack](hardware_result_packs.md) links those facts.
   Missing or withheld material stays explicit.
4. A witness compares the exact subject against a declared reference and method.
   A reviewer uses the scope, uncertainty and any refusal or counter-evidence
   to assess the claim. A digest verifies the identified bytes. Scientific
   conclusions and authority to operate require their own evidence.

![A model and compiled circuit branch to simulator or classical reference and to a separately authorised device. Both routes retain provenance in a result pack before a scoped witness and independent review.](assets/quantum_evidence_flow.svg)

## From device specification to an as-built quantum device

A device designer starts with a target transition, coupling, loss or timing budget.
The intended system follows this requirement through design, fabrication, commissioning,
experiment and independent comparison. A superconducting LC resonator is the first
bounded reference. Its ideal transition is `1 / (2π√(LC))` in Hz. A claim in rad/s
requires conversion before comparison. The exact design bytes, mode assignment and
units travel with both the candidate and the independent result.

![Device lifecycle from system requirements through design, fabrication and calibration to a held-out prediction and an independently reviewed result.](assets/quantum_device_lifecycle.svg)

| Stage | Accountable producers and consumers | Evidence needed to join the stages |
| --- | --- | --- |
| Requirements and chip layout | Device architect, CIRCUIT-CORE, TECHNOLOGY and PHYSICAL | Identified design revision, material stack and allowed process, ports, coordinates, operating range and data rights. |
| Electromagnetic extraction and quantization | CIRCUIT-FIELDS and DEVICES supply extracted parameters. Quantum SIM builds the candidate. QUANTIZATION-WITNESS checks its spectrum independently. | Mode and port map, solver and mesh convergence, physical units, basis and truncation. Check a known mode and its degeneracy conventions. |
| Fixed-frequency design check | SCPN-QC-CONTROL screens the supplied coupling map and transition intervals. CIRCUIT-PHYSICAL owns placement changes. | The local pair-spacing reader binds design and policy digests and reports the minimum and maximum separation, signed guard margin and disposition for each listed edge. Fabrication yield requires separate process data. |
| Fabrication, assembly and commissioning | CIRCUIT-MANUFACTURING, ASSEMBLY, LAB and the authorized facility | Design-to-die/package/cooldown identity, rework history, instrument and channel map, certificate and calibration validity. Restricted process data stays with its custodian. |
| Cryogenic input line | SCPN-QC-SIM models a passive matched chain. CIRCUIT-ASSEMBLY and the lab identify the actual wiring and cooldown. | The local model takes frequency in Hz and an ordered sequence of stage temperatures in kelvin and power losses in dB. Its predicted chip-input photon occupation is simulated. A measured comparison needs input-referred noise thermometry and uncertainty. |
| Compilation and execution | COMPILER, CONTROL and HAL | Bind program, target, pulse limits, calibration epoch and operator budget. The operator owns admission, cancellation and retries. |
| Single-channel IQ readout | HAL → ANALYSIS → Workbench readout mitigation | HAL validates raw or integrated I/Q. ANALYSIS scores a frozen discriminator on held-out blocks or cooldowns and retains abstentions. A complete binary cohort can supply the one-qubit calibration matrix. Local validation uses simulated shots. |
| Measurement and independent interpretation | HAL, QPU-RESULT-PACK, ANALYSIS, witnesses and Studio | Preserve raw counts, register order, actual shots and calibration. Report discrepancies, uncertainty, missing suppliers and reproducible withdrawal. |
| Decoder timing and logical outcomes | DECODER-WITNESS exports per-trial outcomes. BENCH joins them to an identified feedback trace. | Clock epoch, capture window, run/configuration digests and round/attempt identities bind latency, deadlines and throughput to a separate logical-failure denominator. Host timing and device timing have different scopes. |
| Prediction and proposed redesign | LEARN, BENCH, CONTROL and device designers | Freeze a forecast or abstention before the target measurement. A proposed experiment or revision returns to its owning approval path. |

![Concept illustration of a superconducting resonator and two ways to obtain its transition frequency.](assets/quantum_quantization_witness.png)

The CIRCUIT collaboration starts with read-only design artifacts. The first
bilateral gate requires a redistributable design, an independently readable field
export and two readers that agree on mode identity, units and a known reference.
Foundry release, commissioning records and spectroscopy each need their own
qualified source. Future modality profiles need their own physical conventions:
optical modes and loss for photonics, motion and drive frames for ions and atoms,
and voltage-to-energy calibration for semiconductor spin devices.

### What a quantum world model must predict

The first observable is the probability that the measured output parity differs
from the prepared parity for a specified four-qubit IQM layout, circuit depth and
initial sector. One calibration epoch is one evaluation unit. The following
historical comparison used 12 epochs, 24 jobs and 589,824 main-arm shots. At each
of the 11 eligible epochs both predictors used only earlier counts for the same
depth and sector. One used the last epoch, the other pooled the available past.

![Rolling historical binomial log loss in nats per shot for two simple predictors over eleven calibration epochs.](assets/quantum_epoch_prediction.svg)

Lower log loss is better. Mean loss across the 11 evaluation epochs was **0.670916**
for the preceding-epoch predictor and **0.668939** for pooled history. The curves
describe a retrospective baseline on this campaign. An independently timestamped
forecast, unopened observations, uncertainty and equal measurement cost are the
next test of a learned model. Transfer to another layout needs a separately held-out
layout. [Calibration-epoch protocol](campaigns/iqm_dla_window_variability_epoch_amendment_2026-09-04.md)

Reproduce the historical result from this repository with
`python scripts/replay_garnet_parity_forecasts.py` in the standard sibling checkout.
ANALYSIS verifies the original counts, calibration snapshots and submission journals.
LEARN receives only prior counts and target identifiers. BENCH checks the four-cell
forecasts and reports paired losses, coverage and sensitivity to individual epochs.

Use `--mixed` on the same command to compare a four-cell binomial model with both
baselines. Its 90% predictive intervals cover 42 of the 44 observed fractions.
The mean log loss was 0.668934, close to 0.668939 from pooling all prior epochs.
The paired difference changes sign when individual epochs are omitted.

![Four depth and sector panels show observed fractions, predictive means and 90% intervals for eleven archived Garnet epochs. Two depth-eight observations exceed their upper limits.](assets/garnet_parity_predictive_intervals.svg)

Each Garnet snapshot covers 20 qubits. The frozen four-qubit layout uses three CZ fidelities and four mean readout errors. For every scored epoch, archival receipts establish that all seven measurements from the immediately preceding epoch were available by the forecast cutoff. The target epoch's seven measurements have later receipts. Provider publication and effective times are unknown. A chronological replay tested the prior calibration’s mean readout error as a predictor.

![Historical availability matrix. Epoch 1 supplies warm-up. All earlier source epochs are available by each later target cutoff, and no target-epoch snapshot has a qualifying receipt.](assets/garnet_calibration_availability.svg)

The lagged-readout model produced mean log loss 0.672317 versus 0.668939 for pooled historical counts (lower is better). The model fell back exactly to pooled counts in the first two scored epochs. Its first fitted slope, trained on two epochs, produced the largest loss increase. Each of the eleven forecasts ran in an isolated filesystem before its target label was opened for scoring. Pooled counts remain the reference. Reproduce the comparison on Linux with bubblewrap using `python scripts/replay_garnet_lag.py` from the Workbench.

![Paired historical log loss. Epoch 4 contributes the largest increase. The lower panel expands epochs 5 through 12.](assets/garnet_lag_readout_loss.svg)

The original count files also have dated local custody evidence. Each of the eleven scored forecasts had a complete training history by its cutoff, covering 66 earlier source–target pairs. Both the counts and the preceding calibration qualify across all 44 scored cells and 540,672 shots. The narrowest documented margin was 1 h 51 min, between custody of epoch 6 counts and the epoch 7 cutoff. Replaying those eleven pooled forecasts reproduced every registered prediction byte and mean log loss 0.668939. Forecast issuance remains a historical reconstruction.

![Hours between documented custody of each previous count file and its first eligible forecast cutoff. The minimum is 1.85 hours for source epoch 6.](assets/garnet_count_custody_margin.svg)

A second local forecast follows a different observable across entire cooldowns.
SIM supplies the planned line occupation at the qubit frequency. LEARN freezes
the excited-outcome probabilities before acquisition. BENCH scores the learned
residual, single-bath physics, previous cooldown and training mean on the same
groups. A simulated run enrolled twelve target cooldowns. One missing outcome
and one out-of-support prediction left ten paired groups. Physical qualification
requires a time-stamped forecast and a permitted independent device cohort.

## Contracts across groups

Package dependencies come from package metadata. Exchange of data, evidence or
operating decisions can take place across a file, schema or adapter without
making the other project's package a required dependency.

### Declared package relationships

| Consumer | Declared package relationship |
| --- | --- |
| SCPN-QUANTUM-CONTROL | The base package declares `oscillatools` for numerical methods. The `rust` extra declares `scpn-quantum-engine`. |
| Quantum Studio | The workbench's `studio` extra declares [scpn-studio-platform](https://pypi.org/project/scpn-studio-platform/0.11.3/). The [Studio federation contract](studio_federation.md) describes the capability manifest and evidence bundles separately from distribution. |
| Integration and Control | Uses released [oscillatools](https://pypi.org/project/oscillatools/0.1.1/) as a standalone numerical supplier. Teams should take their exact supported dependency range from the consuming package metadata. |

### Data, evidence and operational interfaces

| Other group | What crosses the boundary | Responsibility and limit |
| --- | --- | --- |
| Integration and Control | Explicit coupling and frequency inputs, model or phase-state snapshots, and a traceable analysis or feedback recommendation. The shared Studio platform receives declared capabilities and evidence bundles. | The control system owns actuation and its timing and safety policy. The [bridges](bridges_api.md) describe named mappings and advice. |
| Scientific Discovery and Experimentation | A report links the frozen question and decision rule to raw runs, reference results, uncertainty, analysis and any counter-evidence. Result pack and witness identities point to exact subjects and inputs. | State the unit of independence and validity window, including device, physical layout and calibration epoch. Group technical repeats within the declared unit. |
| Neuromorphic Computing | The [bridge API](bridges_api.md) documents conversions between spiking or stochastic state and quantum inputs. Shared evidence and experiment-lineage designs can refer to the same raw records. | Declare encodings, time bases, conversion loss and provenance. An evidence schema or toolkit proposal does not qualify a native numerical or hardware route. |
| Reactor Systems | Model inputs such as equilibrium-derived coupling parameters can feed bounded simulation and offline analysis. Experiment and result references can point back to the reactor-side model and its assumptions. | The [plasma and phase adapters](bridges_api.md) describe the data boundary. Reactor controls and operating authority stay with the source domain. |
| Agentic Coordination, Assurance and Continuity | Coordination and independent review can exchange a bounded evidence subject, exact version or digest and a scoped verdict. | Keep software verification, scientific assessment and authorisation distinct. A review sets the scope it actually examined. |

![Cross-group map. Solid links show declared package dependencies. Dashed links show model, report, evidence or review exchanges with Integration and Control, Discovery, Neuromorphic, Reactor and Agentic groups.](assets/quantum_group_contracts.svg)

### Independence and validity window

Record the device and physical qubit layout, calibration set or epoch, execution
interval, declared circuit and shot unit, and the validity or freshness rule
used by the experiment. Treat unknown fields as unknown and name any resulting
comparison limit. A nominal run window can be the unit of provider custody
while several such windows share one calibration epoch for inference.
The [epoch amendment](campaigns/iqm_dla_window_variability_epoch_amendment_2026-09-04.md)
shows how to pool technical replicates for one declared analysis. A new
calibration set marks an operational change. Claims about statistical or
physical independence still require the stated design and assumptions.

### Hardware submission and provider data

[Preregister the campaign](preregistration.md) before sending circuits. Freeze
the question, primary statistic, budget, stopping rule, selected route and
analysis. The [hardware-safe planning surface](hardware_safe_execution.md)
defaults to no submission. A live run requires separate explicit permission
for the named route, an authorised provider account and an approved shot and
cost budget. Simulators, offline replay, catalogues, readiness and credential
configuration do not grant live permission.

Keep credentials, private account and recovery identifiers, and restricted
provider material out of public artefacts. Check the applicable provider and
data permissions before publishing raw material. Where an approved public
result uses a public run label, preserve the separate controlled retrieval
record as required by the campaign. The
[hardware ledger](hardware_status_ledger.md) and
[result-pack release checks](hardware_result_pack_release_checklist.md)
describe promotion and offline verification.

## What distinguishes the workbench today

| Capability | Documented improvement since 11 October |
| --- | --- |
| A reusable classical baseline | The October release made oscillator numerics independently installable through `oscillatools` and published the optional native engine separately. This lets a study retain an explicit classical route alongside the quantum method. |
| Evidence linked from the user interface | Quantum Studio's Atlas traces claims through evidence, result packs and replication records. Its comparison checks declared assumptions before comparing values and keeps disagreement visible. Its coverage-gap view distinguishes code, capability, scientific validation and user access. See [Studio workflows](studio_workbench.md). |
| Calibration context at the point of use | Studio exposes dated snapshots, element-by-element drift and the freshness policy of the selected experiment. Missing readings stay unknown. See the [hardware guide](hardware_guide.md). |
| Measured operation of the local workbench | The documentation records separate resource budgets and measurements for rendering and local work. The November source records a 100,000-point trajectory browser case and bounds visual markers while retaining peaks. These measurements apply to the documented workload and host profile. See the [measured Studio workbench](studio_workbench.md). |

## Development plan and acceptance gates

Standalone tool work can progress in parallel under its own supplier and
acceptance contracts. The stable workbench decision gates component extraction.

| Step | Gate before progressing |
| --- | --- |
| Keep the workbench and released packages usable | Preserve public imports and signatures, establish versioned supported profiles, compare software backends on named cases, and keep reproducible evidence and measured resource limits. |
| Separate ownership inside the workbench | Move generic Hamiltonian computations to CORE and paper-specific values to RESEARCH, with the permanent Workbench compatibility facade. Verify original imports, exact numerical parity, dependency direction and clean installations. Establish the common contracts and the reviewed provider and differentiation boundaries. |
| Qualify tools and evidence producers | Use genuine public inputs and reference oracles. Exercise success, refusal, missing or stale references, and restoration. Attach the exact source, data, profile and reviewer scope. A live extension also needs its own approved campaign and budget. |
| Accept a stable transition baseline | Review the actual candidate's public API, nominal compatibility, version and dependency metadata, test partition, proof on released-artifact paths and rollback for affected consumers. Obtain the separate stable-workbench decision. |
| Release focused components when their own gates pass | Give each component its own reviewed source and history allocation, installed compatibility, tested withdrawal and explicit release approval. Publish supported migration guidance. The workbench continues integrating the qualified components. |

![Transition gates. The workbench track runs from maintained releases through reviewed ownership and a stable baseline to individually approved component releases. Supporting tool qualification runs in parallel with its own supplier and recovery gates.](assets/quantum_development_gates.svg)

The 10.0.0 transition is a planned Workbench milestone. Continue using the current
[installation](installation.md) and [API](api.md) instructions. The workbench's
current licence is AGPL-3.0-or-later, with a commercial licence route. See
the [licensing FAQ](licensing_faq.md).

## Claims and the evidence needed

**Qualified** applies to the exact observed scope cited. **Partial** means
relevant evidence exists and additional qualification is due. **None** means
there is no evidence here that settles the claim.

| Claim | Evidence that would settle it | Status on 28 November |
| --- | --- | --- |
| The published Python package is available | A registry release with downloadable files for the stated package and version. | **Qualified**, distribution scope only. [Workbench release files](https://pypi.org/project/scpn-quantum-control/1.3.0/#files), [oscillatools](https://pypi.org/project/oscillatools/0.1.1/#files) and [native engine](https://pypi.org/project/scpn-quantum-engine/0.3.0/#files). |
| A declared software route reproduces selected results | An identified input, explicit backend and version, actual finite tolerances or exact comparison, and the observed result or refusal. | **Qualified** for named cases in the [classical baselines](classical_baselines.md) and [gradient evidence](quantum_gradients.md). **Partial** for the future standalone and mixed package matrix. |
| A promoted physical-device observation is replayable | Named device and layout, calibration and protocol where available, raw counts, actual measurement mapping, reproduced statistics and an explicit claim boundary. | **Qualified** for individually promoted rows such as the named IBM Kingston parity datasets. The tested digital FIM protection hypothesis has a scoped negative result. See [hardware result packs](hardware_result_packs.md). |
| A hardware conclusion transfers to a new layout, device or calibration regime | An independently designed and preregistered comparison with matched scope, declared units of inference, uncertainty and retained counter-evidence. | **Partial**. The [IQM layout-transfer study](campaigns/iqm_layout_transfer_per_size_result_2026-07-26.md) documents size-dependent outcomes. [Calibration-epoch rules](campaigns/iqm_dla_window_variability_epoch_amendment_2026-09-04.md) limit comparisons. |
| A standalone witness qualifies a complete workflow | A released or otherwise explicitly identified candidate, real case inputs, expected comparison or refusal, and an independently reviewable report for the full supported operation. | **Partial** for development paths. The project inventory above records release status separately. |
| A measured advantage or physical-control claim generalises | A fair, matched baseline, independent replication across the stated operating scope, measured resources and uncertainty, and all applicable physical and operational approvals. | **None** for broad quantum advantage or production plant control. Current [results](results.md) and the [hardware ledger](hardware_status_ledger.md) distinguish bounded simulation, observations and refutations. |

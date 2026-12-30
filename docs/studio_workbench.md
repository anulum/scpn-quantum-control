<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<!-- Commercial license available -->
<!-- (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved. -->
<!-- (c) Code 2020-2026 Miroslav Sotek. All rights reserved. -->
<!-- ORCID: 0009-0009-3560-0851 -->
<!-- Contact: www.anulum.li | protoscience@anulum.li -->
<!-- scpn-quantum-control -- Studio workbench -->

# Quantum Studio workbench

The existing `QuantumStudioPanel` displays the capability manifest and committed
evidence, with bounded local instruments for XY recomputation, Kuramoto playback,
3D trajectory inspection and program-AD replay. Unsupported or unverifiable
evidence remains visible as such. The panel source is in `studio-web/`; the
federation manifest exposes it as `./QuantumStudioPanel`.

The manifest lists nine verbs: `compile`, `simulate`, `analyse`, `validate`,
`benchmark`, `replay`, `differentiate`, `mitigate` and `execute`. The current panel
shows these in a searchable catalogue and as verbatim capability declarations. It does not provide a general browser
workflow to dispatch them. For local use, the public `scpn-studio-run` CLI
dispatches each verb through its owning handler. Run `scpn-studio-run --help`
for parameters and `docs/studio_federation.md` for evidence and federation
contracts. Optional backend availability and scientific claim boundaries remain
specific to each handler and evidence artefact.

The `execute` handler creates a no-submit dossier and an operator script. It
does not contact a QPU or return hardware counts. Running an operator script is
a separate approved action. A recorded July 2026 keeper check verified a live
Hub panel render; this document makes no assertion about current hosted
availability without a fresh deployment probe.

## Workbench navigation

The stage rail follows the research loop after the project's home: **Workspace**,
then **Model**, **Run**, **Analyse**, **Compare** and **Evidence**. **Atlas** and
**Devices & Operations** are context destinations in the explorer. Stage
identifiers and addresses predate these labels and are unchanged, so saved
addresses keep working.

The Workspace view leads to work: links to continue in Model, Run, Compare or the
evidence catalogue, the capability catalogue of what the installation can do, the
worked local instruments, the evidence inspector and the local archive editor.
Model (the Build module) opens the existing compile recomputation, Kuramoto Play
and 3D Lab instruments, together with the program editor and compiler trace
inspector. Run (the experiments module) opens the source-bound local experiment
workflow described below. Analyse (the results module) opens the source result
inspector, program-AD replay, evidence inspection, the support explorer, gradient
explanations and scorecard. Compare holds the run comparison and the method
comparison. Evidence holds the committed capability declarations, support matrix,
gradient-plan explanation and baseline scorecard. Atlas shows its unavailable
workflow and a link back to Workspace. Devices & Operations holds dated provider
and device profiles. Every destination retains the requested project, revision
and snapshot context. The mode banner distinguishes standalone and embedded
layouts; federation hosts can pass `mode="embedded"` to the same exposed panel.

Hash addresses work on static hosting without server rewrite rules:

| View | Address |
| --- | --- |
| Workspace | `#/workspace` (also the empty address) |
| Model | `#/build` or `#/build/compile-recompute` |
| Run | `#/experiments` or `#/experiments/local-jobs` |
| Analyse | `#/results`, `#/results/program-ad-replay`, `#/results/gradient-debugger`, `#/results/qec-resources`, `#/results/mitigation` or `#/results/pulses` |
| Compare | `#/compare` |
| Evidence | `#/evidence` |
| Atlas | `#/atlas`, `#/atlas/architecture`, `#/atlas/claims` or `#/atlas/evidence` |
| Devices & Operations | `#/operations` |

Optional `project`, `revision` and `snapshot` query fields retain exact opaque
identity through links, reload and browser history. An optional `filter` field
carries a view's own filter in the same way; the stage that reads it admits or
refuses it, and links to other stages leave it behind. For example,
`#/build/compile-recompute?project=my-project&revision=revision-1` opens the
committed instrument while displaying that requested context. Opening an
address does not load or validate those identifiers, change the selected saved
archive, or attach a committed instrument result to that revision. The common
inspector displays requested identity separately from the original storage
owner's admitted saved project, workspace, archive and document digests.

Addresses are bounded to 4096 UTF-16 code units in both input and stable encoded
form; each supplied identifier has a 256-code-unit bound. A character outside
the Basic Multilingual Plane occupies two code units. Empty identifiers, repeated
or unknown fields, malformed UTF-8/percent encoding, control characters and
unsupported paths render an explicit route refusal. The current draft and
saved archive remain unchanged. Return to Workspace to continue editing.

The original editor remains mounted while navigating. A feature import or
render error has its own boundary and offers a Workspace recovery link without
clearing the editor. Unsaved edits survive navigation within the mounted panel;
reload restores the last saved archive. Export remains the independent backup.
View links and breadcrumbs are keyboard accessible, and navigating focuses the
view or its instrument target. Navigation wraps to fit narrow host layouts.

Text that you typed or pasted into another view is there again when you return
to it: program source, compiler trace, workflow graph, job request, both sides
of a run comparison, method comparison, result and evidence imports, the four
imports of Devices & Operations and the filters of the capability catalogue.
The view says that it shows kept text and offers **Discard kept ...** to put the
original back; a run comparison offers **Use current workspace as ...** instead.
Only the text is kept, never its verdict: inspect, preview or
compile it again. A workflow graph gets its text back only while the workspace
shows the graph that the text began from, and a saved graph is no longer kept.
The text stays in the memory of the page. It is not stored in the browser, the
address or the workspace archive, and a reload forgets it. Coefficients changed
in the parameter editor are not kept; save the revision before leaving Model.

**Search commands** and the search of the capability catalogue also find a view
by the public name of a project of the SCPN quantum computing group, for example
`SCPN-QC-HAL` or `decoder-witness`. The entry then says to which project it is
related. It shows where to look; it does not say that the project is installed
or that its files can be opened in that view.

Model, Run, Analyse, Compare and unavailable-view modules load on navigation. The compatibility
Workspace overview still includes its original instrument dependencies at
startup; lazy route modules do not imply that all numerical code has been
removed from the initial bundle. Existing federation name, expose key and
version-pinned shared React contracts are preserved.

### Keyboard, tables and display preferences

Use **Skip to current view** to focus the active view directly. **Keyboard help**
opens a modal with the native keyboard actions. Tab and Shift+Tab stay on its
Close control; Escape or Close returns focus to the button that opened it.
Navigation closes the helper and focuses the selected view.

The layout supports light and dark system preferences, 200% zoom and reduced
motion. Actions wrap within the view. Wide data regions have an adjacent
**Scroll ...** button. Tab to that button and press Enter or Space to focus the
region, then use the arrow keys to scroll its contents. Claim and verification
statuses remain written as text in either theme.

Kuramoto Play and 3D Lab provide **Order parameter data** and **Phase trajectory
data** tables. They show the original sample index, dimensionless order parameter
and each oscillator's phase in radians. Every sample remains available through
Previous samples and Next samples; at most 20 rows are mounted at once. Values
come from the same captured run used by the plots, with their original numeric
precision and oscillator order.

The linked coupling editor provides a **K_nm coupling edges** table alongside
its diagram. Its rows retain directed `j → i` identity, signed coefficient and
original unit. Choosing a row selects the same coefficient in the matrix and
value form. Zero coefficients remain selectable in the matrix.

The accessibility journey audits every delivered view in both themes, including
loading, empty filters, compiler refusals, malformed routes/evidence, offline
kernel transport, altered source digests and delayed old verification. It uses
the locked axe-core source with its default rules, retains complete reports,
and refuses serious or critical findings. Keyboard traversal inventories command
results with their search field focused, so focus-revealed actions are included
in the native Tab checks. A recorded walkthrough with an actual
screen reader supplies the separate assistive-technology evidence.

Run it against the actual built bundle and a separately owned source host:

```bash
PYTHONPATH=src:oscillatools/src:. python tools/studio_browser_journey.py \
  --scenario workbench_accessibility --base-url http://127.0.0.1:4173/ \
  --workspace-source-url http://127.0.0.1:4174/ \
  --output studio-accessibility-journey.json
```

Both addresses must be literal HTTP loopback origins with distinct ports; the
source host must serve the repository's Studio source at its root. The normal
locked Studio dependencies provide the auditor. `--axe-source` can identify an
already installed copy with the exact same content digest. The command performs
no installation, provider submission, workspace export or screenshot capture.

Every journey gives one action or assertion 15 seconds. `STUDIO_BROWSER_LIMIT_MS`
sets a longer limit in milliseconds for a busy host; a shorter one is refused.
`tools/wait_for_studio_servers.sh PID URL` waits until a server answers, at most
240 seconds or `STUDIO_SERVER_WAIT_SECONDS`.

### Verify local navigation

The `workbench_navigation` scenario exercises the original standalone panel,
an independently built federation consumer, a refused route chunk and the
original source panel. It checks saved archive and draft retention, deep links,
reload and browser history, malformed addresses, narrow-layout keyboard focus
and actual compile/gradient WASM recomputation. The federation consumer uses
the real remote `get`/`init` exports and the locked shared React providers.

Prepare the production bundle with `pnpm build` in `studio-web/` and
`python tools/build_studio_wasm_bundle.py` from the repository root. Build the
independent consumer with `pnpm exec vite build --config
browser-tests/federation.vite.ts --outDir <owned-host-directory>` in
`studio-web/`. Serve a separate preview containing the original built bundle
at its root and that consumer under `acceptance-host/`; keep the shipped
production bundle separate from these acceptance fixtures.

The second server is a root Vite server over an exact copy of the original
source, browser fixtures and configuration, with the original data and installed
dependencies available. Copy the two actual built files from `dist/wasm/`
inside that copy's `src/wasm/` so the source-relative imports resolve within
Vite's serving boundary. Studio CI prepares and verifies these copies in its
temporary directory, preserving the canonical source and kernel hashes.

With both owned loopback servers running, use a new output path:

```bash
PYTHONPATH=. python tools/studio_browser_journey.py \
  --scenario workbench_navigation --base-url http://127.0.0.1:4173/ \
  --workspace-source-url http://127.0.0.1:4174/ \
  --output /tmp/workbench-journey.json
```

The runner closes its browser contexts; the server owner stops both servers.
The result includes native V8 records for the original navigation and storage
owners, compiled module entries and generic shell contribution slots. Set
`STUDIO_WORKBENCH_COVERAGE` to this successful JSON alongside the required
`STUDIO_WORKSPACE_COVERAGE` and original panel-refusal evidence when running
the affected owner coverage cohort. The source qualifier verifies actual code,
source maps and current owner hashes before merging counters through the
existing Vitest provider. Stale, failed or incomplete evidence refuses.

## Workbench design

The workbench is a desktop-style application. These rules are the design every
view follows; a view that does not follow them yet is restyled by its own change.
Build is the reference view. Tokens and the shell's styles live in
`studio-web/src/tokens.css`. A module's own styles live in its folder (for example
`modules/build/build.css`), imported by the module entry so that embedded hosts
receive them with the main bundle. A module stylesheet uses only tokens that
`tokens.css` defines, defines no tokens and contains no colour value; the tests
check all three. A module rule that must yield to a shared rule keeps its
specificity low with `:where()` rather than relying on load order.

### Regions

| Region | Contents |
| --- | --- |
| Title bar | Product mark, command search (results open under the field while it has focus), module status items and the execution limit, keyboard help |
| Stage rail | The primary views, numbered in order; the current view is marked by the accent bar and weight |
| Explorer | Breadcrumbs, context destinations and the project explorer |
| Work area | The current view |
| Inspector | Requested and admitted identity; inspectors of a selected source |
| Jobs dock | Registered jobs and their lifecycle |
| Status bar | Source admission and the workbench mode |

Regions are slots of the module contract; a module contributes to them and does
not draw its own frame. The page scrolls as one, with the title bar and status
bar kept in view. Below 64rem the regions stack with the work area first after
the rail. Embedded hosts keep their own page.

### Tokens and colour sets

Every colour, radius, spacing step and type size the shell and the reference view
use is a token. Components name tokens, never literal values; a source scan in the
tests refuses a colour literal outside the token block.

Each colour token is written once as `light-dark(<light>, <dark>)`. The set in use
follows the system preference unless the admitted display setting `theme` is
`light` or `dark`; that setting is display-only and enters no numerical digest.
Every text and background pair the shell paints meets a 4.5:1 contrast ratio in
both sets, and the tests check it.

Text uses Hanken Grotesk and identifiers, digests and numbers use JetBrains Mono.
Both are bundled with the application (`studio-web/src/fonts/`), so the
interface works offline and under the content-security policy.

### Accent and trust states

The accent marks the current selection and the primary action of a view only;
Build's primary action is **Run simulation**. A primary action that cannot run
yet is shown disabled, with the reason in the same card.

Five trust states are distinguishable without colour. Each chip carries a label
and a shape:

| State | Label | Mark |
| --- | --- | --- |
| Recomputed here | Verified here | circle with a check |
| Bounded model | Bounded model | half-filled diamond |
| Fail-closed boundary | Fail-closed | square with a bar |
| Cannot be checked | Unverifiable | octagon with a cross |
| Simulated or operator-only | Simulated · operator only | dashed ring |

### Density, cards and tables

Content sits in cards on the surface colour with a 1px line and a 10px radius;
the spacing scale is 2, 4, 6, 8, 12, 16 and 24 pixels. Controls are at least
36px high and navigation targets 44px. A wide table keeps its own **Scroll ...**
button and region rather than widening the page. Numbers and identifiers are set
in the monospace face; column headers name the unit.

### Charts with intervals

A chart has a data table equivalent with the same samples. An estimate with an
interval draws the interval, and the table gives its bounds and the method that
produced it. A value without an interval is not drawn as if it had one.

### Empty and refusal states

An empty state says what is missing and how to supply it. A refusal names the
governing limit or the failed check where the action is, in the same card,
before anything runs. A surface that fails its guard is shown as an
**Unverifiable** block in place of its content; it is never hidden or replaced
by a placeholder value.

### Keyboard reach

Every control that is laid out can be reached with Tab. A disclosure renders its
content only while it is open, because Chromium lays out the content of a closed
`<details>` but does not focus it. A region does not scroll on its own unless it
also has a keyboard stop; long text wraps instead.

### Build: the reference instrument

Build follows the pattern every instrument takes: parameters and script, a
pre-flight estimate, the run, a live view, a result card and a session record.

- **Model tabs.** *Program* holds the program editor. *Coupling* shows the
  oscillators as a graph or as the matrix K, side by side with a phase circle.
  A coupling is selected on the graph by choosing its two end nodes (each node
  is a button; choosing the same node again cancels), by a matrix cell or by
  the i/j picker below the view. Every route selects the same coupling: the
  graph marks the edge and both nodes, and the matrix marks the cell and its
  mirror. The graph and circle
  show the same named phase snapshot: initial phases before a run and final
  phases after one. *Script* is the exact request a run submits.
- **Live result.** The live result card draws the order parameter R(t) with axes,
  a data table and the run statistics: initial and final R, time to 90 % of
  final R, and R of the final phases. It also reports the ground-truth check.
- **Right rail.** The rail holds the parameters, then the resource estimate with
  its admission verdict and **Run simulation**, then the evidence.
- **Bench.** The bench below has four tabs: messages, progress, a run log and the
  runs of this session. Up to twelve runs are kept with stable colours and can
  be drawn over the current one. Nothing from the bench is stored.

## Modules

The workbench shell owns layout, address parsing, source selection and local job
admission. Compiled modules contribute controls through the typed contract in
`studio-web/src/shared/contracts/module.ts`. The application lists their entries
in `studio-web/src/app/moduleRegistry.tsx`; an archive, URL or settings document
cannot load executable code or change that registry.

Each module has an identifier, the shell contract version it was written for
(`apiVersion`, as `major.minor`) and the manifest verbs and evidence schemas it
requires. The shell offers contract version `2.3`. It refuses a module from a
different major version or a later minor version when the registry is built,
before reading any of the module's contributions. A minor version only adds
optional contribution points. A module may contribute any of these slots:

- **Stages** declare their label, navigation group, deep-link instruments and
  work-area renderer.
- **Explorer nodes** identify admitted source documents by schema, digest and
  original content. Nodes with no matching admitted document cannot be opened.
- **Editors** render a registered stage control or an admitted document schema.
- **Inspectors** render read-only source information for declared schemas.
- **Commands** contribute searchable navigation or a registered local job request.
  A command may name further search terms (since contract 2.3), such as the public
  name of a project whose task its view shows. The search then says which name
  matched.
- **Jobs** declare their runner and source-bound estimate and call an existing
  execution owner.
- **Settings** render admitted settings schemas without changing their source.
- **Status items** (since contract 2.1) are short title-bar facts about what
  works here, such as Build's "Browser kernel · WASM". Each item has a label and
  a tone: `active` for something that works, `boundary` for a limit it keeps.
  The shell shows an item only while its module is available. The shell's own
  limit, "Remote execution off", is not a module contribution.
- **Capabilities** (since contract 2.2) say what the user can do and which
  runtimes that needs. The runtime names are generic (`browser-kernel`,
  `program-ad-kernel`, `browser-storage`, `local-service`, `hardware`), so the
  shell holds no domain names; an unknown or repeated need is refused when the
  registry is built.

Module presentation lives in `studio-web/src/modules/<module>/`. The shell, in
`studio-web/src/app/`, also owns the rendering of every contribution slot
(`app/moduleViews/`: stage editors, document views, explorer, command search,
job dock and the contribution boundary). Shared archive contracts, numerical
plans, worker protocols, storage and browser instruments live under
`studio-web/src/shared/`. The import guard reads actual TypeScript
syntax and rejects imports from a module into the shell or another module,
including dynamic imports and re-exports. Shared code cannot import
module presentation. Modules compose through shared services rather than reading
each other's implementation.

The shell passes every stage the same service set, defined in
`studio-web/src/shared/contracts/workbench.ts` as narrow interfaces:

| Interface | Provides |
| --- | --- |
| `NavigationServices` | Addresses that keep the requested context |
| `StageCompositionServices` | Other modules' editors and the host overview for a stage |
| `SourceServices` | The workspace, its verifiers and the admitted source records |
| `ExperimentServices` | The local experiment run |
| `WorkflowServices` | The local workflow run |

A module types its contributions with only the interfaces it uses (for example
Build uses navigation and stage composition), so the compiler refuses any other
access. A module that uses none declares `NoServices`. The interfaces of the
workspace, experiment and workflow controllers live in type-only files
(`workspaceService.ts`, `experimentRunService.ts`, `workflowRunService.ts`).
The import guard refuses a shared contract that imports an implementation hook
(a `use…` file).

Add a module folder and one registry entry to contribute a stage, command or
inspector; the shell and other modules require no edits. Removing that entry
removes its controls and addresses. Existing archive and document bytes remain
owned by the original storage and admission code. A source with no registered
editor or inspector remains readable in the generic source inspector, which
retains its original content rather than rewriting it into a known schema.

The one exception is the Workspace module. Its stage is the shell's home, the
breadcrumb root and the recovery target, so a registry without it is refused
when the workbench renders.

The conformance suite `studio-web/src/app/moduleConformance.test.tsx` holds
every registered module to the contract. For each module it checks that:

- its contract version is compatible;
- each of its stages opens with its label in the breadcrumb and with no route
  or contribution failure;
- with nothing declared by the installation it stays visible and names what is
  missing instead of failing;
- removing it closes its addresses and removes its rail links while every
  other stage keeps working.

A new module is covered as soon as it is registered.

The address table comes from registered stages: `#/<stage>` and
`#/<stage>/<instrument>` for declared names. Unregistered paths are refused.
Identifiers are lower-case words of at most forty characters. Duplicate module,
stage, instrument or slot identifiers, and commands targeting an absent stage or
job, prevent registry construction.

Every stage editor, document view, inspector, settings view and explorer
section renders inside its own boundary. If one throws, or its lazy code fails
to load, a notice names it and its module, and the other contributions keep
working. Code that is still loading shows its own loading line instead of
holding up the stage. A document view retries when another document is
selected. The stage as a whole keeps its route boundary, which offers the way
back to Workspace.

Unavailable modules stay visible and name their missing verbs and schemas.
Their renderers and commands remain unavailable. A manifest that fails its guard
declares no capabilities. Build, program authoring and compiler inspection each
require `compile`; a declaration does not grant permission to execute a job.

Local jobs run through the original experiment or workflow controller. The job
dock checks the current admitted archive, active stage, original prepared plan,
resource policy and worker ownership before execution. A module-supplied
`allowed` field cannot replace those checks. Cancellation, source changes and
leaving the active stage retain the original disposal requirements. Workflow
checkpoints saved by the running workflow remain part of its own source
lifecycle. The workflow estimate reports graph stages and sweep cells;
whole-graph memory is explicitly unknown, and the original runtime admits each
numerical stage before allocation. The `local-service` runner is unavailable in
this build; these commands do not submit remote provider jobs.

The default stages are Workspace, Model, Run, Analyse, Compare, Evidence, Atlas
and Devices & Operations. All earlier addresses are kept, and `#/compare` is new. Atlas retains its
unavailable-state explanation. The standalone workbench and the federation
expose use the same registered controls and the original storage and numerical
owners.

## Reproducible experiment graphs and sweeps

**Reproducible workflows** in Run composes a typed acyclic graph over the
original action owners. **Compose local workflow** creates `validate`, `simulate`
and `analyse` stages for the admitted classical Kuramoto revision. The dependency
view and **Workflow JSON** describe the same graph. **Preview workflow graph**
rejects cycles, unknown stage references and incompatible port schemas, dtypes,
shapes or units before saving. A type declaration does not establish scientific
model equivalence. An edit of the JSON or another definition withdraws the
result of the last preview. The notice of a completed save stays when the
workspace returns the graph that was saved.

Without an admitted baseline, composition and persistence stay unavailable.
Embedded graph editors may omit those host actions while keeping JSON and
dependency previews available. Leaving the workflow view aborts its pending
graph save through the original workspace transaction signal.

Save the baseline workspace before **Save workflow graph**. Every retained graph
binds its original immutable baseline. Graph composition and saves retain the
selected source when an earlier operation finishes late. Repeated save activations
share one pending transaction. Parameter overrides append immutable child revisions
through the existing parameter editor's validation rules. They preserve
source units and float64 values. The browser runs the shipped classical Rust/WASM
through its original disposable worker; it does not execute quantum executive
stages or substitute another backend.

The graph's `sweep.axes` identifies each stage, parameter and explicit value list.
For example, two `simulate.coupling` values and three `simulate.dt` values produce
six cells. Coordinates keep declared axis order, with the final axis varying
fastest. Seeds participate in cell identity; the deterministic classical source
uses no random seed. A seed becomes an action parameter only through an explicit
`seed_binding`. The source bounds are 256 cells and 4096 evaluations. Set
`evaluation_budget` explicitly: the three-stage six-cell graph requires 18
reservations. Budget exhaustion retains a partial journal.

**Run or resume workflow** saves each reservation before its original action,
then checkpoints the actual terminal outcome. Failed parents block their children.
Restart reuses only completed attempts whose graph, source, runtime, inputs,
current plan and dependencies match. Old failed or interrupted attempts remain in
history, and retries consume another evaluation. A changed source or runtime
refuses reuse while preserving prior data.

The progress display counts stages settled during the current traversal. Reused
stages count only after their saved output and current source plan are checked;
they do not create a new execution or consume another evaluation. Cancellation
remains available between these checks during a restart.

**Cancel workflow** waits for the original worker's disposal before retaining an
explicit cancellation checkpoint. Unconfirmed disposal blocks another worker.
If a host ownership callback or archive admission fails after computation, the
partial journal retains the native evidence. An archive admission refusal records
`archive_admitted: false`; those events have no admitted run reference and cannot
complete a dependent stage or serve as a replay source.
Leaving Run or changing the selected source cancels source ownership;
a late completion cannot write into the new selection. IndexedDB remains an
evictable local cache. Export the workspace for a portable backup; graph JSON
alone does not contain its source archive or raw result members.

Quantum executive graphs use the local `scpn-studio-workflow` command and the
existing nine verb handlers. The compiler example emits six cells of original
source and trace evidence without executing quantum gates:

```bash
python examples/studio_workflow.py > compile-workflow.json
scpn-studio-workflow compile-workflow.json --journal compile-journal.json
scpn-studio-workflow compile-workflow.json --journal compile-journal.json --resume
```

In a source checkout, `python -m scpn_quantum_control.studio.workflow_cli` supplies
the same command. Existing journals require `--resume`; the source file cannot be
its own journal. Checkpoints use an exact prior-byte guard, a per-target lock and
an atomic same-directory replacement. SIGINT requests cooperative cancellation at
an original synchronous action boundary. Current handler approval requirements
also apply to cached attempts. The `execute` handler still produces a no-submit
dossier; running its generated operator script remains a separate approved act.
The Python runtime snapshot resolves the optional Rust engine before hashing
its loaded extension. Importing that installed engine does not change the
identity used for resume; changed source or extension bytes still refuse reuse.
A workflow journal records producer evidence without attesting a physical device
or a complete transitive software environment.

The shared browser acceptance scenario exercises graph refusal, all six actual
cells, restart, failed-parent blocking and cancellation with original worker
closure on a built host and a distinct source host:

```bash
PYTHONPATH=src:oscillatools/src:. python tools/studio_browser_journey.py \
  --scenario experiment_workflow_runner --base-url http://127.0.0.1:4173/ \
  --workspace-source-url http://127.0.0.1:4174/ \
  --output studio-workflow-journey.json
```

Prepare those owned hosts and both WASM assets as described under navigation
verification. The runner closes its browser contexts; the server owner stops
both servers. No hosted availability or quantum equivalence follows from this
local classical journey.

## Local experiment and portable replay

Open **Run**, then **Open Kuramoto sample**. The committed classical
mean-field sample becomes an unsaved workspace draft; opening it starts no
worker. Select **Validate experiment archive**, then **Edit source parameters
in Workspace**. The existing linked parameter editor validates typed values
against their immutable specifications. **Save parameter revision** appends a
child revision and retains the original input bytes and parent identity.

Return to Run and choose **Prepare numerical plan**. Inspect its exact
revision, plan fingerprint, shipped kernel digest, method, float64 precision,
source shape, actual native limits, declared byte/work estimates and policy
origin. The original source records matching requested/effective settings and
the browser environment observed when it was created. These imported
observations remain historical metadata. The deterministic source has no
numerical seed. Phases use radians; `dt` uses unscaled model-time, and frequency
and coupling use radians per model-time. No conversion to physical seconds is
implied.

**Run numeric byte budget** optionally supplies a canonical nonnegative decimal
ceiling below the recorded source policy. Empty retains that policy; zero
refuses before worker allocation. Changing the field disables execution until
another plan is explicitly prepared. The declared plan includes the original
numeric buffers, source validation, transfer copies and both retained and
transferred kernel bytes. Browser capacity and computation duration are not
measured by this admission. The visible operational timeout controls disposal,
without guaranteeing that the browser scheduler will meet it.

**Run experiment** explicitly starts the original disposable Rust/WASM worker.
The worker validates source, revision, plan and build identity before admission.
Success appears only after its genuine result and observed disposal. The table
contains the original order-parameter samples, and the final-phase list retains
oscillator order and radians. This ABI returns final phases and an order-
parameter trajectory; it does not supply a complete phase history. The result
is a classical Kuramoto calculation, with no quantum-spin, physical-device or
provider execution claim.

**Cancel experiment**, navigation away from Run, a selected source edit
or unmount disposes the owned worker. Its original diagnostic events remain
bound to the captured revision and plan. A failed, cancelled or stale attempt
cannot acquire a success badge. A changed immutable revision cannot inherit an
old result or save it as its own. Unconfirmed disposal blocks further runs and
attempt saves in that mounted workbench.

**Save experiment attempt** uses the existing browser archive transaction and
requires an unchanged selected source plus disposed diagnostics. It appends a
`local_run_record.v1`, the exact effective plan/input/policy, and original output
bits for a successful run. The five original workspace document formats remain
unchanged. Imported data cannot install verifiers or execute a recorded kernel;
replay additionally requires its digest and native bounds to match the actually
shipped module. Unsupported or altered producer content refuses admission.
Unexpected operation faults show a fixed message while retaining the draft;
deliberately authored refusals identify the rejected local operation.

Use **Export saved experiment** for the committed browser archive, or **Export
experiment attempt** for a disposed current-source attempt without changing
browser storage. Persistence-unavailable browsers retain portable export and
explicitly disable saved-state claims. Keep an independent exported backup.

In a clean browser context, open Workspace, select the exported local JSON file,
preview the complete archive and explicitly save it. In Run, **Prepare
saved replay** re-admits the original completed record and recomputes its exact
numerical plan. It starts no worker and makes no fresh success claim. **Run
experiment** creates a new run and attempt identity, then compares every actual
output binary64 bit with the saved original. An exact match is labelled
**Original float64 replay verified**; a difference remains a failed attempt with
the original numerical diagnostics retained.

The original shared browser dispatcher exercises sample/edit/plan/run/save,
zero-budget refusal, cancellation, a genuine new source revision, worker entry
failure, altered archive bytes, missing WASM and fresh-context import/replay:

```bash
PYTHONPATH=src:oscillatools/src:. python tools/studio_browser_journey.py \
  --scenario local_experiment_journey --base-url http://127.0.0.1:4173/ \
  --workspace-source-url http://127.0.0.1:4174/ \
  --output studio-local-experiment-journey.json
```

The built preview and optional source host follow the preparation described
above. The source host must be a distinct root HTTP loopback origin. Its actual
V8 record requires the original experiment, Workbench and workspace owners,
including the registered job and compiled shell composition.
Set `STUDIO_EXPERIMENT_COVERAGE` to successful current-source evidence alongside
the required `STUDIO_WORKSPACE_COVERAGE`. The existing converter/provider
preserves native zero counters and checks exact source maps and hashes before
merging. Raw observations are not a measured coverage percentage.

The separate Python `simulate` handler evolves the original undecomposed Qiskit
operator through the supported local Python/Qiskit solver. Trotter parameters
do not turn that execution into a decomposed circuit calculation. A declared
Rust plan remains inspectable, but full quantum-trajectory execution on that
backend is unavailable and refuses explicitly; it cannot silently execute
through Python while claiming Rust. This handler and the browser's classical
phase worker have distinct model and output contracts.

## Source result values and exports

After a successful disposed local experiment, open **Analyse**. **Result value
inspector** shows the original order-parameter trajectory and final phases from
that plan and output. The caption identifies the requested model-time grid:
the kernel reports no measured timestamps or full phase history. The output
artifact SHA256 matches the saved experiment's original output bytes. A failed,
unconfirmed or differently bound attempt refuses result admission.

To inspect an existing Python synchronisation analysis, paste the complete
`scpn-studio-run analyse` JSON export into **Result producer JSON**, then choose
**Inspect producer result**. For a large export, use **Open a producer JSON
file** instead: the file is read and inspected directly, without placing tens
of MiB in the text area, which can take minutes to lay out. Its original filtration thresholds, Betti counts
and producer-declared units remain explicit. The source SHA256 identifies the
imported bytes; metadata admission does not verify the producer's scientific
claims or attestations. Malformed, unsupported, oversized or inexact integer
sources leave the previous imported result and saved workspace intact.

The message below the controls belongs to the current input only. Editing the
text, choosing a file or starting another inspection withdraws it. **Selected
file** names a chosen file until the text is edited or inspected. A result that
is still shown from an earlier input is marked as an earlier one. Its origin,
the text area or a file name, and its source SHA256 stay beside it. A file that
cannot be read is reported, and the text can be inspected again at once.

Each panel declares its series, histogram, spectrum or matrix form. Charts use
those source coordinates without deriving bins, spectra, timestamps or unit
conversions. Choose a chart marker or a raw row's **Select** button to link the
same coordinate and object across panels. Plot markers support **Enter** and
**Space** as well as pointer selection. A screen reader finds each chart as a
named document with one button per marker. **Scroll … raw values** focuses
the named raw table region for keyboard scrolling. The live SVG and SVG export
use the same original geometry; source labels render as text rather than HTML. Raw tables show at most 20 rows per
page; **Previous** and **Next** retain access to every original sample. Charts
display at most 1000 original points per panel, including the selected point and
endpoints. Display reduction and rounded labels never replace the raw values.

Missing, NaN and refused samples remain written as distinct states and break
connecting lines. Partial outputs carry an explicit notice. An absent interval
reads **Not estimated**. A supplied interval retains its original lower/upper
bounds, estimator method and reported level; no zero error bar or generic
uncertainty estimate is supplied.

**Export raw CSV** downloads every raw sample with source coordinate/object,
units, dtype, state and interval metadata. **Export SVG** downloads the displayed
charts and the complete raw source metadata. Both retain the evidence caption,
claim boundary and source SHA256, including when chart points are reduced.
Exports are local downloads and leave saved workspace state unchanged. The
inspector accepts at most 16 panels and 131,072 samples in a producer import of
at most 64 MiB UTF-8. These are product bounds, not measured host capacity. They
are set so that an export at the sample ceiling, written by the CLI with
two-space indentation and full-precision numbers, still fits the byte bound.
The resource budget journey opens a 100,000-point trajectory as a file and
records the time to admit and draw it and the live JavaScript heap it adds.
When a panel has more samples than its 1,000 chart markers, the chart keeps each
segment's smallest and largest value, the first and last samples and the
selected sample. No extremum disappears from the chart, and the table and the
exports keep every sample.

The original browser dispatcher checks actual shipped WASM values against their
saved output identity, imports an actual CLI export with nonuniform thresholds,
reads CSV/SVG downloads, audits the page with axe and refuses malformed imports
without another worker:

```bash
PYTHONPATH=src:oscillatools/src:. python tools/studio_browser_journey.py \
  --scenario result_value_inspector --base-url http://127.0.0.1:4173/ \
  --workspace-source-url http://127.0.0.1:4174/ \
  --output studio-result-value-inspector.json
```

Prepare the built preview and distinct root source host as described above.
Successful current-source evidence supplies `STUDIO_RESULT_COVERAGE` to the
existing native converter and affected owner coverage cohort. It requires all
11 original Results, result-projection and workspace owners, preserving exact
source hashes, maps and native zero counters. Raw browser observations remain
separate from the subsequently measured coverage percentage.

## Gradient debugger

Open **Analyse**, or search for **Open gradient debugger**, to reach the
gradient debugger at `#/results/gradient-debugger`. Choose an objective,
transform, backend and framework. Only combinations the gradient plan declares
and programs the repository commits can be chosen.

Each choice shows the declared plan:

- the method;
- the framework and backend;
- the cost in backend evaluations and shots;
- whether finite-shot variance is involved;
- the plan's warnings.

What happens next depends on the choice:

- **A combination the plan blocks** is refused before anything runs, with the
  plan's own reasons. For example, higher-order derivatives on a sampling
  backend are refused because "hessian support is limited to deterministic
  local backends".
- **A framework the browser cannot run**, such as JAX, Qiskit or a provider
  callback, is never emulated. The debugger instead prepares the exact local
  command and its parameter file:
  `scpn-studio-run differentiate --action-id … --params-file …`. That command
  differentiates the same objective with the package's own backends. Nothing is
  submitted from the browser.
- **A committed program** is replayed by the browser WASM kernel. Its view shows:
  - the parameters with a **Trainable** mask, and which inputs are active;
  - the gradient under that mask, as the parameter-shift rule states it (frozen
    parameters are zero);
  - the forward and reverse flow of the program;
  - a comparison of the `differentiate` action's reverse-mode value and
    gradient, its central finite-difference cross-check, the owner's exact-state
    reference with its framework versions and circuit fingerprint, and the
    browser recompute.

  The recompute runs only after the replay input matches its committed SHA-256.
  It agrees when every value is within the float64 budget
  `|actual − reference| ≤ 1e-10 + 1e-8·|reference|`. A budget is used rather than
  bit identity because `sin` and `cos` come from each platform's math library.

The committed programs live in `data/studio/gradient_debugger_units_20261030.json`.
They include RY(θ) followed by a Z measurement, which gives ⟨Z⟩ = cos θ with
gradient −sin θ at θ = 0.4, and a two-angle program for the trainable mask.

- Regenerate the file with
  `python -m scpn_quantum_control.studio.gradient_debugger_artifact --write`.
- `--check` compares it with a fresh build. It compares numbers within the same
  budget and everything else exactly.

## QEC and future resources

Open **Analyse**, or search for **Open QEC and future resources**, to reach the
instrument at `#/results/qec-resources`. It keeps three different things in
separate tabs. The browser chooses among source values and computes none of
them.

- **Decoder simulation:** seeded toric-code Monte Carlo of minimum-weight
  matching, at distances 3 and 5 and bit-flip rates from 0.003 to 0.1, with
  2000 trials each.
  - Choosing a distance and a rate shows that sample's failures, rate, seed and
    exact Clopper-Pearson interval.
  - The interval states its trial count. With no failure observed, its upper
    bound is still positive, for example 0.00184 for 0 of 2000.
  - The single-error syndromes of the chosen distance list each flipped data
    qubit, the checks that fire and whether matching corrects it.
  - At a rate of 0.1, above the matching threshold, distance 5 does not beat
    distance 3, and the instrument shows that as it is.
- **Offline readiness:** the committed multicircuit decision, its supported and
  blocked claims, and every decoder aggregate with an interval recomputed from
  its counts. *Hardware logical-error reduction* always reads **not measured**.
  No reduction factor is derived from a simulation.
- **Future resources:** the phenomenological estimate for a bounded
  eight-oscillator problem across physical error rates.
  - Choosing a rate shows the code distance, data-patch qubits, T count,
    syndrome time floor and the payload digest. A different rate gives a
    different estimate and digest.
  - Three stated overhead scenarios (routing factor, factories, decoder
    latency) give total qubits and time floors.
  - The overheads excluded from the base estimate, such as lattice-surgery
    routing, magic-state factories and decoder latency, are always listed.
  - A rate at the threshold ansatz is shown as the source's refusal, not as an
    estimate.
  - A log-log plot shows data patches as dots and the scenario range as bars.
    No named device is assessed.

The data lives in `data/studio/qec_resource_instrument_20261031.json`.
Malformed data, a sample that claims a measured logical-error reduction, or an
interval inconsistent with its counts refuses the whole instrument.

- Regenerate it with
  `python -m scpn_quantum_control.studio.qec_resource_instrument_artifact --write`.
- `--check` compares it with a fresh build. It compares numbers within
  `|actual − reference| ≤ 1e-10 + 1e-8·|reference|` and everything else
  exactly.

## Mitigation and readout

Open **Analyse**, or search for **Open mitigation and readout**, to reach the
instrument at `#/results/mitigation`. It keeps three different things in
separate tabs. The browser chooses among source values and computes none of
them. Labels read classical bits from highest to lowest, so the rightmost
character is classical bit 0.

- **Readout correction:** stated calibration and measurement counts corrected
  by `mitigate_counts_with_uncertainty`, which inverts the full measured-basis
  calibration without clipping. These counts are fixtures, not device
  measurements.
  - Each case shows its measurement map (for example `c0←q2, c1←q0`, with
    qubit 1 not measured), the raw counts and frequencies, the calibration
    matrix, the calibration and measurement shots and the condition number.
  - Corrected values are signed. Negative ones are marked and named, and the
    sum is stated; nothing is clipped or renormalised into a probability.
  - Each value has a standard error from the measurement counts and one from
    the calibration counts, shown together and separately.
  - The plot draws raw frequencies beside the corrected values, with a zero line
    and error bars, in the case's label order.
  - **Download CSV** exports the raw and corrected columns, headed by the
    measurement map and the case status.
  - The five cases are a permuted, partial map; an identity calibration, which
    leaves the frequencies unchanged; counts that correct to negative values;
    an ill-conditioned calibration (condition number 100), whose corrected
    values reach 26 and whose standard errors are about half their size; and a
    singular calibration, which the source refuses.
    A refused case keeps its raw counts and states the reason.
- **Zero-noise extrapolation:** counts at noise scales 1, 2 and 3, corrected
  with one shared calibration and extrapolated linearly by
  `zne_extrapolate_with_readout_uncertainty`. Each scale shows the raw and the
  corrected Z0 Z1 parity with its standard error, and the extrapolation shows
  the zero-noise estimate, its 95 % interval, the method (`gls-delta`) and the
  fit residual. The shared calibration's correlations enter the interval.
- **Hardware pairs:** the measured raw-versus-corrected parity pairs of the
  committed readout-mitigation summary, admitted by the federation gate, with
  the summary's own method and caveat: its correction is a state-specific
  parity inversion, not a full confusion-matrix inversion.

The data lives in `data/studio/mitigation_instrument_20261031.json`. Malformed
data, counts that do not add up to their shots, a label list that misses or
repeats a label, negative values that are not all named, or a hardware section
that claims a full confusion matrix refuses the whole instrument.

- Regenerate it with
  `python -m scpn_quantum_control.studio.mitigation_instrument_artifact --write`.
- `--check` compares it with a fresh build, numbers within
  `|actual − reference| ≤ 1e-10 + 1e-8·|reference|` and everything else
  exactly.

## Pulse feasibility

Open **Analyse**, or search for **Open pulse feasibility**, to reach the
instrument at `#/results/pulses`. Each design is a set of pulses in seconds and
rad/s, checked by `assess_pulse_design` against declared limits: the sample
period, the start and duration grid, the conversion from rate to native
amplitude, the largest amplitude and amplitude step, and the coupling map. The
browser chooses among source values and computes none of them.

- **Design and placement.** A timeline shows each pulse on its drive or coupler
  lane, and tables list the pulses (start, duration and rates) and the
  logical-to-physical placement. The limits are shown in their own units.
- **Violations at their source.** Every violation keeps the owner's code and
  text and the pulse or channel it names; that pulse is marked on the timeline.
  The cases include a start half a grid step off and a segment above the
  amplitude limit, and a coupler between qubits the coupling map does not join.
- **Native pulses.** Only a feasible design lists its native pulses: channel,
  physical qubits, start sample and sample count.
- **Dated capability snapshots.** Limits can be copied from a provider snapshot
  with an observation and an expiry time. Validity is decided at the fixed
  assessment time; an expired snapshot refuses the dossier even for a feasible
  design.
- **No-submit dossier.** **Download no-submit dossier** saves the owner's export
  of a feasible design with a current snapshot. It records zero submissions, no
  hardware submission and no device authority. Design units never make a
  schedule executable: there is no submit or run control, and every case says so.

The data lives in `data/studio/pulse_instrument_20261031.json`. A case or
dossier that submits or claims device authority, a feasibility flag that
disagrees with the violations, native pulses for an infeasible design, or a
dossier for an infeasible design or an expired snapshot refuses the whole
instrument.

- Regenerate it with
  `python -m scpn_quantum_control.studio.pulse_instrument_artifact --write`.
- `--check` compares it with a fresh build, numbers within
  `|actual − reference| ≤ 1e-10 + 1e-8·|reference|` and everything else
  exactly.

## Local job service

The optional local job service runs an existing local handler, such as
`simulate`, as a durable job. Close or reload Studio while it runs, then
reconnect to the same attempt, its events and its sealed record; nothing is run
twice.

Start it from the repository environment:

```bash
python -m scpn_quantum_control.studio_workspace.jobs.service \
    --root /path/to/job-storage --port 8765 \
    --allow-origin http://127.0.0.1:4173
```

It prints its address and a session token (or writes the token, mode 0600, to
`--token-file`). In Studio, open **Run** or search for **Open local job service**
(`#/experiments/local-jobs`), enter the address and the token, edit the request
and choose **Run job**. The panel shows the attempt's state, its numbered events
and the digest of the sealed record. To reconnect, enter the attempt id and
choose **Reconnect**: the whole history is replayed from the first event.

The address and token belong to the workbench, not to the panel: they stay
when you move between stages, and every other view that uses the service reads
the same connection. Its status follows the calls you make. An answer marks the
service connected; a service that does not answer (down, a wrong address, a
malformed answer or an address that is not `http://127.0.0.1:<port>`) marks it
refused; the refusal of one request leaves the status as it was. Nothing
contacts the service before you do, and changing the address or the token
returns the status to not connected.

What the service guarantees:

- **Local only.** It binds `127.0.0.1`, requires the token on every request,
  and accepts only its own `Host` and the `--allow-origin` origins. Only verbs
  whose contract needs no approval and touches no hardware are available;
  `execute` is refused even with an approval.
- **Explicit browser origins.** Each `--allow-origin` value must be an ASCII
  HTTP or HTTPS origin with a host and optional port, without credentials, a
  path, query, fragment, whitespace or control characters. Invalid values
  stop startup before a socket is bound. Normal and preflight responses use
  the matching configured origin; malformed or unlisted origins are refused.
- **No paths or code from the caller.** A request names a project, a revision,
  an idempotency key, a verb, an action id, parameters and optionally a backend.
  Any other field, or an identifier that could name a path, is refused before
  anything is written.
- **One attempt per idempotency key.** Repeating a request returns the same
  attempt; reusing a key for a different request is refused.
- **Owned processes.** Each attempt runs in its own process group with
  memory, CPU-time and file-size limits. Cancellation, expiry and shutdown end
  an attempt only after its processes are stopped and reaped.
- **The same threads on every host.** A worker sets the thread counts of
  OpenBLAS, OpenMP, MKL and the Rust engine to `worker_threads` (one by
  default) before they load, replacing any inherited value. Each library
  thread reserves address space, so with one thread per core a worker on a
  large host would exceed its memory limit.
- **Restart reconciliation.** After a crash, the next start stops any worker
  the old service left behind. A complete sealed record proves completion;
  otherwise the attempt is recorded as *interrupted* and is never run again.
- **Transactional journal.** Attempts and events live in one SQLite file under
  `--root`; an attempt's terminal state and its event are written together, and
  neither changes afterwards.
- **No lost end.** While another process holds the journal or its disk is full,
  the service says so once on its error output and keeps how each stopped
  worker ended. It records that as soon as the journal can be written again. A
  worker whose start cannot be recorded is stopped, and its attempt stays
  queued.
- **A failed start ends one attempt only.** When the system refuses to start a
  worker, that attempt ends as *failed* with the system's reason and the queue
  goes on.

The bounds (workers, queue, time, memory, threads, request, record and journal
size) are explicit `LocalJobPolicy` values. The service is not exposed to other
hosts and does not authenticate users beyond the session token.

## Immutable revision and run comparison

Open **Compare** and use **Compare immutable revisions and runs**. The baseline
and candidate initially contain the current workspace's exact archive text.
You can also choose an original archive file or paste its portable JSON into
either side. Select **Read baseline archive** and **Read candidate archive**
before choosing their immutable revision and recorded run. **Revision metadata
only** shows the source semantics without claiming a completed result.

Select **Compare selected immutable sources**. The panel shows original program,
parameters, units, requested/effective settings, origins and evidence-reference
differences before numerical values. An archived run retains its own revision,
plan and raw output identities. Comparison grants no execution or provider
authority and never saves, rebinds or rewrites either source.

Numerical differences require matching estimand, units, model and original
dataset, backend, precision, shot protocol, calibration and uncertainty meaning.
Changed or unsupported declarations remain visible and block subtraction;
missing, failed or cancelled results remain explicitly unavailable. No unit
conversion, scientific equivalence or uncertainty estimate is inferred.

For supported original local runs, alignment uses the exact source object and
requested `i × dt` coordinate. The original WASM output does not report measured
timestamps. No interpolation or nearest-time matching occurs. Baseline-only
and candidate-only observations remain in the raw table, whose pagination
preserves every original value. A matched finite difference is candidate minus
baseline; an overflowing difference stays unavailable. No aggregate ranking is
derived from these values.

Returning to Workspace, reloading the saved archive or reopening Analyse retains
the original revisions and raw members. A refused import retains the previous
admitted comparison and saved workspace. Use **Use current workspace as baseline**
or **Use current workspace as candidate** to replace only a comparison input,
then read it again. Browser storage remains a cache; export an independent backup
through the original Workspace or Run controls.

The original shared browser runner exercises genuine original WASM runs,
incompatible declarations, all unmatched samples, source preservation and native
worker disposal against the actual build and an optional distinct source host:

```bash
PYTHONPATH=. python tools/studio_browser_journey.py \
  --scenario immutable_run_comparison --base-url http://127.0.0.1:4173/ \
  --workspace-source-url http://127.0.0.1:4174/ \
  --output <owned-new-evidence-path>/comparison-journey.json
```

Serve the original production bundle and exact source copy with both shipped
WASM files as described in the workbench browser setup. The server owner closes
both hosts; the runner closes every browser context on success and failure.

## Method comparison and uncertainty

Compare includes **Method comparison and uncertainty** at
`#/compare`. Import a native comparison file or paste its exact
JSON, then select **Read native method comparison**. The three captured examples
show a synthetic full population, existing estimator intervals and actual
original solver results. Reading evidence calls no solver or provider and does
not write the workspace cache. Malformed or unsupported replacement preserves
the last admitted comparison and its original download.

Files must contain valid UTF-8 within the four mebibyte input bound. Malformed
byte sequences refuse before replacing the current source. A leading UTF-8 BOM
is preserved in the draft and refused by the strict JSON reader; it is never
silently removed to admit a changed source.

The summary displays every method's retained/observed population sizes, mean,
sample variance (n−1), full known cost and native difference against the declared
reference. `require-complete` refuses an aggregate when any repetition is missing
or failed; explicit `available-case` retains their identities and discloses its
observed denominator. Missing values never become zeros. Every original row is
retained; the table displays 20 at a time. **Inspect retained repetition** reveals
its source model, precision, observable, shots/protocol, seed, initial condition,
estimator and full resource declaration. Selection leaves all-run statistics
unchanged, including when the selected observation is the best seed.

Unknown compilation, data movement, execution or memory fields remain
**unavailable**. Advisory wall time is separate from full cost. Incompatible
meaning/precision/seed populations or interval protocols, unknown/exceeded
budgets and unavailable aggregates show the source's refusal to rank. Actual
original phase-ODE and quantum-XY examples deliberately preserve their different
models, observables and initial conditions; their native refusals remain visible.

Intervals retain their original estimator, nominal coverage, bounds, standard
error, shots and resampling count. They are per-run estimator intervals, not a
confidence interval for the all-run mean. The captured synthetic check uses all
200 predetermined seeds (0–199), 1000 shots each, Bernoulli probability 0.75 and
true order parameter 0.5. Existing analytic and bootstrap estimators both cover
182/200 cases (91%) at nominal 95%; the Wilson interval is approximately
[0.862234, 0.942313] and excludes 0.95. The bootstrap retains 2000 resamples and
its declared seed for each repetition. All count samples and 400 original
estimator rows remain in `data/studio/method_comparison_cases.json`. The view
shows this check only for its exact captured artifact digest. It is a negative
observation under this fixed synthetic protocol, not a general calibration or
hardware result. No seed, confidence level or acceptance threshold is tuned to
hide it.

**Original source identity and claim boundary** shows the producer declaration
and content digest. A matching digest detects content changes; it does not
authenticate the producer or certify scientific validity. **Download original
method comparison** retains the exact admitted JSON bytes, including large
integers and signed zero. Imported statistics are source declarations; the
browser does not recompute or certify them. No significance, speedup or quantum
advantage follows from this instrument.

Generate a native export with the
[comparison API and CLI](benchmarks_api.md#complete-retained-population-comparisons).
The shared browser runner exercises both the production build and its distinct
original source host, preserving actual native V8 ranges for qualification:

```bash
PYTHONPATH=. .venv/bin/python tools/studio_browser_journey.py \
  --scenario method_comparison_instrument --base-url http://127.0.0.1:4173/ \
  --workspace-source-url http://127.0.0.1:4174/ --output method-journey.json
```

Supply the successful journey as `STUDIO_METHOD_COMPARISON_COVERAGE` alongside
fresh `STUDIO_WORKSPACE_COVERAGE` when running the dedicated comparison coverage
cohort. Original source hashes/maps and complete owners are required; counters
alone do not establish any percentage. CI requires 100% statements, branches,
functions and lines for each comparison UI owner and exact native coverage for
the complete comparison producers and their dedicated regressions.

## Provider and device profiles

Open Devices & Operations, then Open declared profiles to inspect the committed
offline catalogue. Select an exact route explicitly. The view shows provider,
broker, physical device, HAL backend, modality, region, SDK and IR declarations,
capture date and age, calibration timestamp/reference and opaque credential
configuration references. Pulse and analog options retain the native HAL reason
when disabled; an enabled option displays its declaration without executing it.

HAL declarations and route-operation declarations are displayed separately from
supplied observations. Unknown availability, limits and support remain unknown;
an observed zero queue depth and an explicit unsupported value retain their
meaning. Dates and supplied observations do not certify current availability,
calibration freshness or authentication. Open declared profiles performs no
provider refresh and reads no credential values.

The original dated profile format cannot represent a configured native HAL
`max_shots` declaration. The producer refuses such a declaration rather than
dropping its limit; ordinary built-in profiles with no declared shot ceiling
retain their exact existing export. Operator admission uses the native HAL
capacity checks independently of the dated profile export.

Inspect profiles admits `studio.backend-profiles.v1` JSON with exact row and
envelope SHA-256 identities. Counts retain unsigned 64-bit precision. The input
ceiling is 1 MiB of UTF-8 and 256 distinct routes; these are contract limits,
not measured latency guarantees. Extra fields, malformed references, invalid
dates or altered digests refuse the whole import and preserve the prior admitted
selection. Export admitted profiles downloads the exact admitted input text.

Imported plan, calibration and review digests are metadata references. They grant
no run approval. Selecting another route or importing changed dated metadata
clears all dependent references, including when two brokers name the same physical
device. References survive only for the exact same row digest. Selection belongs
to the mounted profile view; export before leaving it or reloading. The pasted
text stays until a reload. Workspace archives and unsaved workspace drafts
remain independent.

The native adapter reuses the existing route catalogue and HAL profiles. Its
typed canonical bytes and schema-prefixed SHA-256 digests come from the shared
`scpn_quantum_control.canonical_encoding` contracts owner. Workspace readers use
the same implementation through their existing `studio_workspace.canonical`
imports; HAL export loads no Studio module. Profile wire fields and digests are
unchanged by this shared ownership.

```python
from scpn_quantum_control.hardware.provider_capability_discovery import build_backend_profiles

profiles = build_backend_profiles(observed_at="2026-10-03")
assert profiles["body"]["no_submit"] is True
```

Supply an explicit capture date when producing a new offline catalogue:

```bash
PYTHONPATH=src:oscillatools/src python tools/export_backend_profiles.py \
  --observed-at 2026-10-03 --output /tmp/backend-profiles.json
```

Against an owned built preview with its actual WASM, `operator_backend_profiles`
checks exact integer transport, offline/unknown state, malformed recovery,
route-bound reference invalidation, exact downloads, original workspace draft
custody and genuine compile recomputation. It refuses actual page errors,
requests outside that preview and submission attempts:

```bash
PYTHONPATH=. python tools/studio_browser_journey.py \
  --scenario operator_backend_profiles --base-url http://127.0.0.1:4173/ \
  --output /tmp/backend-profiles-journey.json
```

The runner closes its browser context; the preview owner stops its server.

## Supported program authoring

Open Model to edit a program source or append an operation through the form.
Compile source invokes the shipped Rust/WASM compiler. The result displays
ordered IR, parameter bits, source positions, classical conditions and readout
pairs. **Emitted — not executed** means the source was admitted and recorded.
This action constructs no numerical result and submits no provider job.

Changing source immediately clears the current compiled plan and disables its
export. A late result for an earlier draft is discarded. The last ten compilation
attempts retain their original revision and digest or refusal category. This
history belongs to the mounted editor. The source text itself is there again
when you return to Model; export it before reloading. Workspace archives and
earlier saved results remain independent.

The supported source is a bounded OpenQASM 2.0 subset:

| Construct | Supported form |
| --- | --- |
| Preamble | `OPENQASM 2.0; include "qelib1.inc";` |
| Registers | One `qreg q[n];`, 1–8 qubits; optional `creg c[n];`, 1–64 bits |
| Single-qubit gates | `h x y z s sdg t tdg id sx sxdg` |
| Parameter gates | `rx ry rz p u1` with one parameter; `u2` with two; `u u3` with three |
| Two-qubit gates | `cx cz swap`; `rxx ryy rzz` with one parameter |
| Effects | `measure q[i] -> c[j];`, `reset q[i];`, `barrier q;` or indexed barrier operands |
| Classical control | `if(c==unsigned_integer)` followed by one supported gate |

Parameters are finite decimal binary64 values in radians. Expressions such as
`pi/4`, custom gate definitions, other register names, arbitrary includes and
Python are refused. Indices and conditions use canonical unsigned decimal text.
Conditions retain all 64 bits without conversion to JavaScript numbers. Source
is limited to 1 MiB of UTF-8, 65,536 tokens and 4,096 operations. Comments remain
inert and are retained in the exact original source. An unsupported token or
missing token has an original half-open Unicode scalar span and one-based
line/column. Select offending source transfers that location to the text field.

Export exact source downloads `program.qasm` with the compiled source unchanged,
including its comments and formatting. The `studio.program-source.v1` record
stores SHA-256 of those UTF-8 bytes and ordered IEEE float64 parameter hex values,
including signed zero. Its `execution_status` is `emitted_not_executed`.

Native Python imports use the actual Qiskit compiler through the same admitted
subset. The `ryy` extension binds explicitly to Qiskit's `RYYGate`. Exact native
export uses roundtrippable decimal parameters; it does not approximate them with
pi aliases. An independent nonzero global phase is refused because this source
format cannot encode it. Conditional blocks must contain a single supported gate
with no else branch or independent block phase.
Native operations must use the supported gate's standard native classes;
custom or modified gates cannot export under a built-in name.

```python
from scpn_quantum_control.studio.program_authoring import (
    compile_program_source, export_program_source, import_program_source,
)

source = '''OPENQASM 2.0;
include "qelib1.inc";
qreg q[2];
creg c[2];
rz(-0.7853981633974492) q[0];
measure q[0] -> c[1];
if(c==2) x q[1];
'''
record = compile_program_source(source)
circuit = import_program_source(record.source)
restored = compile_program_source(export_program_source(circuit))
assert restored.measurements == record.measurements
```

The existing `compile` executive handler accepts `{"program_source": source}`
as its source mode, using the declared Python backend. Network parameters cannot
be mixed into this request. Its generated reproduction script emits the original
source record and verifies its digest; running gates remains a separate action.
The original XY network mode and static-unitary qualifier retain their own
contracts for backends and effectful circuits.

Against an owned built preview with the actual WASM, the shared acceptance runner
checks source cases, exact downloads, structured controls, draft invalidation and
delayed real compiler responses:

```bash
PYTHONPATH=. python tools/studio_browser_journey.py --scenario program_authoring \
  --base-url http://127.0.0.1:4173/ --output /tmp/program-authoring-journey.json
```

Use a new output path. The runner blocks requests outside the preview and closes
its contexts; the process owner stops the preview server.

## Compiler trace inspection

Open Model to import a native compiler trace or open the explicit native example.
The inspector shows each pass's input and output source, IR digests, parameters,
logical-to-physical qubit layouts, classical output layout, readout correspondence,
ordered measurement effects and declared gate/depth/resource changes. The example
contains an actual native qualified physical swap followed by an identity pass.
It is separate from the current editor draft and saved workspace.

Select source operation pins a span in the original source. Navigating subsequent
passes leaves that selection unchanged. Each representation retains its own
source spans; cross-pass operation correspondence is unavailable. The text field
normalises line endings for display and converts caret positions accordingly;
source identities and exported bytes retain the original CRLF/LF. Missing pass
artifacts remain explicit and make the trace incomplete. Unsupported versions,
duplicate fields, altered source/IR digests and inconsistent metadata refuse
without replacing the prior admitted trace or writing the saved archive. A late
import result for an edited draft or unmounted inspector is discarded.

The browser validates metadata identity and structure. It does not rerun the
native operator qualifier. The retained native record digest uses the original
native codec; the new envelope and complete IR snapshots use the typed workspace
codec. These digests bind content and do not attest that an untrusted producer
performed its declared numerical qualification.

Create a trace through the original native compiler:

```python
from pathlib import Path
from scpn_quantum_control.studio.compiler_trace import build_compiler_trace

source = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[1];\nh q[0];\n'
trace = build_compiler_trace(source, optimisation_level=2)
Path("compiler-trace.json").write_text(trace.to_json(), encoding="utf-8")
```

The existing executive `compile` source request also accepts
`{"program_source": source, "compiler_trace": true, "optimisation_level": 2}`.
The level is an exact integer from zero to three and requires trace mode. The
trace is at `result.outputs.compiler_trace`; import that envelope, rather than
the surrounding CLI execution plan. The generated reproduction script exports
the bare trace and checks both original source and complete trace identities.
Changing the compiler version or settings may correctly fail that identity check.

Trace mode uses the original bounded static-unitary lowering contract. Reset,
conditional gates and nonterminal measurement are explicitly refused; their
effects are never discarded to produce a successful trace. The original source
editor continues to support its own broader effectful source subset. The actual
aggregate basis-lowering pass is recorded; unobserved internal SDK pass stages
are not invented.

The exact backend snapshot retains Qiskit version, settings, reference backend
and little-endian basis convention. Its target is no physical device. Export
admitted trace downloads the original admitted UTF-8 text unchanged, including
the full backend snapshot. **Emitted — not executed** applies to the entire
trace; an included MLIR artifact remains textual interchange output. Import,
inspection and export execute no emitted gates and submit no provider job.

Imports are bounded to 16 MiB of UTF-8, one through 32 pass slots, a source-bearing
first pass, eight qubits, 64 classical bits and 4,096 operations per representation.
Each source has a 1 MiB UTF-8 ceiling. Declared complex128 payloads are
`16 * 2**n` statevector bytes and `16 * 4**n` dense operator bytes, without
allocation; compiler scratch, allocator overhead and available host memory are
outside these declarations.

The genuine built UI/WASM acceptance journey exercises source compilation,
mapped native metadata, Unicode selection, exact trace download, missing
artifacts, refusal and recovery, while checking saved-state and network custody:

```bash
PYTHONPATH=src:oscillatools/src:. python tools/studio_browser_journey.py \
  --scenario compiler_trace_inspector --base-url http://127.0.0.1:4173/ \
  --output /tmp/compiler-trace-journey.json
```

Use a fresh output path and an owned preview with the actual shipped WASM. The
runner closes its browser; the preview server remains its owner's responsibility.

## Capability catalogue

Search by task and intersect the runtime and declared-backend filters. Each row
shows its local CLI entry, settings, evidence schemas and scope. The catalogue
identity binds the ordered projection to the manifest surface and source version.
An installed-source mismatch displays stale/unknown and disables its routes.
A backend in a manifest is a declaration, not proof that it is installed.

Two entries link to existing bounded browser instruments: **XY compile
recomputation** and **program-AD gradient replay**. A link is enabled only after
the corresponding WASM kernel loads and verifies its bounded committed input
through the existing replay owner. Each link opens a hash route and transfers keyboard focus to the actual
instrument. Kernel loading errors remain visible; reload after restoring the
bundle to retry. The instrument rechecks the result when run. Other entries
remain library-only with an explicit reason; no catalogue interaction submits
a provider job or executes arbitrary source.

The committed `docs/_generated/studio_manifest.json` remains the declaration
source. Regenerate with `python -m scpn_quantum_control.studio.federation` after
changing the projection; `--check` detects drift. The catalogue is an additive
architecture-map extension and does not replace the platform schema-A contract.

The Studio CI category runs the catalogue browser journey on the built bundle
and actual WASM, including keyboard opening, intersecting filters, a missing
kernel and recovery. Its browser-only dependency is hash-locked separately in
`requirements-ci-studio-browser.txt`. Against an owned loopback preview, use:

```bash
python tools/studio_browser_journey.py --scenario capability_catalogue \
  --base-url http://127.0.0.1:4173/ --output /tmp/catalogue-journey.json
```

The output path must be new. The runner records browser versions and observed
results, blocks requests outside the preview, and closes its browser contexts.
It connects to an existing preview; the process owner remains responsible for
stopping that preview. This verifies local instruments, not deployed availability
or scientific qualification.


## Calibration snapshots

**Devices & Operations → Calibration snapshots** shows the committed calibration
inspection record. **Open calibration inspection** admits the record only when its
canonical digest recomputes. The panel then shows:

- **Freshness policies.** Each experiment type's policy, the document and section
  that declare it, and its rules. No universal lifetime exists.
- **The selected snapshot.**
  - Its source, target, date, file and sha256.
  - Whether it is the current calibration of the target or superseded, and by
    which calibration set.
  - The plans that name it.
  - Every qubit readout error and coupler CZ fidelity. A reading the snapshot does
    not report shows as *unknown*.
- **Changes from the previous snapshot.** Each element that changed, appeared,
  disappeared, became unknown or became known, with both values.
- **Plans and their calibration.** Each plan's block date, the calibration set it
  names and the source verdict. A blocked plan lists every reason and keeps the
  set it named.
- **Calibration reference check.** Paste the calibration file sha256 that a
  dossier or profile binds.
  - A superseded snapshot or an unknown digest is reported as blocking the
    dossiers bound to it.
  - No other snapshot is substituted.

The record comes from `tools/studio_calibration_inspection.py` (see the hardware
guide). The panel submits nothing and compiles nothing. The
`calibration_snapshot_diff` browser journey compares the built panel with an
independent build of the record:

```bash
python tools/studio_browser_journey.py --scenario calibration_snapshot_diff \
  --base-url http://127.0.0.1:4173/ --output /tmp/calibration-journey.json
```

## Operator policy decisions

Open **Devices & Operations**, then **Open policy example**. The inspector
displays the native core's dated decision, all requested and effective values,
winning origins, original policy/environment identities, rejected substitutions
and refusal reasons. It reads a `studio.operator-policy-decision.v1` source
export. A passing historical decision grants no execution authority: HAL checks
the current policy and estimate again at submission time.

The inspector exposes shot, declared concurrency, declared time-limit and cost
ceilings, exact backend/target/region bindings and policy validity dates. Price
amounts use decimal strings in the policy currency. An unknown amount stays
unknown and refuses a configured cost ceiling. The estimate retains its source,
observation time, expiry and complete-request SHA-256; it does not claim actual
charges or the account balance. Concurrency and time limits bound the declared
plan; they do not measure elapsed execution or enforce an account-wide quota.

Import preserves the previously admitted record when validation fails. Export
downloads the exact admitted source text, including integers above JavaScript's
safe-number range. Inspection and export make no provider calls or workspace
storage writes. The committed example uses synthetic conformance inputs.

Generate or check that offline example without submitting anything:

```bash
python tools/export_operator_policy_decisions.py --case unknown_price --output /path/to/new-decision.json
python tools/export_operator_policy_decisions.py --check --output data/studio/operator_policy_decisions.json
```

The output directory must already exist; generation refuses to overwrite a
file. For real source inputs, use `operator_request_from_settings` and
`assess_workspace_operator_policy` from `scpn_quantum_control.studio.workspace`.
The bridge preserves the original `ResolvedSettings` record and requires an
explicit backend, device, region, shots, concurrency, time limit and unattended
flag. The settings policy reference must bind the exact configured operator
policy using schema `operator_policy.v1` and its typed canonical body digest.
Imported settings cannot install that policy or substitute a source workload.

The shared browser runner's `operator_policy_decisions` scenario exercises
eight native verdicts through the actual inspector, exact export, malformed
import retention, network/storage observations and the original WASM recompute:

```bash
python tools/studio_browser_journey.py --scenario operator_policy_decisions \
  --base-url http://127.0.0.1:4173/ --output /path/to/policy-journey.json
```

## Operator review dossiers

Devices & Operations includes an **Operator review dossier** inspector. Import
a native `studio.operator-review-export.v1` export to inspect the original
execute plan, backend profile, exact compiled payload digest and byte count,
target, shots, requested/effective settings, policy verdict, dated estimate,
calibration reference and exclusive expiry. Integer settings retain their exact
precision. Unknown calibration or price stays explicitly unknown.

The native `ExecuteActionHandler.prepare_review` method takes the original
`ExecutiveRequest`, `BackendProfile`, `QuantumWorkload`, compiled bytes,
`ResolvedSettings`, `OperatorPolicyDecision`, calibration metadata or `None`,
and explicit UTC-second creation and expiry. It reuses the original execute
plan and no-submit projection, validates their source couplings and seals an
immutable `OperatorReviewDossier`. Payload bytes must match the original plan
digest; provider, target and shots must match the original policy request and
workload. Expiry cannot extend supplied policy, price or calibration validity.
When the native profile declares `max_shots`, the dossier retains that exact
positive integer and binds it into the profile and execution identities.
Hashes bind supplied metadata; they do not authenticate a provider, certify a
compilation or establish physical calibration accuracy.

`dossier.export_bundle()` retains the original inner dossier text and its
native generated Python verifier. The browser checks exact versions, source
identities and references and downloads those original bytes. It neither
generates executable code nor reassesses provider policy. A refused import
preserves the last admitted source and its exports. Editing a draft immediately
disables human review until that draft is admitted.

**Approve human review** and **Deny human review** create a separate in-memory
human record referencing the original dossier and execution identity. The
native equivalent is `dossier.record_review(choice, reviewer_ref=...,
recorded_at=...)`. Review grants no provider submission authority. Changing
payload, provider, target, shots, source plan/workload/profile, semantic settings
or their provenance, dated policy/price, calibration or expiry invalidates the
prior record. A display-only theme, notation, rounding or layout change
preserves execution identity and the original human source reference.

For a matching execution identity, pending, approved, denied, expired,
source-refused and future states remain distinct. Approval is unavailable
before source creation, after exclusive expiry or for a refused source verdict.
Review records require a calendar-valid UTC time in the original seconds format;
records predating their source cannot substantiate approval. The browser refuses
a non-finite current clock, and the native API rejects malformed UTC input.
Studio checks eligibility when you click **Approve human review** and
again when the review hash finishes. **Deny human review** is available
from source creation, including when policy refuses the source or it has
expired. The source eligibility and policy remain visible separately from
the decision. A denial that crosses expiry while hashing still counts.

Clicking **Deny human review** immediately withdraws the previous receipt
from the view and disables its export. Choices are processed in click order.
The action messages report whether each choice was recorded, superseded
or could not be recorded. A failed denial leaves the earlier approval
withdrawn. Inspect the source and make a new choice to record a decision.
Editing or inspecting a draft while a decision is being processed cancels
that decision. Keep this view open until the outcome appears.

**Export human review** downloads the latest available receipt and its
original reviewed export. It is a historical record, even if the source
has since expired. Leaving the view discards its in-memory review.
These controls make no provider calls or browser storage writes and expose no
credential input.

The synthetic exporter provides reproducible offline examples:

```bash
python tools/export_operator_review_dossiers.py --output /path/to/new-review.json
python tools/export_operator_review_dossiers.py --check --output data/studio/operator_review_dossier.json
```

The destination directory must exist; generation refuses an overwrite. The
default example is frozen at `2026-10-04T00:00:00Z`; its source dates stay visible
after it expires. `--as-of` supplies exact UTC seconds for a fresh synthetic
conformance input. It does not query live pricing, accounts or calibration.
The inner dossier and compiled payload are each bounded to one MiB; the browser
accepts at most eight MiB of expanded UTF-8 export text.

**Export native verifier** downloads `verify_operator_review.py`. Running it
prints the original dossier. Supplying `--payload /path/to/compiled.bin` also
checks the exact original byte count and SHA-256, refusing missing, changed,
empty or oversized files. Both modes remain offline and never submit a job.
Its copyright lines name the year in which the dossier was created, so the same
dossier always gives the same script.
This verifier is distinct from the legacy provider submission script scaffold.

The shared real-browser scenario exercises native input changes, immutable
downloads, refused drafts, actual wall-clock expiry, storage/network custody and
the existing built WASM recompute:

```bash
python tools/studio_browser_journey.py --scenario operator_review_dossiers \
  --base-url http://127.0.0.1:4173/ --output /path/to/review-journey.json
```

## Existing provider job observations

Open **Devices & Operations → Existing provider job** and paste a native
`studio.provider-observation.v1` export into **Provider observation JSON**.
**Import existing job observation** admits its original attempt UUID, provider
handle, target, requested shots, QPY payload digest and ordered evidence history.
**Open recorded local sampler job** loads a captured local Aer simulation with
16 deterministic samples, including a later incomplete observation.

The view displays **Local state** and **Provider state** separately. An absent
provider status remains unknown. `submission_unknown` requires explicit native
reconciliation of an existing handle; refresh never retries submission.
`cancellation_requested` records intent. Original completed counts can follow
that intent, while both observations remain in the history. A later partial or
raw SDK observation retains the original completed result and request identity.
Billing remains unknown; content digests do not authenticate a provider or prove
a debit. The original journal does not record event timestamps.

Use the existing durable journal and attempt UUID to export a snapshot without
opening a provider session:

```bash
PYTHONPATH=src:oscillatools/src:. python tools/export_provider_observations.py \
  --journal /path/to/existing-journal \
  --attempt-id 00000000-0000-4000-8000-000000000001 \
  --output /path/to/new-observation.json
```

Supply the actual original attempt UUID. The command refuses an absent journal,
an unknown identity or an existing output file. Each refresh export uses a new
output path. The native API is
`scpn_quantum_control.studio.provider_observations.export_provider_observation(journal, attempt_id)`.
It preserves the original payload bytes as base64, raw SDK result text, partial
results and all existing event sequences. The four MiB UTF-8 export ceiling is
a product bound; larger original evidence remains intact in SQLite.

To obtain a newer provider observation, explicitly use the original configured
`AsyncHardwareRunner.recover_job` with the existing journal, attempt UUID and,
for an uncertain dispatch, the owner-identified existing provider handle.
Recovery verifies the original target, shots and native request before binding
the handle. `observe_job_async` records native status;
`wait_for_job_async` retrieves results with its explicit timeout. These existing
retrieval APIs never submit a replacement job. Export the updated journal, paste
the new snapshot and choose **Refresh existing job observation**.

Refresh requires the same immutable request and provider identity and a complete
prefix of the prior history. Stale snapshots and rewritten history refuse while
preserving the prior admitted evidence. **Export admitted job observation**
downloads the exact admitted native JSON, including after a refused draft.
Import, refresh and download leave saved workspace state unchanged.

The shared browser runner exposes this journey against an owned built preview
containing the original WASM artifacts:

```bash
PYTHONPATH=src:oscillatools/src:. python tools/studio_browser_journey.py \
  --scenario provider_observation_journal --base-url http://127.0.0.1:4173/ \
  --output /path/to/new-provider-observation-journey.json
```

## Settings and policy provenance

The workspace inspector shows the original requested and effective values,
their winning source layer, and the policy and environment references. It
reads the admitted archive without changing its settings or granting permission
to execute them. Exact integers remain exact in the table and in portable JSON.
Embedded `WorkspacePanel` consumers supply the original trusted raw-codec
registry for their policy and environment sources. Unknown producers refuse
archive admission; imported settings cannot install a verifier or policy.

Use `scpn_quantum_control.studio.workspace.resolve_settings` to resolve trusted
defaults, project, experiment and run layers, in that order. Supply an immutable
`SettingsPolicy`, the current environment reference and an existing HAL profile.
Every layer is validated, including a forbidden value later overwritten by a
valid run value. Shot, memory, qubit, concurrency and time-limit requests must have an explicit policy
ceiling; a request above the ceiling refuses and identifies its policy. Device
choices and the declared HAL route cannot be replaced by an imported request.
Resolution reads declarations and never submits a provider job.

`unattended` requires a literal boolean. `region` must match the governing HAL
profile; explicit `None` represents a non-geographic local route or an unknown
cloud region. A cloud operator decision refuses an unknown region. These
operational fields also contribute to `settings_plan_digest`.

`settings_plan_digest` identifies the settings contribution to a numerical
plan. Changes to precision, seed, shots, numeric parameters or units change this
identity. Theme, notation, plot rounding and layout do not; they still change the
full `ResolvedSettings.digest`, which also preserves provenance. Units are
labels of the admitted source values; no conversion is inferred.

```python
from scpn_quantum_control.studio.workspace import (
    confirm_settings_reset, export_settings, import_settings,
    preview_settings_reset, resolve_settings, settings_plan_digest,
)

# policy, environment_ref and profile come from the trusted application.
current = resolve_settings(
    defaults, project_values, experiment_values, run_values,
    policy=policy, environment_ref=environment_ref, profile=profile,
)
numerical_settings_hash = settings_plan_digest(current)
portable_text = export_settings(current)
imported_values = import_settings(portable_text)
candidate = resolve_settings(
    defaults, imported_values, {}, {},
    policy=policy, environment_ref=environment_ref, profile=profile,
)
reset = preview_settings_reset(
    current, defaults,
    policy=policy, environment_ref=environment_ref, profile=profile,
)
# Inspect reset.candidate first; confirmation checks the current full identity.
replacement = confirm_settings_reset(current, reset)
```

Portable `quantum_workspace_settings.v1` JSON contains supported requested
values only, with a 65,536-byte UTF-8 limit. Credentials, policy and environment
authority cannot be imported. Malformed Unicode, duplicate keys and future
versions refuse before returning values; unsupported versions require an
explicit supported migration. Import and reset preview do not alter saved state.
Imported values require a fresh resolution against the current policy. Confirming
a reset after the current record changed refuses; inspect a new preview instead.
The caller applies an accepted replacement explicitly through its normal saved
state transaction.

## Immutable workspace contracts

### Shared contract conformance

The shared fixture registry binds workspace documents, typed canonical bytes
and lossless transport to their real Python and TypeScript consumers. The
supported program-source corpus also runs through native Python, native Rust
and the TypeScript binding to the compiled Rust WASM module. These checks retain
the existing independent byte, digest, measurement-order, parameter and refusal
oracles; a source plan still means emitted source rather than executed hardware.

From the repository root, use the existing locked environment:

```bash
PYTHONPATH=src:oscillatools/src:. python -m tools.studio_contract_quality_gates
PYTHONPATH=src:oscillatools/src:. python -m tools.studio_contract_quality_gates --run
```

The first command validates the declared fixture, source, native-documentation
and dedicated-test owners plus their required CI aggregation. The second runs
all five actual consumers. It requires the already installed browser dependency
lock and compiled Studio WASM kernel; an unavailable runtime fails visibly.
Each consumer has a 120-second limit and failures stop the command immediately.
No retry or optional substitute can produce a passing conformance result.

`tools.ci_workflow_inventory.load_contract_cohorts` exposes the checked local
registry; `validate_contract_workflow` verifies the executable Studio owner,
mandatory conformance step and existing aggregate failure predicate. The Studio
workflow owns runtime parity. Native Python jobs run portable ownership and
refusal tests; the Studio category supplies Node, native Rust and WASM for the
runtime integration tests. Removing a required language, test argument, source
owner or aggregate dependency is a failure, as are conditional or error-tolerant
qualification steps. Original saved documents and corpus files remain unchanged
when a malformed input or deliberately damaged oracle is refused.

The Python `scpn_quantum_control.studio.workspace` API and the browser's
`src/shared/contracts/index.ts` export the same five metadata contracts:

| Schema | Record |
| --- | --- |
| `quantum_workspace.v1` | Project UUID, revision and artefact references, draft and UTC timestamps |
| `experiment_revision.v1` | Parent identities, problem/program inputs, typed parameters and resolved settings |
| `parameter_spec.v1` | Parameter dtype, shape, unit, domain, provenance and dependencies |
| `resolved_settings.v1` | Requested/effective values, origins and original policy/environment references |
| `local_run_record.v1` | Local run/attempt UUIDs, revision/plan identities, ordered events and outputs |

Parsers reject unknown schemas and fields, malformed references and unsupported
numeric values. The `extensions` object preserves optional metadata without
normalisation. Python records take recursively immutable snapshots; browser
records are deeply frozen. Exports return fresh containers. Parsing proves a
single document's structure. Call `admit_workspace` / `admitWorkspace` separately
with complete document, source, parameter-specification and unit indexes before
persisting an imported project.

```python
from scpn_quantum_control.studio.workspace import (
    admit_workspace, parse_workspace_manifest, read_json, write_json,
)

workspace = parse_workspace_manifest({
    "schema": "quantum_workspace.v1",
    "body": {
        "project_id": "10000000-0000-4000-8000-000000000001",
        "revision_refs": [], "draft_ref": None, "artefact_refs": [],
        "created_at": "2026-09-29T00:00:00Z",
        "updated_at": "2026-09-29T00:00:00Z",
    },
    "extensions": {"title": "Local experiment"},
})
wire_text = write_json(workspace.to_dict())
restored = parse_workspace_manifest(read_json(wire_text))
receipt = admit_workspace(restored, {}, {}, {}, {}, {})
```

Within the browser source, import through the shared public entry:

```typescript
import {
  admitWorkspace, documentToWire, parseWorkspaceManifest, readJson, writeJson,
} from "./shared/contracts";

const parsed = parseWorkspaceManifest(readJson(wireText));
if (!parsed.ok) throw new Error(`${parsed.path}: ${parsed.message}`);
const receipt = await admitWorkspace(
  parsed.value, new Map(), new Map(), new Map(), new Map(), new Map(),
);
if (!receipt.ok) throw new Error(receipt.message);
const exportedText = writeJson(documentToWire(parsed.value));
```

The empty indexes above apply to an empty workspace only. Imported nonempty
projects require their actual referenced documents and original producer bytes.
A revision must reference each parameter specification's digest in `input_refs`;
the external key index alone cannot change the revision's unit, domain or dtype.
Admission checks indexed identities, project ownership, parent and parameter
dependency graphs, typed values and exact unit labels. It does not convert units.
Policy, environment, problem, program and plan references retain their roles.

Workspace references always resolve through the validated document index; a raw
verifier cannot substitute for workspace document validation. Raw evidence uses
an explicit schema-to-verifier registry supplied by trusted
application code. Each offline verifier checks its original bytes and returns
its original schema, kind and digest. Unknown producers have no fallback. Imported
data cannot install a verifier, fetch a URL, execute source or launch a worker.
The receipt binds the exact root digest, including its extensions and reference
lists, as well as the verified document/source identities. It does not certify
scientific validation or execution success.

### Portable numeric identity

Use `read_json` / `readJson` and `write_json` / `writeJson` for workspace text.
Plain browser `JSON.parse` loses large integer precision and the distinction
between integer and floating-point tokens. Python integers correspond to browser
`bigint`; Python binary64 floats correspond to browser `number`. Lexical `-0`
is a negative-zero float in both readers. Writers retain float markers and
negative zero. Schema-defined safe integer fields such as shapes and event
sequences normalise to integers; opaque extension values retain their types.

The canonical digest is SHA-256 over the schema, LF and compact UTF-8 tagged
JSON of the **whole document envelope**, including extensions. Integers use
`["integer", "decimal"]`, floats use `["float64", "big-endian IEEE hex"]`, arrays
use `["array", [...]]`, and objects use `["object", [[key, value], ...]]` with
UTF-8 byte-sorted keys. Null, booleans and scalar strings retain their JSON form.
User arrays resembling a tag cannot impersonate a scalar. Strings preserve their
original Unicode spelling; invalid surrogate sequences, nonfinite floats,
ancestor cycles and unsupported objects refuse. Browser object accessors and
custom array prototypes refuse before their methods can influence serialization.

Both implementations allow at most 64 nested containers, 4,096 decimal digits
per integer scalar and 128 MiB of expanded JSON text. Archive admission remains
a separate boundary. Required text fields use the explicit Unicode White_Space
set, so language-specific trimming does not change acceptance. Timestamps require
ASCII UTC components and at most nine fractional second digits. Shape products
must fit a nonnegative safe integer; a zero dimension represents an empty tensor.
Typed elements support `float64`, `int64` and `uint64`, with exact finite or
bounded/enumerated domain checks.

The Studio CI category owns strict Python/TypeScript checks, native API docs,
the shared byte/transport/structural corpus and exact new-owner coverage gates.
These metadata APIs add no numerical kernel, backend or hardware support claim.
Existing Rust/PyO3, Julia and WASM numerical owners keep their original evidence
and codecs. Workspace persistence UI and worker lifecycle integration are
separate from these library contracts.


## Atlas snapshot contract

An Atlas snapshot (`quantum_atlas_snapshot.v1`) describes what the repository
holds and how its parts connect, as one deterministic graph of a single
commit. `scpn_quantum_control.atlas` validates such a document. The browser
counterpart in `studio-web/src/shared/contracts/atlas.ts` applies the same
rules and computes the same digest.

The contract does not extract a snapshot from the source tree, and it answers
no query. It only decides whether a given document is a valid snapshot and
returns it in canonical form.

### Nodes and identity

A node is one of twelve kinds. Each kind belongs to one identity class:

| Identity class | Kinds | Identity |
|---|---|---|
| Definition | `definition`, `parameter`, `program`, `backend`, `claim`, `test`, `documentation`, `capability` | `kind:owner/qualified_name` |
| Revision | `revision`, `artefact` | `kind:sha256:<digest>`, equal to the node's content digest |
| Instance | `instance`, `run` | `kind:<project UUID>/<UUID>` |

Every node also carries:
- its label and source reference;
- its content digest, validity domain and observation time. Each of these may
  be null, but only with a stated reason in `null_reasons`;
- its access class (`public` or `private`) and its freshness (`current`,
  `stale` or `incomplete`);
- the digests of its evidence.

When an object is deleted, it leaves a tombstone. The tombstone keeps the exact
former ID and kind; no live node may take that ID again, and no edge may point
to it.

### Edges

There are sixteen canonical edge kinds, all of relation version
`atlas_relation.v1`:
- `implements`, `consumes`, `produces` and `derives_from`;
- `constrained_by`, `lowers_to`, `supports` and `requires`;
- `verified_by`, `benchmarked_against`, `calibrated_by` and `supersedes`;
- `contradicts_under_assumptions`, `maps_to`, `contains` and `documents`.

Four earlier spellings are accepted as version-1 aliases and normalised. A bare
`contradicts` is refused.

| Accepted spelling | Stored as |
|---|---|
| `produced` | `produces` |
| `derived_from` | `derives_from` |
| `depends_on` | `requires` |
| `verifies` | `verified_by`, with source and target swapped |

An edge is admitted only when all of the following hold:
- Both endpoints are live nodes, and their kinds are allowed for the relation.
- `supports`, `verified_by` and `contradicts_under_assumptions` name their
  evidence. `supports` and `contradicts_under_assumptions` also state their
  assumptions.
- A `supports` edge is not derived from import adjacency. A shared import is
  never evidence that one object supports another.
- A contradiction joins two claims with the same estimand and units. Claims
  that differ in either are non-comparable, not contradictory.
- `maps_to` states its units and semantics. A mapping is not an equivalence.
- An edge that touches a private node is itself private.

### Access and digest

A public snapshot contains no private node and no private edge. The public
projection of a private snapshot removes private nodes and every edge that is
private or touches one. It leaves no count or placeholder behind that would
reveal what was removed.

The snapshot digest is the SHA-256 of the canonical document under the
`quantum_atlas_snapshot.v1` domain. Two conditions make the order of the input
irrelevant to the digest:
- nodes are sorted by ID, and edges by source, kind, target and evidence;
- aliases are normalised before hashing.

Python and TypeScript produce identical digests.

```python
from scpn_quantum_control.atlas import (
    AtlasContractError,
    atlas_snapshot_digest,
    parse_atlas_snapshot,
    project_public,
)

try:
    snapshot = parse_atlas_snapshot(document)
except AtlasContractError as refusal:
    print(refusal.code, refusal.path)  # for example: dangling_endpoint $.edges[0].target
else:
    print(atlas_snapshot_digest(project_public(snapshot)))
```

```ts
import { atlasSnapshotDigest, parseAtlasSnapshot, projectAtlasPublic } from "./shared/contracts";

const parsed = parseAtlasSnapshot(document);
if (parsed.ok) console.log(await atlasSnapshotDigest(projectAtlasPublic(parsed.value)));
else console.log(parsed.code, parsed.path);
```

A refusal leaves the caller's document unchanged. Its code is stable, and both
languages report the same code and JSON path for the same document. The shared
cases live in `tests/data/atlas/contracts.json`:
- `tests/test_atlas_contracts.py` runs them in Python;
- `studio-web/src/shared/contracts/atlas.test.ts` runs them in TypeScript.

### Snapshot extraction

`scpn_quantum_control.atlas.extractors` builds a validated snapshot from a closed
list of committed artefacts. It reads bytes only: it never imports or runs what
an artefact describes, and it loads no numerical or quantum runtime.

| Input | Adapter | What it contributes |
|---|---|---|
| `data/differentiable_phase_qnode/differentiable_architecture_map_20260627.json` (required) | `architecture_map` | Each layer becomes a capability. Its implementation files `implements` it, its test files are `contains`-ed by it, and its documentation files `documents` it. |
| `data/differentiable_phase_qnode/claim_ledger.json` | `claim_ledger` | Each claim becomes a claim node. It `derives_from` its implementation files, and its documentation `documents` it. |
| `data/hardware_result_packs/manifest.json` | `hardware_result_packs` | Each pack becomes a content-addressed artefact that `derives_from` each of its raw-count, summary and analysis files, by their recorded digests. No support edge is derived from it. |
| `data/studio/evidence_lineage_20261123.json` | `evidence_lineage` | A claim `derives_from` each evidence file its identifier resolves to exactly once. An ambiguous or missing identifier becomes an exclusion. Each replication analysis becomes an artefact whose label states its decision. |

Provenance follows the inputs:
- Every input is an artefact bound to its content digest.
- Every derived node lists that digest as its evidence, and every derived edge names it.
- Changing an input changes the provenance of everything it declared. Changing a
  named file changes that node's own digest.

Some names cannot become nodes. These are recorded as scoped exclusions, never as
invented nodes or edges:
- a file an input names that the revision does not hold;
- a file type with no node kind;
- a surface or evidence identifier that no admitted input resolves;
- an optional input that is absent.

A malformed input, or an absent required input, refuses the whole extraction.

```python
from pathlib import Path

from scpn_quantum_control.atlas.extractors import directory_reader, extract_atlas_snapshot

first = extract_atlas_snapshot(directory_reader(Path(".")), source_commit)
later = extract_atlas_snapshot(
    directory_reader(Path(".")),
    next_commit,
    previous=first.snapshot,
    removed_at="2026-11-22T00:00:00Z",
    reuse=first.fragments,
)
```

`source_commit` is the full commit whose files the reader serves.

Against a previous snapshot, every node that is no longer extracted becomes a
tombstone, and earlier tombstones carry forward. A fragment of an earlier run is
reused only when its input and every file it read are byte-identical. The reused
result therefore equals a full rebuild.

### Bounded queries

`run_atlas_query(snapshot, AtlasQuery(...), access="public")` answers one page
of a bounded, deterministic query:

| Shape | When | Answer |
|---|---|---|
| Lookup | no `start` | Nodes whose ID or label contains the lower-cased `text`, filtered by `kinds` and `statuses`, ordered by ID |
| Neighbourhood | `start` | Nodes within `depth` hops along `edge_kinds`, outgoing, incoming or both, ordered by distance and then ID |
| Path | `start` and `target` | Every shortest directed path within `depth` hops, in lexicographic order |

Access is filtered first. A public query runs on the public projection, so
private material changes no answer, total or omitted count. An unknown ID is
refused in the same words whether it is private or absent.

Every result carries:
- the snapshot digest, the access scope and the normalised query;
- an explanation of what it was computed from;
- its `total` and `omitted` counts.

A truncated page says how many items, and how many edges beyond the
2,000-edge limit, it left out.

A cursor binds the snapshot, the query, the access scope and the last item
returned, and it is refused anywhere else. Pages never repeat or skip an item.
The limits:
- depth is 1 to 6 (1 by default);
- a page holds at most 500 items;
- a snapshot may hold at most 10,000 nodes and 100,000 edges.

An unknown relation, kind or status is refused, and so is an oversized
traversal or an absent snapshot.

`run_prebuilt_query` answers the Atlas design's questions where the current
snapshot can:
- `dependents_of`: what derives from, consumes or requires a node;
- `capabilities_without_tests`;
- `capabilities_without_documentation`.

The other questions in `PREBUILT_QUERIES` are refused with the input they still
need. A shortest graph path is a navigation path, not a scientific proof.

### The Atlas view

The Studio's **Atlas** stage opens the snapshot committed with the build
(`data/studio/atlas_snapshot_20261122.json`).
`python tools/studio_atlas_snapshot.py --write --source-commit <commit>` writes
it, and `--check` keeps it current with the source tree.
- The snapshot is extracted from the working tree. `--source-commit` names the
  commit that tree is based on, so a snapshot written for a change records the
  change's parent; the view reads "source tree based on commit …".
- The browser accepts a snapshot pin only after three checks: it parses it with
  the shared contract, recomputes its digest and compares that with the recorded
  one.
- A committed pin that fails a check shows an *unverifiable* notice instead of
  the graph.

**Open a snapshot pin** opens another pin from a file, for example one that
`--print` wrote for another commit. The same three checks apply, and a refused
pin leaves the open snapshot in place.

Where the work runs depends on the pin's size:

| Pin | Admission and queries | Cancel |
|---|---|---|
| Up to 400,000 characters or bytes | the main thread | not offered; the work is short |
| Larger | a worker | **Cancel** stops the worker |

After a cancel, the previous answer stays on screen, and the next query admits
the pin again in a new worker. Leaving the stage stops the worker.

The bound comes from measurements on the slowest reference host (Intel Xeon
E5-2640). The canonical digest dominates the cost:
- admitting the 309 kB committed pin took 74 ms;
- admitting a 1.16 MB pin took 697 ms;
- admitting a pin of 10,000 nodes and 30,000 relations took 4.7 s.

Each snapshot's digest is computed once and reused by every later query. Layout
takes under a millisecond for 500 nodes, so it stays on the main thread.

Four lenses are deep-linkable instruments:

| Lens | Node kinds |
|---|---|
| Architecture (`#/atlas/architecture`, the default) | capabilities, definitions, tests and documentation |
| Claims (`#/atlas/claims`) | claims, the definitions they derive from, and their documentation |
| Evidence (`#/atlas/evidence`) | content-addressed artefacts |
| Workspace (`#/atlas/workspace`) | your workspace's experiment revisions, programs, parameters and runs (see [Atlas selection and Studio drafts](#atlas-selection-and-studio-drafts)) |

The context carries the snapshot and the filter, for example
`#/atlas/claims?snapshot=<digest>&filter=q%3Dkuramoto%26hops%3D2`.
- `snapshot` must name the open snapshot. Any other is refused with an
  *unverifiable* notice; opening its pin shows it.
- `filter` restores the search (`q`), the focused node (`focus`), the selected
  public node (`sel`) and the hop bound (`hops`, 1 to 6). The view refuses, with the reason, an unknown,
  repeated or empty field or an out-of-range hop count, and opens without the
  filter.
- **Link to this view** links the current lens, snapshot and filter. A search
  longer than the 256-character context bound cannot be linked.

One query answer drives the whole stage. Its parts:
- the **graph**: columns by hop distance from the focused node, or by kind for a
  lens lookup;
- the **node table**, the **relation table** and the **inspector**;
- a **legend** of node kinds and **breadcrumbs** of recent selections.

The tables show 100 rows per page, so the page stays light. Selecting a node or
a relation opens its page, and a new answer opens on the page of the selection.

**Zoom out** and **Zoom in** change what the graph draws, not its scale:

| Detail | The graph shows |
|---|---|
| Kinds | one group per node kind with its count; relations counted between kinds, also listed as text |
| Nodes | one labelled node per answer node |
| Details | nodes with their kind and status, and relations with their kind |

A page of more than 150 nodes opens at *kinds*; a smaller one at *nodes*. The
counts cover the page shown, not the omitted items. Another opened pin starts at
this automatic choice again. Zooming in on a page of more than 150 nodes draws
every node, which takes noticeably longer on a slow host.

Selecting a node or a relation in any of them selects it in all of them. Search
narrows by ID or label. *Show its neighbourhood* (or Enter) focuses a node
within the chosen number of hops; Escape returns to the lens.

On a graph node:
- the arrow keys right and left follow outgoing and incoming relations;
- the arrow keys down and up step through the table order.

At most 500 nodes and 2,000 relations are shown at once. The summary states how
many more the answer holds, and a snapshot above the query ceilings is refused
with its reason. *Pin its position* moves a node in the layout only; layout
never changes the snapshot or its digest.

The browser answers queries with the same rules as Python. A shared corpus of
query cases (`tests/data/atlas/queries.json`) proves both languages return the
same answers, digests, cursors and refusals.

The browser journey `atlas_graph_navigation`
(`python tools/studio_browser_journey.py --scenario atlas_graph_navigation --base-url <owned preview> --output <file>`)
checks the stage in Chromium:
- the shared selection, keyboard movement, a deep link after reload, the zoom
  levels and accessibility at desktop and mobile width;
- every Atlas control inside the viewport at 200 % zoom;
- a 10,000-node, 20,000-relation pin whose admission in a worker is cancelled
  and its worker closed, then the same pin admitted and queried in a worker;
- that no main-thread task reaches 250 ms while that pin is open;
- that leaving the stage stops the worker.

### Evidence lineage

Selecting a claim, a hardware result pack or a replication analysis in the Atlas
opens its **evidence lineage** in the inspector. The lineage is committed with
the build (`data/studio/evidence_lineage_20261123.json`).
`python tools/studio_evidence_lineage.py --write` writes it from its source
owners, and `--check` keeps it current. Every status is its owner's, shown
verbatim; none is merged, raised or relabelled.

| Record | What it shows |
|---|---|
| Claim | The ledger `promotion_status` and the schema-B bundle of `scpn_quantum_control.studio.evidence_bundle`, with its claim status, admission, evidence kind, substrate and freshness. It also shows the reference-validation certificate or why there is none, and each declared evidence identifier: *resolved* to one committed file with its sha256, *ambiguous* with every candidate, or *missing custody*. |
| Hardware result pack | The manifest `status` beside the bundle's claim status (`refuted`, with counted statistical evidence, for the pack promoted as a negative result), the scope and non-claims, the provider jobs, and each raw-count, summary and analysis file with its recorded digest and the custody of the committed file. |
| Replication analysis | Its decision field verbatim, for example `negative_sign_replicates = false`, with the analysis file and its sha256. The Atlas search finds it by that text. |

A claim whose bundle says `reference-validated` without a committed certificate
is refused when the lineage is admitted, so no view can show it as validated.
**Verify lineage record** recomputes the record's canonical digest
(`scpn_qc_studio_evidence_lineage_record_v1`) in the browser. It proves the
record shown is the record the builder wrote, and nothing about the science. A
verdict that arrives after the selection changed is discarded. The lineage
belongs to the committed snapshot; another opened pin shows none.

The journey `atlas_evidence_lineage` checks this in Chromium:
- an unvalidated claim keeps its statuses;
- its record verifies, and its exact hashes and missing custody are shown;
- the negative pack shows its manifest status beside its bundle's `falsified` kind and
  `refuted` claim status;
- the failed replication is found by search;
- the panel passes the accessibility audit at desktop and mobile width.

### Atlas selection and Studio drafts

The Atlas and the Studio stages share one selection per workbench. It records
the object's identity, not the view that shows it: the snapshot it was selected
in, the Atlas node identifier, the content digest, and which view selected it
(Atlas, parameters or sources), with a change count.

**Your workspace in the Atlas.**
- When a workspace is open, the Atlas overlays it on the committed snapshot as
  private objects:
  - each experiment revision (`revision:sha256:<hash>`);
  - each parameter specification (`parameter:workspace.<project>/<key>`);
  - each program a revision names (`program:workspace.<project>/<digest>`);
  - each local run (`run:<run id>/<attempt id>`).
- A revision `derives_from` its parents, a program `consumes` the revisions that
  name it and the parameters they bind, and a run `consumes` its revision.
- An object that cannot take an Atlas identifier is listed as an exclusion with
  its reason.
- The overlay is private, is built in your browser, and is never stored or sent.
- Objects of a workspace you replaced become tombstones, dated by the new
  workspace's update time.
- `scpn_quantum_control.atlas.extractors.workspace` builds the same overlay in
  Python. `python tools/studio_atlas_workspace_overlay_cases.py --check` keeps
  the committed cases (`data/studio/atlas_workspace_overlay_cases.json`) current,
  and the browser reproduces every digest they record.

**Opening a draft.**
- Select a revision in the Workspace lens. The inspector asks the parameter
  editor's own admission whether it opens that revision.
- If the editor admits it, **Open as a new parameter draft** opens it in the
  Workspace stage. Saving appends a child revision and selects it; the revision
  you opened never changes.
- If the editor refuses it, the revision is shown read-only, with the editor's
  reason.
- Choosing a source in the explorer selects it too, and the Atlas follows. The
  inspector line **Selected object** shows the identity and links to the Atlas.
  A selection is announced once; a view never re-announces another view's
  selection.

**Shared links.** A link carries only public identifiers: the committed
snapshot's digest and, for a public node, `sel`. A selected workspace object
never enters a link, and the overlay's digest is never linked.

**When the selection is gone.** If the open snapshot no longer holds the
selected object, the Atlas says why:
- the snapshot's tombstone, with its removal time and reason;
- a changed content digest;
- or that the snapshot neither holds it nor records its removal.

The journey `atlas_studio_selection` checks this in Chromium. It opens the
Kuramoto sample, selects its revision, drafts from it, saves a child, and comes
back through the inspector to find the child beside its parent. Along the way it
checks that no URL carries a private identifier and audits the Atlas at desktop
and mobile width.

### Snapshot comparison

`scpn_quantum_control.atlas.diff_atlas_snapshots(before, after)` compares two
snapshots of the same access scope. Objects are matched by identifier.

**What counts as a change.** A node changed only when what it states changed:
its typed content hash (`quantum_atlas_node_content.v1`) covers every field
except `evidence_refs`, which move with any byte of the inputs that list them.
Each differing node is one of:
- *added*;
- *removed*;
- *tombstoned*: removed, and the later snapshot records its removal and the
  reason;
- *changed*, with the fields that differ.

**Categories.**

| Category | Node kinds |
|---|---|
| code | definitions, tests, programs |
| data | artefacts, revisions, runs, instances |
| contract | capabilities, claims, parameters |
| documentation | documentation |
| calibration | backends, and any node a `calibrated_by` relation targets |

Relations are compared too, as added, removed or changed.

**Potential impact.**
- Impact spreads from each changed, removed or tombstoned node along typed
  dependency relations only, from the dependency to what depends on it:
  - from target to source for `derives_from`, `consumes`, `requires`,
    `constrained_by`, `documents`, `contains`, `benchmarked_against` and
    `calibrated_by`;
  - from source to target for `implements`, `lowers_to`, `verified_by`,
    `supports` and `produces`.
- `supersedes`, `maps_to` and `contradicts_under_assumptions` carry no impact.
- Each impacted node keeps the shortest path that reaches it.
- The analysis is complete only when three things hold: neither extraction
  excluded anything, every node on a path is current, and every relation
  followed was observed (`extracted` or `measured`), not `declared`, `curated`
  or `import_adjacency`. Otherwise it lists why it is incomplete.
- It is potential impact, never an exhaustive proof.

**Saved views.** `resolve_saved_view(snapshot, ids)` resolves the nodes a saved
view names against a later snapshot. Each one is present, tombstoned (with its
reason and removal time) or absent.

**From the command line.**

```bash
git show <commit>:data/studio/atlas_snapshot_20261122.json > before.json
cp data/studio/atlas_snapshot_20261122.json after.json
python tools/studio_atlas_snapshot_diff.py --before before.json --after after.json --output diff.json
```

Each pin is admitted first: its schema, its contract and its recorded digest
must hold. The record (`scpn_qc_studio_atlas_snapshot_diff_v1`) holds:
- both snapshot digests and source commits;
- the classified changes, the impact paths and the completeness verdict;
- a canonical record digest (`scpn_qc_studio_atlas_snapshot_diff_record_v1`).

An existing output file is kept, never overwritten.

**In the Atlas.** **Open a snapshot comparison** admits such a record. The
browser recomputes the record digest and does not recompute the comparison. It
shows:
- the changed objects and relations;
- each impacted object with its path;
- the completeness verdict and its reasons;
- whether the later snapshot is the one open.

### Capability coverage and gaps

`scpn_quantum_control.atlas.capability_gap_report(root)` joins each capability
of the differentiable architecture map with the mappings the repository
declares, and with nothing else: filename similarity joins nothing.

- **Tests.** Each declared test surface must exist and define behaviour.
  - In Python a behaviour is a module-level `test_*` function or a method of a
    `Test*` class; in Rust a `#[test]`, `proptest!` or `fuzz_target!`. A file
    that only imports a module is not evidence. Other languages are not judged.
  - Its CI owner is the job whose pytest command names the file
    (`qualification_status_projection.explicit_test_cohort`):
    - *explicit* when one job names it;
    - *duplicate* when several do, a gap that shows every job;
    - *unknown* when none does, since a directory or sharded run may still run
      it.
- **Native documentation and UI.** Each declared documentation and UI surface
  must exist.
- **Four kinds of evidence stay apart.** None is ever combined into a score.
  - *Code coverage* is unmeasured unless a coverage.py JSON report is given. A
    module the report does not mention stays unknown, not zero.
  - *Capability support* is the layer's own readiness and blockers, verbatim.
  - *Scientific validation* is the ledger status of each claim whose
    implementation files the layer declares, verbatim, or unassessed.
  - *User-route availability* stays unknown until a layer declares UI surfaces.

Each gap names its exact owner: the capability, the file that declares the
surface, and the surface. What cannot be known is listed apart from the gaps.
The report writes nothing and opens no ticket.

`python tools/studio_atlas_capability_gaps.py --write` writes the committed report
(`data/studio/atlas_capability_gaps_20261123.json`), and `--check` keeps it
current after the architecture map, the claim ledger, a declared surface or a CI
workflow changes. Selecting a capability in the Atlas shows its **Coverage and
gaps** panel: each kind of evidence on its own line, the declared tests with
their CI owners, the documentation, the gaps and the unknowns.

### Claim comparisons

`scpn_quantum_control.atlas.compare_values(left, right, criterion, home=…)`
compares two values only when their assumptions are compatible.

- **The comparability key.** Each value states seven fields: estimand, unit,
  model, dataset, calibration, noise and uncertainty method.
  - A field that is not stated makes the pair *insufficient evidence*.
  - A field that differs makes the pair *non-comparable*. Close numbers do not
    change that.
- **Producers.** A value from another producer or version is *federated*.
  - A federated pair is non-comparable until that producer and version are on
    the accepted list.
  - Nothing is accepted by default.
- **Criteria.** Each criterion is declared before the values are compared:
  - `interval_overlap` gives agreement when the stated intervals overlap and
    disagreement when they do not;
  - `same_sign` gives agreement when both intervals exclude zero on the same
    side and disagreement when they exclude it on opposite sides.
  A missing interval, or an interval that contains zero, leaves the pair
  insufficient.
- **Counter-evidence.** `filter_comparisons(comparisons, statuses)` returns the
  selected comparisons together with the comparisons the filter would hide that
  involve a negative value or disagree. A filter never hides counter-evidence.

The values come from committed results. Each value cites:

- a committed JSON file, by path and sha256;
- a dotted pointer for each number it carries.

The build refuses any number that is not exactly the cited field. It also
refuses a digest that differs, an unsafe or absent path, and a pointer that does
not resolve.

`python tools/studio_atlas_claim_comparison.py --write` builds the sealed record
(`data/studio/atlas_claim_comparisons_20261123.json`) from the declared values
(`data/studio/atlas_claim_comparison_values_20261123.json`), and `--check` keeps
it current. The declared values cite the d10 retest and the powered depth
profile. The record gives no agreement:

| Pair | Verdict | Why |
| --- | --- | --- |
| d10 even-arm vs odd-arm leakage | non-comparable | The estimands differ. Their intervals overlap, but that is not agreement. |
| d10 asymmetry vs `delta_8` | insufficient evidence, counter-evidence | The powered analysis states no unit. |
| `delta_8` vs `delta_12` | insufficient evidence | Neither states a unit. |

The Atlas **Claim comparisons** panel admits the record only when its canonical
digest recomputes. It then lists:

- each pair with the sources it cites, its criterion, verdict and reasons;
- a status filter;
- the counter-evidence the filter would hide, in its own list.

## Evidence inspector

The program-AD replay card uses the shared evidence inspector. It displays the
source schema, identifier and digest, claim scope, scientific kind/status,
admission, freshness, substrate, numeric parity declarations and provenance.
Absent fields stay visible as **Not supplied**. A seal can be missing, malformed,
or present but unverified; its presence does not validate a scientific claim.
Producer declarations and the result of local recomputation remain separate.

Use **Inspect evidence JSON** to paste an original
`studio.evidence-replay.v1` or `studio.hardware-result-pack.v1` bundle. Click
**Inspect snapshot** to load that text. The viewer projects the native schema-B
fields emitted by `scpn_quantum_control.studio.evidence_bundle`; it does not
implement the platform's admission or grading rules. Unsupported schemas and
partial metadata remain visible with limitations. References and provenance
commands are text only: the viewer does not fetch or execute them. A falsified
or refuted claim remains falsified or refuted, including when it has an
attestation or a separate bounded replay matches.

The same viewer accepts the original bounded program-AD replay artefact. It
passes that producer's binary64 JSON fields to the existing replay parser and
uses the shipped WASM verifier. A changed expected gradient yields a numerical
mismatch; altered input bytes fail their original SHA-256 binding. Neither
outcome is relabelled as proof of intentional forgery. Original source digests
are retained; workspace canonical encoding only binds the UI snapshot.

Verification state includes the complete snapshot, displayed source fields
and current input revision. Replacing any of them clears the displayed result
before the new input is painted. A result arriving for an earlier snapshot
cannot replace the current one. The inspector reuses the original
`useUnitBoundRun` lifecycle guard.

Browser applications can import `EvidenceInspector`, `EvidenceViewer`,
`projectEvidenceBundle` and `projectProgramAdEvidence` from
`src/shared/evidence/index.ts`. A verifier is an optional trusted application
callback, never a function selected by imported JSON. Formats without a
registered verifier explicitly report that verification is unavailable.

The hosted `evidence_inspector` browser journey uses the real bundle and WASM,
checks a delayed A result after B has finished, exercises altered source bytes,
and checks missing schema/source/seal and attested negative metadata. The timing
probe delegates to the browser's real SHA-256 implementation and counts its
completion; it supplies no substitute digest or replay result. Component and
projection tests have a separate exact-coverage gate in the Studio CI category.


## Declared resource admission

Kuramoto Play shows the float64 payload declared by the original RK4 path:
caller numeric values, encoded host and guest input, parsed native input,
six state/stage arrays, and native/guest/retained output. The memory ceiling is
a browser product setting, initially 4096 KiB, and may be reduced explicitly.
It does not report free workstation RAM. Unknown limits and unsupported metadata
refuse before input-vector construction, encoding or native allocation.

When a request is refused, the previous trajectory is cleared. The smaller
configuration button appears only after the complete plan for that proposed
oscillator/step pair passes the same policy. Applying it keeps the chosen
topology and float64 precision. No smaller configuration is chosen silently.

The shared `studio-web/src/shared/resources/index.ts` API also projects declared
statevector, density, adjoint, transfer and graph buffers with checked integer
arithmetic. Hilbert shapes are checked before shifting. Changing precision,
count or concurrency produces a new byte estimate; it does not grant numerical
backend support. An unknown backend's overhead must remain unknown and refuses
admission. A policy verdict supplements the original runtime checks.

The browser plan covers declared numeric payload only. JavaScript objects,
allocator bookkeeping, module baseline storage and stack usage are outside
that byte declaration. A zero extra-byte declaration means no extra payload
was declared; it is not measured zero overhead. Declared derivative workload
units are bounded by the module's oscillator and step limits. They are not
elapsed seconds, measured throughput or a wall-clock deadline. Host/container
execution continues to use the existing `check_execution_memory` observation
and admission owner; browser product ceilings cannot replace those observations.

The hosted `resource_plan_projection` journey uses the built WASM and the real
public controls. Counters forward native allocations and worker construction
unchanged, observe no new worker after a zero-byte refusal, and observe owned
computation resume after an explicitly applied smaller same-method plan.
The admitted worker plan includes both retained and transferred binary bytes.
Invocation from the repository:

```bash
PYTHONPATH=. python tools/studio_browser_journey.py --scenario resource_plan_projection \
  --base-url http://127.0.0.1:4173/ --output /tmp/studio-resource-journey.json
```

Use an owned preview of the built bundle; the command refuses external navigation.
The suite is wired to hosted CI. Wiring is not a statement that it has passed.

The 3D Lab also declares retained phase history, order/phase series, the current
phase copy and scene coordinates before capture and geometry construction.
Scene-object storage, SVG strings and DOM overhead remain explicitly outside
the numeric payload estimate. Lab limits and numerical capture/parity checks
remain the original owners; this declaration does not replace them.

A requested wall-clock ceiling currently refuses before allocation with
`wall_clock_admission_unavailable`. The kernel has no qualified
elapsed-time predictor, so Studio cannot
admit a guaranteed deadline by converting workload units into invented seconds.
Leaving this optional field unset requests the bounded workload without a
wall-clock guarantee; it does not infer a deadline. No smaller-shape action
claims to repair an unsupported time guarantee.

## Owned browser simulation

Kuramoto Play runs the shipped Rust/WASM kernel in a worker. Each mounted panel
owns one active worker at a time. Playback and the original committed reference
run sequentially. Float64 inputs, RK4 equations, source time units and the native
binary codec retain their original owners. Display sampling does not supply a
numerical seed; the existing controls produce deterministic input values.

The resource plan admits the complete declared numeric buffer chain, transport
copies, source-codec validation and retained/transferred binary before a worker
or transferable copy is created. Reference admission also reserves the retained
playback arrays. Saved input arrays, source bytes and previous results are never
transferred. A shared backing buffer, a malformed source request, an unavailable
binary or an exceeded source limit gives a visible refusal. JavaScript objects,
canonical metadata strings, engine baseline storage and allocator bookkeeping
remain outside this payload declaration; this is not a measured heap bound.

Use **Cancel simulation** to stop the current operation. Changing its input,
leaving the route or project, or unmounting the panel disposes its worker and
clears its current plot. A late or duplicate event cannot restore a result for
an earlier input. **Run simulation** starts an explicit new operation using the
current settings after cancellation or recovery.
The cancellation control stays available after completion so keyboard focus
keeps its target; cancelling a completed run clears its displayed plot.

**Simulation timeout (ms)** accepts 1 through 60000 and defaults to 5000. It is
an operational termination timer for each worker. Browser scheduling can delay
delivery; it does not guarantee that computation will finish within that time.
The separate optional wall-clock guarantee retains its explicit refusal.
Completed results and cancellation are published only after the owner observes
disposal. Failed disposal stays visible as an unconfirmed disposal and blocks
further runs in that mounted panel. The host must dispose the outstanding worker
before reopening the panel.

The public `createOwnedKuramotoRun` facade captures a v1 envelope with run,
input-revision, numerical-plan and original WASM SHA-256 identities. Events carry
monotonic sequences. The worker verifies the transferred binary digest and its
native bounds before acceptance, then uses the original simulation binding.
Existing synchronous `simulate` callers remain supported. A custom Play loader
must provide the original `sourceBytes`; a closure without its binary cannot
qualify owned execution and visibly refuses. `instantiateKuramoto` and
`fetchKuramoto` supply those captured bytes.

The shared real-browser runner observes the deployed worker, the independent
two-oscillator reference, native transfer ownership, refusal, cancellation,
timeout and route/project disposal.

Disposal checks await Chromium's native worker close events as well as the
page's termination-request counter. Delayed native closure is awaited within
the existing browser timeout; a worker that never closes fails the journey.
Catalogue navigation and local-experiment cancellation and replay use the same
native closure check.

```bash
PYTHONPATH=. python tools/studio_browser_journey.py --scenario owned_kernel_worker \
  --base-url http://127.0.0.1:4173/ --output /tmp/studio-owned-worker-journey.json
```

The build manifest requires exactly one emitted worker asset and records its
digest and size alongside the original WASM kernels. An unused worker module
omitted from the built bundle cannot qualify that manifest.


## Linked parameter editing

Preview or restore a supported complete experiment archive in Workspace to
open its parameter editor. The host must provide the archive's original source
verifiers. An empty project has no parameters to edit. Kuramoto Play links back
to Workspace; its bounded playback controls remain a separate instrument.

Parameter specifications supply each label, dtype, shape, unit, domain and
trainable eligibility. Scalar and vector forms, matrix cells and sparse edge
buttons share one selection and draft. For a square matrix, coefficient `[i,j]`
appears as edge `j → i`; negative coefficients are dashed in the diagram. Zero
coefficients have no sparse edge and can be selected through the matrix.

Directed mode edits only the selected coefficient. Choose Symmetric explicitly
to update both coefficients on a subsequent edit; changing the policy alone
does not repair an asymmetric matrix. Trainable checkboxes select a subset of
the original specification's eligibility and follow the same pair policy.

Apply value validates decimal text in the original unit. A separate conversion
button supports float64 SI prefixes: `rad`/`mrad`/`urad`, `s`/`ms`/`us`, and
`rad/s`/`mrad/s`/`rad/ms`. Conversion uses binary64 multiplication and retains the
original stored unit. Other units and integer conversions refuse. Integer
values remain exact decimal strings; float64 negative zero retains its sign.
Nonfinite values, invalid domains, incompatible shapes or units leave the
current semantic draft and saved archive unchanged.

Saving waits for the draft identity and requires all form changes to be applied.
If identity calculation fails, Retry draft identity repeats it without changing
the draft or saved archive. Restore browser cryptography support before retrying.

Undo and redo restore exact draft identity, with up to 64 retained edits.
The editor supports scalar, vector and matrix shapes with at most 4096 total
elements. Save parameter revision appends a new immutable child through the
original workspace transaction. Earlier revision documents, raw source bytes
and result references remain intact. Reload restores the saved values and
trainable mask. Saving grants no execution authority and does not attach old
results to the edited revision. Export a portable backup after saving.

## Local workspace and portable archives

The Local workspace editor keeps the exact archive text, immutable revision
references and original source bytes in native IndexedDB. Create an empty
project, read a local JSON archive, or edit the archive text. An empty project
contains no experiment or result. Editing invalidates the preview while the
saved workspace identity remains visible and unchanged.

Preview checks the entire document/reference graph, typed parameters, source
identities, versions and paths before enabling save. Apply records the complete
archive, project head and selected project in one native transaction. Reload
revalidates the saved archive and restores its exact text; conflicts from
another tab require an explicit reload/reconciliation. Interrupted writes,
quota failures and corrupt saved data surface errors. Missing/evicted cache
requires an independent exported copy rather than a manufactured success.

A page that cannot use IndexedDB at all keeps saved work in the memory of that
page session instead. This happens when IndexedDB is missing, or when its use
throws SecurityError, as in an opaque-origin frame such as a sandboxed host
embedding. Saving follows the same admission and prior-identity rules, and every
saved workspace is marked session-only. A standing notice says that the work
disappears when the page closes or reloads and that export is the backup. A
blocked, timed-out or failing IndexedDB is still refused, never replaced by
session storage. The owner approved this exception to the original IndexedDB-only
rule on 2026-10-30.

Export preview archive downloads the current admitted preview. Export saved
archive downloads the last committed archive. These are separate actions:
unpreviewed editor changes do not silently replace the saved backup. Keep an
independent copy; browser cache is not server durability or an independent
backup. Exported files are not encrypted and retain the supplied source data.

The portable container is `quantum_workspace_archive.v1`. Its manifest is the
original `quantum_workspace.v1` document; members carry immutable document JSON
or exact original binary bytes as lowercase hex, with safe relative names,
source schema and SHA-256 identities. Parameter units remain explicit. The
encoded JSON limit is 64 MiB including hex/JSON overhead, decoded member data is
bounded at 128 MiB, at most 1000 members include the root, and nesting is bounded
at 64 levels. ZIP archives, links, executable members, duplicate names/identities,
unsafe paths, corrupt references and unsupported major versions are refused.
The supported version preview reports that no migration is required; no
unknown schema is automatically migrated or allowed to change saved data.

Original source verification belongs to the hosting application. It can supply
already-qualified offline producer codecs through `QuantumStudioPanel`'s
`rawCodecs` property. Imported files cannot install verifiers. Source formats
without an available verifier refuse; the standalone panel does not declare
all scientific producers supported. Workspace canonical hashing never replaces
an original producer's raw digest. Saving or editing grants no numerical,
provider or hardware execution authority and does not rebind the existing
committed result panels to a changed draft.

The hosted browser acceptance command uses two explicitly owned loopback servers:

```bash
PYTHONPATH=. python tools/studio_browser_journey.py \
  --scenario workspace_recovery --base-url http://127.0.0.1:4173/ \
  --workspace-source-url http://127.0.0.1:4174/ --output workspace-journey.json
```

The first serves the built Studio/WASM bundle. The second serves the original
source API for native IndexedDB cases in isolated test contexts. UI export/import
is exercised separately from full-reference synthetic metadata conformance.
Test-only producer registries never enter the production panel. Recorded V8
counters are raw observations; they require original-source mapping and exact
coverage evaluation before any percentage is claimed.

Capture and qualification share the source cohorts in
`studio-web/quality/browserCohorts.ts`. The compiled entry owners are derived
from the actual registry imports and its module array, so adding a module folder
and registry entry also adds its entry to the required native counters. Original
scenario owners remain required. Results capture additionally requires the typed
chart renderer, shared original geometry and native scroll component. Missing
owners refuse capture and stop profiling; native zero ranges remain in the record.

The native recovery journey also attempts path-escaping, oversized, corrupt-identity and future-major archives against a saved project, and checks that the exact prior archive and selection survive each refusal. Separate native cache fault cases remove an archive, corrupt its head and evict the cache; explicit restore uses the exported copy. Failed journeys retain completed observations, original failure diagnostics and already captured native script counters. These are acceptance assertions; authored checks alone do not establish runtime success.

Browser coverage qualification retains the executed script and original owner SHA-256, verifies the inline source map against exact checkout text, and converts actual V8 ranges with the locked converter. The same Vitest V8 provider merges native counters before its unchanged global coverage gate. Set `STUDIO_WORKSPACE_COVERAGE` to the successful `workspace_recovery` JSON when running the combined coverage cohort. Failed, stale, incomplete or unowned evidence refuses; raw counters alone are not a coverage percentage. The development server adds signature and registration statements for React Fast Refresh to every component file. The source does not contain them, so `studio-web/quality/refreshAdditions.ts` leaves them out of the conversion; the retained record keeps their counters. The owned source acceptance page mounts the real workspace component with an explicitly synthetic test-only producer registry, separately from the built Studio/WASM journey.

The Python browser runner and workspace orchestration, native counter capture and UI helper have a separate branch-coverage gate. Studio CI collects their actual execution across the dedicated URL tests and existing browser journeys, then requires 100% for these complete owners. Its raw coverage data and measured JSON report are retained with the browser evidence. The gate declaration does not establish a passing result; acceptance requires the actual report from the source being reviewed.

Recovery acceptance includes two actual tabs preparing the same native head before one commits and the stale tab attempts its save. The test host also imports the full original synthetic revision/evidence graph through the real File input, checks preview hashes, downloads preview and saved archives, reloads exact saved text, and refuses a future major without changing the saved graph. A fresh isolated context repeats the graph UI import/export. This qualifies storage and host-codec mechanics only; the synthetic producer is never installed in the built product registry.

Archive files must contain valid UTF-8. Malformed byte sequences refuse before replacing the current editor. A leading UTF-8 BOM is preserved in the editor and refused by the original strict JSON reader during preview; it is never silently removed to make an otherwise unsupported archive pass. Saved revisions and original evidence remain unchanged.

Each saved archive snapshot binds its exact JSON source text, including formatting, under the `quantum_workspace_archive_source.v1` canonical string domain. Formatting-only edits create a new snapshot while preserving the original workspace, revision and evidence hashes. Saving over an existing head validates the prior saved archive before the native write transaction, then checks the same head and exact prior source again inside it. Missing, inconsistent or concurrently altered prior cache refuses; it is not silently overwritten by the new draft.


The `workspace_panel_refusal` scenario renders the original Studio panel against
isolated copies of seven damaged JSON inputs. It requires the original facade
and every workspace storage/controller owner, observes nine source refusals,
and checks that the local editor stays mounted without numerical views. The CI
fixture verifies that canonical JSON and copied production source bytes remain
unchanged. Its successful evidence is supplied as `STUDIO_PANEL_REFUSAL_COVERAGE`
alongside workspace recovery evidence; both pass the same source/hash/mapping
qualification before the original coverage provider merges actual counters.
Python runner coverage uses greenlet-aware collection for the synchronous
Playwright lifecycle. Plain thread collection misses code executed after its
context switch and is insufficient evidence for the complete browser owners.
The dedicated runtime refusal cohort serves the original built UI and WASM
through owned HTTP hosts. It checks uncaught page errors, unowned requests,
truncated kernel responses and HTTP 503 during native imports. Failed native
journeys retain their captured counters and partial diagnostics. Closing the
profiled page after delivery of its counters preserves those records and the
actual profiler cleanup error.

The collector retains each source script's actual debugger text as it is parsed.
This keeps recorded native counters mappable when a reload discards their
original document context. Capture still requires every owner in the compiled
cohort, matching source hashes and the original source maps; retained text does
not supply execution counts. The source listener is removed when capture ends,
including after a capture or profiler cleanup failure.


`previewWorkspaceArchive(text, codecs, expandedByteLimit)` accepts an optional
smaller positive integer budget for the root and decoded members. It refuses
budgets above the 128 MiB product ceiling. The root counts even when there are
no members; the preview accepts an exact byte bound and refuses an excess
before producer admission or storage mutation. This parameter declares an
application budget and does not represent observed host memory.


Native cache opening has a 10-second product deadline. A queued request behind
another tab's pending database operation refuses explicitly instead of keeping
the editor busy indefinitely. If that native request later succeeds, the
refused connection is closed. `openWorkspaceStore` accepts a shorter positive
integer timeout as its third argument and refuses a value above the product
bound. Saved cache contents and exported archives are separate from this
opening deadline.

The native quantum reference APIs are documented in the
[Lindblad guide](lindblad.md#analytic-single-qubit-reference). They admit a
shared physical initial density matrix, preserve explicit Hamiltonian basis
ordering and distinguish output sampling from integration accuracy. Their
local analytic and Python/Rust kernel conformance supplies a numerical
foundation; it does not add a quantum solver panel or execution authority to
the Studio workspace.

## Sensing and entropy provenance

Analyse → Sensing and entropy provenance (`#/results/sensing`) shows source-owned
measurement-design candidates: Gaussian-model inputs, shot counts, expected
information gain in nats and model posterior variance. These are synthetic
design scores, not measured advantage or calibrated uncertainty.

Entropy records keep their declared synthetic, device or unknown origin. The
committed device row has no observations: missing provenance and diagnostics
remain visible. The synthetic fixture's recorded statistical and signature
checks do not qualify source entropy. The shared evidence inspector shows
source identity independently; no signature envelope is included or verified
in this metadata-only browser view. A signature establishes byte integrity,
not physical randomness or application efficacy.

Download public entropy metadata exports only the displayed provenance, byte
digest, recorded diagnostics and claim boundary. Seeds, sample bytes, private
keys and other unlisted source fields never enter the export. No provider is
contacted. Regenerate or check the metadata with
`python -m scpn_quantum_control.studio.sensing_instrument_artifact --write`
or `--check`.

## Control proposals and co-design

Analyse → Control proposals and co-design (`#/results/control`) shows what the
existing control owners propose, under the closed-loop execution policy in
local simulation. The browser computes nothing; it displays source values and
refuses data that would show a proposal as applied.

Tracking targets list the QAOA-MPC cost of each binary action, read from the
controller's own cost Hamiltonian. The target keeps its sign and direction: a
target of `-1` with actuation `1` costs `1` for action 0 and `4` for action 1,
so the controller proposes action 0; flipping the target's sign moves the
proposal to action 1. Every proposed action is marked "Proposed, not applied".

The co-design view runs the constrained session on a three-edge coupling graph.
Select a proposal to see its status, reason, proposed plan and the plan in
force. The graph marks each edge as within its cap, binding (at its cap in some
checked case, including a held-out disturbance) or violated. Only an accepted
proposal changes the plan in force. An infeasible, out-of-domain or vetoed
proposal keeps the previous plan; a hardware-mode request is vetoed by the
policy before any optimiser runs. No proposal is applied: applied status needs
explicit runtime actuation evidence, and this instrument has none.

Latency verdicts judge declared replay samples against the closed-loop latency
budget. They are not measurements of this host. A series over budget lists its
blockers and refuses any latency or stability claim.

The simulated trace comes from the quantum/classical partition integrator. Its
timestamps are the integrator's own sample times (sample `s` at `s * dt`, kept
as exact binary values), not a grid regenerated for display. Observed hardware
telemetry is shown as unavailable; data claiming it is refused. Regenerate or
check the data with
`python -m scpn_quantum_control.studio.control_proposal_instrument_artifact --write`
or `--check`.

## Learning, forecasting and domain benchmarks

Analyse → Learning, forecasting and domain benchmarks (`#/results/learning`)
shows what the existing learning owners produce on synthetic and curated
inputs. The browser computes nothing; it displays source values and refuses
data that contradicts them.

Multimodal forecasting uses the repository's own seeded synthetic Kuramoto
trajectories (seed 3701; train 64, calibration 24 and test 32 trajectories,
a requested missing fraction of 0.20 for phase inputs). The view lists each
split's size and its realised missing fraction, then the held-out custody: no
held-out trajectory is in the
training batch, the reference model was fitted on the training split, and the
owner's refusal to fit a held-out batch is shown verbatim. The classical
reference is the missingness-aware ridge model scored on the test split
against persistence, with its split-residual interval coverage. These are
synthetic simulation results, not real EEG, grid or plasma data.

QSNN parameter-shift training shows a seeded one-layer run (layer seed 11,
learning rate 0.2) on generated two-feature data: loss and gradient norm per
step, the optimiser method, its shift terms and the statevector backend. A
checkpoint saved after two epochs and resumed for one more reproduces the
uninterrupted three-epoch run exactly; data in which a resumed checkpoint
diverges, or whose learning rate differs from the optimiser's, is refused.
The held-out evaluation scores four separate samples, and the owner's refusal
to score samples that were used in training is shown.

The JAX NQS baseline reads the committed evidence file
`data/jax_nqs_baseline/jax_nqs_baseline_evidence.json` (two spins, four hidden
units, 200 iterations, seed 7) and checks its SHA-256 digest. The plot shows
the variational energy per iteration against the exact ground energy. Without
committed evidence the panel states that the baseline is unavailable and shows
nothing in its place.

Domain benchmark proxies cover the curated EEG alpha, IEEE 5-bus power-grid
and ITER MHD datasets. Each plot label and the downloaded metadata mark every
value as a proxy metric: no measured physical outcome is in custody, and no
benchmark is marked publication-safe. The panel lists each benchmark's allowed
uses, caveats and the claims it never supports, such as clinical validation,
live-grid control or real plant control.

The free-energy workflow shows the owner's metrics on the curated six-node
benchmark and the owner's refusals of a negative covariance and of a
covariance of the wrong shape.

Building the data leaves the caller's global NumPy random state unchanged;
the build refuses a template that changes it. Regenerate or check the data
with `python -m scpn_quantum_control.studio.learning_instrument_artifact --write`
or `--check`.

## Symmetry, chimera and topology lenses

Analyse → Symmetry, chimera and topology lenses (`#/results/topology`) shows
what the existing symmetry, chimera and topology owners report on small finite
examples. The browser computes nothing; it displays source values and refuses
data that contradicts them.

Order parameter under relabelling: a four-node coupling with distinct weights
and frequencies is evolved exactly (the matrix exponential of the compiled XY
Hamiltonian, not Trotter steps, whose term order depends on the labels). The
order parameter R and phase ψ are measured for the original labels and again
after a consistent permutation of the coupling, frequencies and initial angles.
The view lists the node moves and both readings; data whose relabelled R
differs beyond the recorded tolerance is refused.

Symmetry sectors: on a uniform four-node ring, the parity and magnetisation
sector spectra are compared with the dense spectrum, and the largest deviation
must stay within the recorded tolerance. Parity weights and the leakage out of
the even sector are shown for an even basis state and a mixed product state,
before and after the same exact evolution; parity is conserved, so data whose
weights move is refused.

Chimera clusters: the finite synthetic two-population chimera shows each
population's time-mean order parameter, the global one, the chimera and
metastability indices and the configuration. A rotatable 3D view places the
nodes on a sphere by index for display only: the positions carry no physical
meaning, and rotating the view changes no value.

Persistence summaries are exact Vietoris–Rips persistence of geodesic phase
distances: an evenly spaced example whose H0 deaths equal the analytic spacing,
and the chimera's final phases. They are finite summaries of sampled phases,
not statements about the continuous dynamics, and are not differentiated.

Fixed-active-set sensitivity: the topology projection's derivative support is
shown at an interior point, where the local JVP exists, and at a coupling on
the clipping bound, a removed edge and an algebraic-connectivity threshold,
where the owner refuses a derivative. No derivative is ever shown at a kink or
a discrete change.

Building the data leaves the caller's global NumPy random state unchanged.
Regenerate or check it with
`python -m scpn_quantum_control.studio.topology_instrument_artifact --write`
or `--check`.

## Attestation verification

Evidence → Attestation verification (`#/evidence/attestation`, command "Verify
attested result packs") checks attested result-pack envelopes
(`attested_result_pack.v1`) in the browser. Unlike the Analyse instruments, this
one computes: the browser rebuilds the owner's canonical text of the claim axes
and content, hashes it with SHA-256 and decides each envelope in the owner's
fail-closed order. Missing claim axes give STRIPPED; a missing digest gives
UNGRADED; a digest mismatch gives FORGED; a required but absent signature, or
any signature without a configured keyring, gives UNGRADED; only an intact
unsigned envelope is VERIFIED.

The committed cases seal the IBM Fez V2 aggregate summary
(`results/ibm_hardware_v2_2026-03-29/full_results.json`, pinned by SHA-256) and
derive every refusal from that one envelope: a value changed after sealing,
claim axes replaced, honesty axes removed, the digest removed, a signature
without a keyring and a required signature. Each row shows the browser verdict
beside the verdict the Python owner recorded, and the two must agree in
status, reason and both digests. A canonicalisation oracle checks the browser's
text against the owner's for edge floats (`0.0`, `-0.0`, `1e-05`, `1e+16`,
subnormal and maximal values and 64 seeded doubles), large integers, escaped
and astral strings and code-point key order. Field trimming uses the code
points Python's `str.strip()` removes, recorded by the producer.

"Check an envelope file" verifies a local envelope (at most 1 MiB) in the page;
nothing is uploaded. The browser reads integers and floats as distinct tokens,
so a file must keep the owner's spelling: `0.0` written as `0` is a different
canonical text and gives FORGED. Fields must already be text where the owner
would convert a value with `str()`; such an envelope is refused, not coerced.

VERIFIED states structure and digest integrity of an unsigned envelope. It is
not a signature, provider provenance or scientific validation, and the sealed
values are an aggregate summary that stays unpromoted pending raw-count review.
Regenerate or check the data with
`python tools/studio_attestation_instrument.py --write` or `--check`.

## Benchmark databank

Evidence → Benchmark databank (`#/evidence/benchmarks`, command "Open the
benchmark databank") shows the canonical Kuramoto tier benchmarks of the CI and
local environments (`docs/benchmarks/tiers/kuramoto_tiers.ci.json` and
`kuramoto_tiers.local.json`, schema `scpn-quantum-control.tier-benchmark.v1`):
35 operations at sizes 8, 32, 128 and 512 on the Rust, Julia and Python tiers.

Before anything is shown, the browser checks both files against the committed
pin (`data/studio/benchmark_databank_20261115.json`): the SHA-256 of each file,
and the owner's payload digest, which it recomputes from the content with the
owner's serialisation (sorted keys, compact separators, Python float spelling
and ASCII escapes). A file or content that differs is refused as unverifiable.
The browser also recomputes the fastest backend of every operation and size as
the measured tier with the lowest median, and refuses data whose recorded
fastest backend disagrees.

The view lists the provenance of both runs (generation time, commit, CPU,
platform and toolchain versions), the median latency per call of each tier for
the chosen operation and the largest cross-tier deviation of the CI results.
Tiers a run did not measure are named with the reason the artefact records.

Each environment is one host's measurement, medians of a few repeats after
warm-up; neither artefact allows a production claim, and the databank is not a
competitive comparison. The CI baseline was measured on Python 3.12 before the
CI job moved to Python 3.15, and its re-baseline is pending. Regenerate or
check the pin with `python tools/studio_benchmark_databank.py --write` or
`--check` after a benchmark artefact changes.

## Resource budgets

`data/studio/resource_budgets_20261123.json` declares the Studio's performance
budgets. They are targets, not results:

- **Cold load:** largest contentful paint below 2 s, cumulative layout shift
  below 0.05 and total blocking time below 200 ms.
- **Code:** below 200 KiB of compressed initial JavaScript.
- **Response:** a visible response to a graph selection below 100 ms at the 95th
  percentile, and a worker cancellation acknowledged within 250 ms.
- **Graph:** tiers of 100, 1,000 and 10,000 nodes with up to 100,000 relations.
  - At most 500 nodes and 2,000 relations are drawn by default.
  - A bounded neighbourhood query stays below 500 ms at the 95th percentile at
    the largest tier.
- **Trajectory:** 100,000 points decimated with every bucket's extrema kept.
- **Leaks:** no worker is left after repeated mounting and unmounting of the
  graph.
- **Record only:** retained memory and layout time have no numeric target, so
  they never pass by default.

**The verdict rule.** `tools/studio_resource_budgets.py` and the browser's
`shared/performance/budgetVerdict.ts` share one rule:

- a measurement passes exactly when its declared comparator holds;
- a missing measurement is *unmeasured*, never a pass;
- a record-only budget is *recorded* without a verdict.

There is no tolerance, no retry and no relaxed second threshold. A shared case
file keeps the two implementations in step.

**The fixtures.** The graph tiers are generated deterministically, and the
browser and Python fixtures pin the same snapshot digests.

**Measuring.** The `workbench_resource_budgets` browser journey measures the
budgets on the built preview and the real WASM. It writes a record of every
verdict, the missed budgets, the samples behind each percentile and the host
(CPU, cores, memory and load):

```bash
python tools/studio_browser_journey.py --scenario workbench_resource_budgets \
  --base-url http://127.0.0.1:4173/ --output /tmp/resource-budgets.json
```

A missed budget is reported, not hidden: the journey fails only when a
measurement cannot be made.

The trajectory budget is reported as missed. The result inspector's ceiling of
65,536 samples is below the 100,000-point target, and that ceiling is not raised
to meet it.

## What this installation can do

The Workspace stage lists every capability the compiled modules declare, under
"What this installation can do". None is hidden: each row shows its state in
words and, when something is missing, only what is missing. The shell resolves
the states in this order:

1. a manifest verb or schema the installation lacks, a runtime the host
   refuses, or an unavailable runtime makes the capability **unavailable**;
2. a degraded or unchecked runtime makes it **degraded**;
3. otherwise it has its declared maturity, **stable** or **experimental**.

What each runtime reports:

- `browser-kernel` and `program-ad-kernel` are checked when the user selects
  "Check runtimes": each kernel is loaded and must reproduce its committed input
  (the same bounded checks the capability catalogue uses). The list does not
  borrow what other panels observed, so until the check the kernel rows read
  "not checked yet".
- `browser-storage` is available when projects are kept in the browser cache
  and degraded when storage is unavailable and work is kept for this page
  session only.
- `local-service` follows the workbench's connection to the optional local job
  service: available after the service answered a call from Run, unavailable
  with the reason when it did not, and unavailable until then. The list never
  contacts the service itself.
- `hardware` is refused by the host: remote execution is a separate gated
  service integration that this installation does not include.

The pattern follows the SC-NeuroCore Studio capability shell, where a backend
registry gives the same four states and the shell projects them per panel.

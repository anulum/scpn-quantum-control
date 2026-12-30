// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SCPN Quantum Control — registered workbench module

import { lazy } from "react";
import type { StudioModule } from "../../shared/contracts/module";
import type {
  ExperimentServices,
  StageCompositionServices,
  WorkspaceViewServices,
} from "../../shared/contracts/workbench";
/** Shell services this module uses; the compiler refuses any other. */
type Services = StageCompositionServices & ExperimentServices;

const ResultsView = lazy(() => import("./ResultsView"));
/** Original results and committed replay retain their source and lifecycle bindings. */
export const resultsModule: StudioModule<Services, WorkspaceViewServices, "results"> = {
  id: "results",
  apiVersion: "2.2",
  requires: { verbs: [], schemas: [] },
  stages: [
    {
      id: "results" as const,
      label: "Analyse",
      group: "primary",
      instruments: [
        "program-ad-replay",
        "gradient-debugger",
        "qec-resources",
        "mitigation",
        "pulses",
        "sensing",
        "control",
        "learning",
        "topology",
      ],
      render: (services: Services, instrument: string | null) => (
        <ResultsView
          focusInstrument={instrument === "program-ad-replay"}
          focusGradientDebugger={instrument === "gradient-debugger"}
          focusQecInstrument={instrument === "qec-resources"}
          focusMitigationInstrument={instrument === "mitigation"}
          focusPulseInstrument={instrument === "pulses"}
          focusSensingInstrument={instrument === "sensing"}
          focusControlInstrument={instrument === "control"}
          focusLearningInstrument={instrument === "learning"}
          focusTopologyInstrument={instrument === "topology"}
          plan={services.experiment.plan}
          outcome={services.experiment.outcome}
          editors={services.renderEditors("results")}
        />
      ),
    },
  ],
  capabilities: [
    {
      id: "replay-program-ad",
      label: "Replay a differentiated program in the browser",
      maturity: "stable",
      needs: ["program-ad-kernel"],
    },
  ],
  commands: [
    {
      id: "open-sensing",
      label: "Open sensing and entropy provenance",
      searchTerms: ["SCPN-QC-APPS"],
      action: { kind: "navigate", stage: "results", instrument: "sensing" },
    },
    {
      id: "open-control",
      label: "Open control proposals and co-design",
      searchTerms: ["SCPN-QC-CONTROL"],
      action: { kind: "navigate", stage: "results", instrument: "control" },
    },
    {
      id: "open-learning",
      label: "Open learning, forecasting and domain benchmarks",
      action: { kind: "navigate", stage: "results", instrument: "learning" },
    },
    {
      id: "open-topology",
      label: "Open symmetry, chimera and topology lenses",
      action: { kind: "navigate", stage: "results", instrument: "topology" },
    },
    {
      id: "open-results",
      label: "Open Analyse",
      searchTerms: ["QUANTIZATION-WITNESS"],
      action: { kind: "navigate", stage: "results", instrument: null },
    },
    {
      id: "open-gradient-debugger",
      label: "Open gradient debugger",
      searchTerms: ["SCPN-QC-AD"],
      action: { kind: "navigate", stage: "results", instrument: "gradient-debugger" },
    },
    {
      id: "open-qec-resources",
      label: "Open QEC and future resources",
      searchTerms: ["SCPN-QC-QEC"],
      action: { kind: "navigate", stage: "results", instrument: "qec-resources" },
    },
    {
      id: "open-mitigation",
      label: "Open mitigation and readout",
      searchTerms: ["SCPN-QC-MITIGATION"],
      action: { kind: "navigate", stage: "results", instrument: "mitigation" },
    },
    {
      id: "open-pulses",
      label: "Open pulse feasibility",
      action: { kind: "navigate", stage: "results", instrument: "pulses" },
    },
  ],
};

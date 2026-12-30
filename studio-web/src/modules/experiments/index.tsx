// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SCPN Quantum Control — registered workbench module

import { lazy } from "react";
import { experimentJob } from "./moduleJob";
import type { StudioModule } from "../../shared/contracts/module";
import type {
  ExperimentServices,
  LocalServiceServices,
  NavigationServices,
  StageCompositionServices,
  WorkspaceViewServices,
} from "../../shared/contracts/workbench";
/** Shell services this module uses; the compiler refuses any other. */
type Services = NavigationServices &
  StageCompositionServices &
  WorkspaceViewServices &
  ExperimentServices &
  LocalServiceServices;

const ExperimentRunner = lazy(() => import("./ExperimentRunner"));
const LocalJobsPanel = lazy(() => import("./LocalJobsPanel"));
/** Original experiment runner shares the work area with independently registered workflow controls. */
export const experimentsModule: StudioModule<Services, WorkspaceViewServices, "experiments"> = {
  id: "experiments",
  apiVersion: "2.2",
  requires: { verbs: [], schemas: [] },
  stages: [
    {
      id: "experiments" as const,
      label: "Run",
      group: "primary",
      instruments: ["local-jobs"],
      render: (services: Services, instrument: string | null) => (
        <>
          <ExperimentRunner
            workspace={services.workspace}
            rawCodecs={services.codecs}
            run={services.experiment}
            workspaceHref={services.workspaceHref}
          />
          {services.renderEditors("experiments")}
          <LocalJobsPanel focus={instrument === "local-jobs"} connection={services.localService} />
        </>
      ),
    },
  ],
  capabilities: [
    {
      id: "run-local-experiments",
      label: "Run local Kuramoto experiments in the browser",
      maturity: "stable",
      needs: ["browser-kernel"],
    },
    {
      id: "durable-local-jobs",
      label: "Run durable local jobs through the local service",
      maturity: "experimental",
      needs: ["local-service"],
    },
  ],
  commands: [
    {
      id: "open-experiments",
      label: "Open Run",
      searchTerms: ["SCPN-QC-SIM"],
      action: { kind: "navigate", stage: "experiments", instrument: null },
    },
    {
      id: "open-local-jobs",
      label: "Open local job service",
      action: { kind: "navigate", stage: "experiments", instrument: "local-jobs" },
    },
    {
      id: "run-experiment",
      label: "Run prepared local experiment",
      action: { kind: "job", job: "local-experiment" },
    },
  ],
  jobs: [experimentJob],
};

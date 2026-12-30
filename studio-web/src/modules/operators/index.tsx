// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SCPN Quantum Control — registered workbench module

import { lazy } from "react";
import type { StudioModule } from "../../shared/contracts/module";
import type { NoServices, WorkspaceViewServices } from "../../shared/contracts/workbench";
/** Shell services this module uses; the compiler refuses any other. */
type Services = NoServices;

const OperationsView = lazy(() => import("./OperationsView"));
/** Source-owned offline profiles, policy metadata and review dossiers on the original stage. */
export const operatorsModule: StudioModule<Services, WorkspaceViewServices, "operations"> = {
  id: "operations",
  apiVersion: "2.2",
  requires: { verbs: [], schemas: [] },
  stages: [
    {
      id: "operations" as const,
      label: "Devices & Operations",
      group: "context",
      instruments: [],
      render: () => <OperationsView />,
    },
  ],
  capabilities: [
    {
      id: "execute-on-hardware",
      label: "Execute programs on quantum hardware",
      maturity: "experimental",
      needs: ["hardware"],
    },
  ],
  commands: [
    {
      id: "open-operations",
      label: "Open Devices & Operations",
      searchTerms: ["SCPN-QC-HAL"],
      action: { kind: "navigate", stage: "operations", instrument: null },
    },
  ],
};

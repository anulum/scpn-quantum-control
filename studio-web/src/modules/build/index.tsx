// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SCPN Quantum Control — registered workbench module

import { lazy } from "react";
// Loaded with the module entry, not the lazy view, so embedded hosts receive it in the main bundle.
import "./build.css";
import type { StudioModule } from "../../shared/contracts/module";
import type {
  NavigationServices,
  StageCompositionServices,
  WorkspaceViewServices,
} from "../../shared/contracts/workbench";
/** Shell services this module uses; the compiler refuses any other. */
type Services = NavigationServices & StageCompositionServices;

const BuildView = lazy(() => import("./BuildView"));
/** Original compiled instruments and registered authoring editors on their existing addresses. */
export const buildModule: StudioModule<Services, WorkspaceViewServices, "build"> = {
  id: "build",
  apiVersion: "2.2",
  requires: { verbs: ["compile"], schemas: [] },
  stages: [
    {
      id: "build" as const,
      label: "Model",
      group: "primary",
      instruments: ["compile-recompute"],
      render: (services: Services, instrument: string | null) => (
        <BuildView
          focusInstrument={instrument === "compile-recompute"}
          editors={services.renderEditors("build")}
          compareHref={`#/compare${services.contextSuffix}`}
        />
      ),
    },
  ],
  statusItems: [{ id: "browser-kernel", label: "Browser kernel · WASM", tone: "active" }],
  capabilities: [
    {
      id: "recompute-xy-compile",
      label: "Recompute the XY compile digest in the browser",
      maturity: "stable",
      needs: ["browser-kernel"],
    },
  ],
  commands: [
    {
      id: "open-build",
      label: "Open Model",
      searchTerms: ["SCPN-QC-CORE", "SCPN-QC-QNODE", "SCPN-QC-COMPILER"],
      action: { kind: "navigate", stage: "build", instrument: null },
    },
  ],
};

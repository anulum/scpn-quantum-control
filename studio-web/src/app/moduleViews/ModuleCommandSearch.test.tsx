// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// scpn-quantum-control — command search by label and by the public name of a project

import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, expect, it } from "vitest";
import type { ModuleCommandAction } from "../../shared/contracts/module";
import { studioManifest } from "../../shared/browser/data";
import { declaredBy, workbenchRegistry } from "../moduleRegistry";
import { ModuleCommandSearch } from "./ModuleCommandSearch";

afterEach(cleanup);

function open() {
  const actions: ModuleCommandAction[] = [];
  render(
    <ModuleCommandSearch
      registry={workbenchRegistry}
      declared={declaredBy(studioManifest)}
      dispatch={(action) => actions.push(action)}
    />,
  );
  return actions;
}
const search = (value: string) =>
  fireEvent.change(screen.getByRole("textbox", { name: "Search commands" }), { target: { value } });
const found = () =>
  screen.queryAllByRole("listitem").map((item) => within(item).getByRole("button").textContent);

it.each([
  ["SCPN-QUANTUM-CONTROL", "Open Workspace"],
  ["SCPN-QC-STUDIO", "Open Workspace"],
  ["SCPN-QC-CORE", "Open Model"],
  ["SCPN-QC-QNODE", "Open Model"],
  ["SCPN-QC-COMPILER", "Open Model"],
  ["SCPN-QC-SIM", "Open Run"],
  ["SCPN-QC-HAL", "Open Devices & Operations"],
  ["SCPN-QC-BENCH", "Open Compare"],
  ["GRADIENT-WITNESS", "Open Compare"],
  ["NOISE-MODEL-WITNESS", "Open Compare"],
  ["DECODER-WITNESS", "Open Compare"],
  ["CONFORMANCE-WITNESS", "Open Evidence"],
  ["VENDOR-CLAIM-RECOMPUTER", "Open Evidence"],
  ["SCPN-QC-RESEARCH", "Open Atlas"],
  ["QUANTIZATION-WITNESS", "Open Analyse"],
  ["SCPN-QC-AD", "Open gradient debugger"],
  ["SCPN-QC-MITIGATION", "Open mitigation and readout"],
  ["SCPN-QC-QEC", "Open QEC and future resources"],
  ["SCPN-QC-CONTROL", "Open control proposals and co-design"],
  ["SCPN-QC-APPS", "Open sensing and entropy provenance"],
])("finds the view for the project %s", (project, label) => {
  open();
  search(` ${project.toLowerCase()} `);
  expect(found()).toEqual([label]);
  expect(screen.getByRole("listitem").textContent).toContain(`Related to ${project}`);
});

it("names every project of a shared part of the name and none for a match in the label", () => {
  const actions = open();
  const all = found().length;
  search("witness");
  expect(screen.getByText(/Related to GRADIENT-WITNESS, NOISE-MODEL-WITNESS, DECODER-WITNESS/));
  expect(found()).toEqual(
    expect.arrayContaining(["Open Compare", "Open Evidence", "Open Analyse"]),
  );
  search("open compare");
  expect(found()).toEqual(["Open Compare"]);
  expect(screen.queryByText(/Related to/)).toBeNull();
  fireEvent.click(screen.getByRole("button", { name: "Open Compare" }));
  expect(actions).toEqual([{ kind: "navigate", stage: "compare", instrument: null }]);
  search("no-such-project");
  expect(screen.getByText("No matching commands")).toBeTruthy();
  search("");
  expect(found()).toHaveLength(all);
});

// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// scpn-quantum-control — unfinished text across real navigation of the workbench

import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, expect, it } from "vitest";
import { limitOnlyHangingTests } from "../../test-support/hangingTestLimits";
import { INITIAL_PROGRAM_SOURCE } from "../modules/programs/ProgramEditor";
import { Workbench } from "./Workbench";

limitOnlyHangingTests();
beforeEach(() => window.history.replaceState(null, "", "/"));
afterEach(() => {
  cleanup();
  window.history.replaceState(null, "", "/");
});

function open() {
  return render(
    <Workbench>{(_context, editors) => <section>Overview{editors}</section>}</Workbench>,
  );
}
const unfinished = '{"unfinished": "žltý kôň 🐎",';
const field = (name: string) => screen.findByRole("textbox", { name });
const goTo = (stage: string) =>
  fireEvent.click(screen.getAllByRole("link", { name: stage })[0] as HTMLElement);
/** Leave a stage until its field is really gone, then come back by the given stages. */
async function leaveAndReturn(name: string, ...stages: readonly string[]) {
  goTo("Evidence");
  await waitFor(() => expect(screen.queryByRole("textbox", { name })).toBeNull());
  for (const stage of stages) goTo(stage);
}
const type = async (name: string, value: string) =>
  fireEvent.change(await field(name), { target: { value } });

it.each([
  ["Model", "Program source", INITIAL_PROGRAM_SOURCE],
  ["Model", "Compiler trace JSON", ""],
  ["Analyse", "Result producer JSON", ""],
  ["Analyse", "Evidence JSON", ""],
  ["Compare", "Native method comparison JSON", ""],
  ["Devices & Operations", "Backend profiles JSON", ""],
  ["Devices & Operations", "Operator policy JSON", ""],
  ["Devices & Operations", "Operator dossier JSON", ""],
  ["Devices & Operations", "Provider observation JSON", ""],
])("%s keeps the unfinished text of %s", async (stage, name, original) => {
  open();
  goTo(stage);
  expect(await field(name)).toHaveProperty("value", original);
  await type(name, unfinished);
  await leaveAndReturn(name, stage);
  expect(await field(name)).toHaveProperty("value", unfinished);
  fireEvent.click(screen.getByRole("button", { name: `Discard kept ${name}` }));
  expect(await field(name)).toHaveProperty("value", original);
  await leaveAndReturn(name, stage);
  expect(await field(name)).toHaveProperty("value", original);
  expect(screen.queryByRole("button", { name: `Discard kept ${name}` })).toBeNull();
});

it("keeps the job request and the attempt to reconnect to", async () => {
  open();
  goTo("Run");
  const example = ((await field("Job request")) as HTMLTextAreaElement).value;
  await type("Job request", unfinished);
  await type("Attempt", "attempt-7");
  await leaveAndReturn("Job request", "Run");
  expect(await field("Job request")).toHaveProperty("value", unfinished);
  expect(await field("Attempt")).toHaveProperty("value", "attempt-7");
  fireEvent.click(screen.getByRole("button", { name: "Discard kept Job request" }));
  expect(await field("Job request")).toHaveProperty("value", example);
});

it("keeps both sides of a run comparison until they show the workspace again", async () => {
  open();
  goTo("Compare");
  await type("Baseline archive JSON", unfinished);
  await type("Candidate archive JSON", "candidate");
  await leaveAndReturn("Candidate archive JSON", "Compare");
  expect(await field("Baseline archive JSON")).toHaveProperty("value", unfinished);
  expect(await field("Candidate archive JSON")).toHaveProperty("value", "candidate");
  await type("Candidate archive JSON", "");
  await leaveAndReturn("Candidate archive JSON", "Workspace");
  await type("Workspace archive JSON", "workspace text");
  goTo("Compare");
  expect(await field("Baseline archive JSON")).toHaveProperty("value", unfinished);
  expect(await field("Candidate archive JSON")).toHaveProperty("value", "workspace text");
});

it("brings the filters of the capability catalogue back until they are cleared", async () => {
  open();
  const search = () => screen.findByRole("searchbox", { name: "Capability task" });
  const away = async () => {
    goTo("Evidence");
    await waitFor(() => expect(screen.queryByRole("searchbox")).toBeNull());
    goTo("Workspace");
  };
  fireEvent.change(await search(), { target: { value: "compile" } });
  fireEvent.change(screen.getByRole("combobox", { name: "Capability runtime" }), {
    target: { value: "local-python" },
  });
  const matches = screen.getByText(/ of \d+ capabilities$/).textContent;
  await away();
  expect(await search()).toHaveProperty("value", "compile");
  expect(screen.getByRole("combobox", { name: "Capability runtime" })).toHaveProperty(
    "value",
    "local-python",
  );
  expect(screen.getByText(/ of \d+ capabilities$/).textContent).toBe(matches);
  fireEvent.click(screen.getByRole("button", { name: "Clear filters" }));
  await away();
  expect(await search()).toHaveProperty("value", "");
});

it("neither stores the text in the browser nor puts it into the address, and a new page forgets it", async () => {
  const page = open();
  goTo("Model");
  await type("Compiler trace JSON", unfinished);
  await leaveAndReturn("Compiler trace JSON");
  expect(window.location.href).not.toContain("unfinished");
  expect(JSON.stringify({ ...window.localStorage, ...window.sessionStorage })).not.toContain(
    "unfinished",
  );
  page.unmount();
  open();
  goTo("Model");
  expect(await field("Compiler trace JSON")).toHaveProperty("value", "");
});

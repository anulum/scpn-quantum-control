// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SCPN Quantum Control — original Results evidence guards

import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { StrictMode } from "react";
import { afterEach, expect, it, vi } from "vitest";
import { limitOnlyHangingTests } from "../../../test-support/hangingTestLimits";
import { Workbench } from "../../app/Workbench";
import {
  parseGradientPlanExplanations,
  parseScorecard,
  parseSupportMatrix,
} from "../../shared/browser/data";
import { parseProgramAdUnit } from "../../shared/browser/programAd";
import ResultsView from "./ResultsView";

limitOnlyHangingTests();
afterEach(() => {
  cleanup();
  window.history.replaceState(null, "", "/");
});

it("renders actual original evidence and preserves the viewer's input refusal", async () => {
  window.history.replaceState(null, "", "#/results/program-ad-replay");
  render(<Workbench>{(_context, editors) => editors}</Workbench>);
  await screen.findByRole("heading", { name: "Analyse" });
  // The heading can appear before the lazy view's passive focus effect has run.
  await act(async () => {
    await vi.dynamicImportSettled();
  });
  expect(screen.getByRole("heading", { name: "Analyse" })).toBeTruthy();
  expect(screen.getByText("Differentiate support explorer")).toBeTruthy();
  expect(screen.getByText("Baseline scorecard")).toBeTruthy();
  expect(document.activeElement?.id).toBe("/results/program-ad-replay");
  fireEvent.change(screen.getByLabelText("Evidence JSON"), { target: { value: "{" } });
  fireEvent.click(screen.getByRole("button", { name: "Inspect snapshot" }));
  expect(screen.getByRole("alert").textContent).toContain("Cannot inspect evidence");
});

it("focuses the gradient debugger when its deep link opens Analyse", async () => {
  window.history.replaceState(null, "", "#/results/gradient-debugger");
  render(<Workbench>{(_context, editors) => editors}</Workbench>);
  await screen.findByRole("heading", { name: "Analyse" });
  // The heading can appear before the lazy view's passive focus effect has run.
  await act(async () => {
    await vi.dynamicImportSettled();
  });
  expect(document.activeElement?.id).toBe("/results/gradient-debugger");
  expect(screen.getByRole("region", { name: "Gradient debugger" })).toBeTruthy();
});

it.each([
  ["/results/qec-resources", "QEC and future resources"],
  ["/results/mitigation", "Mitigation and readout"],
  ["/results/pulses", "Pulse feasibility"],
  ["/results/sensing", "Sensing and entropy provenance"],
  ["/results/control", "Control proposals and co-design"],
  ["/results/learning", "Learning, forecasting and domain benchmarks"],
  ["/results/topology", "Symmetry, chimera and topology lenses"],
])("focuses %s when its deep link opens Analyse", async (path, region) => {
  window.history.replaceState(null, "", `#${path}`);
  render(<Workbench>{(_context, editors) => editors}</Workbench>);
  await screen.findByRole("heading", { name: "Analyse" });
  // The heading can appear before the lazy view's passive focus effect has run.
  await act(async () => {
    await vi.dynamicImportSettled();
  });
  expect(document.activeElement?.id).toBe(path);
  expect(screen.getByRole("region", { name: region })).toBeTruthy();
});

it("names every malformed artefact and keeps the evidence input", () => {
  const evidence = {
    replay: parseProgramAdUnit({}),
    plans: parseGradientPlanExplanations({}),
    matrix: parseSupportMatrix({}),
    scorecard: parseScorecard({}),
  };
  render(<ResultsView evidence={evidence} />);
  const alerts = screen.getAllByRole("alert").map((alert) => alert.textContent);
  // The gradient debugger reads the same plans, so it refuses them too.
  expect(alerts).toHaveLength(5);
  const debuggerSlot = document.getElementById("/results/gradient-debugger");
  for (const source of Object.values(evidence)) {
    if (source.ok) throw new Error("an empty artefact must be refused");
    expect(alerts.some((alert) => alert?.includes(source.reason))).toBe(true);
    if (source === evidence.plans) expect(debuggerSlot?.textContent).toContain(source.reason);
  }
  expect(screen.getByLabelText("Evidence JSON")).toBeTruthy();
  expect(screen.queryByText("Baseline scorecard")).toBeNull();
});

it("reaches the original producer result inspector from the production Results route", async () => {
  window.history.replaceState(null, "", "#/results");
  render(<Workbench>{(_context, editors) => editors}</Workbench>);
  await screen.findByRole("heading", { name: "Analyse" });
  expect(screen.getByLabelText("Result producer JSON")).toBeTruthy();
  expect(screen.getByRole("button", { name: "Inspect producer result" })).toBeTruthy();
  // Comparison has its own stage in the research loop; Analyse no longer carries it.
  expect(
    screen.queryByRole("heading", { name: "Compare immutable revisions and runs" }),
  ).toBeNull();
  cleanup();
  window.history.replaceState(null, "", "#/compare");
  render(<Workbench>{(_context, editors) => editors}</Workbench>);
  await screen.findByRole("heading", { name: "Compare" });
  expect(
    await screen.findByRole("heading", { name: "Compare immutable revisions and runs" }),
  ).toBeTruthy();
  expect(screen.getByLabelText("Baseline archive JSON")).toBeTruthy();
});

it.each([false, true])(
  "retains replay focus when Results is remounted with StrictMode=%s",
  async (strict) => {
    window.history.replaceState(null, "", "#/results/program-ad-replay");
    const first = render(<Workbench>{(_context, editors) => editors}</Workbench>);
    await screen.findByRole("heading", { name: "Analyse" });
    await act(async () => {
      await vi.dynamicImportSettled();
    });
    expect(document.activeElement?.id).toBe("/results/program-ad-replay");
    first.unmount();

    await act(async () => {
      const workbench = <Workbench>{(_context, editors) => editors}</Workbench>;
      render(strict ? <StrictMode>{workbench}</StrictMode> : workbench);
      await vi.dynamicImportSettled();
    });
    expect(document.activeElement?.id).toBe("/results/program-ad-replay");
    const input = screen.getByLabelText("Evidence JSON");
    input.focus();
    fireEvent.change(input, { target: { value: "{" } });
    expect(document.activeElement).toBe(input);
  },
);

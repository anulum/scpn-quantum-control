// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SCPN Quantum Control — the gradient debugger shows source values and refuses before execution
import { expect, it } from "vitest";
import committed from "../../../../data/studio/gradient_debugger_units_20261030.json";
import policy from "../../../../tests/data/studio_gradient_v1.json";
import { parseGradientUnits } from "./gradientDebugger";

it("admits the original finite differences before testing invalid copies", () => {
  expect(parseGradientUnits(committed).ok).toBe(true);
});

it.each([
  ["false flag", { verified: false }],
  ["non-boolean flag", { verified: "true" }],
  ["missing flag", { verified: undefined }],
  ["wrong maximum", { max_abs_error: 1 }],
  ["negative maximum", { max_abs_error: -1 }],
  ["zero step", { step: 0 }],
  ["changed budget", { tolerance: 1 }],
  ["different values", { gradient: [1] }],
  ["empty reference", { gradient: [] }],
  ["extra reference", { gradient: [1, 2] }],
] as const)("refuses a finite difference with %s", (_name, update) => {
  const draft = structuredClone(committed);
  const [row] = draft.units;
  if (!row) throw new Error("fixture requires a unit");
  Object.assign(row.finite_difference, update);
  expect(parseGradientUnits(draft).ok).toBe(false);
});

it.each([[[]], [[1, 2]]])("refuses an expected gradient of another length: %j", (gradient) => {
  const draft = structuredClone(committed);
  const [row] = draft.units;
  if (!row) throw new Error("fixture requires a unit");
  row.expected.gradient = gradient;
  const result = parseGradientUnits(draft);
  expect(result.ok).toBe(false);
  if (!result.ok) expect(result.reason).toContain("gradient dimensions disagree");
});

it("refuses an accurately reported discrepancy outside the budget", () => {
  const draft = structuredClone(committed);
  const [row] = draft.units;
  if (!row) throw new Error("fixture requires a unit");
  row.finite_difference.gradient = [0];
  row.expected.gradient = [1];
  row.finite_difference.max_abs_error = 1;
  expect(parseGradientUnits(draft).ok).toBe(false);
});

it("matches the v1 Python policy and refuses drift of either number", () => {
  for (const row of committed.units) {
    expect(row.finite_difference.step).toBe(policy.step);
    expect(row.finite_difference.tolerance).toBe(policy.tolerance);
  }
  for (const key of ["step", "tolerance"] as const) {
    const draft = structuredClone(committed);
    const [row] = draft.units;
    if (!row) throw new Error("fixture requires a unit");
    row.finite_difference[key] = policy[key] * 2;
    const result = parseGradientUnits(draft);
    expect(result.ok).toBe(false);
    if (!result.ok) expect(result.reason).toContain("policy differs");
  }
});

it.each(policy.unresolved)("rejects the $name collapsed offset", ({ value }) => {
  const draft = structuredClone(committed);
  const parameter = draft.units[0]?.parameters[0];
  if (!parameter) throw new Error("fixture requires a parameter");
  parameter.value = value;
  const result = parseGradientUnits(draft);
  expect(result.ok).toBe(false);
  if (!result.ok) expect(result.reason).toContain("parameters[0] cannot resolve");
});

// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SCPN Quantum Control — original native comparison admission tests

import { expect, it } from "vitest";
import captured from "../../../../data/studio/method_comparison_cases.json";
import { canonicalDigest } from "../../shared/contracts/canonical";
import { readJson, writeJson } from "../../shared/contracts/jsonTransport";
import { type MethodBudget, parseMethodComparison } from "./methodComparisonArtifact";

it.each(Object.entries(captured.cases))(
  "admits complete original native %s",
  async (_name, text) => {
    const result = await parseMethodComparison(text);
    expect(result.ok).toBe(true);
    if (!result.ok) throw new Error(result.message);
    expect(result.value.text).toBe(text);
    const native = readJson(text) as { readonly body: unknown };
    expect(result.value.body).toEqual(native.body);
    expect(Object.isFrozen(result.value.body.comparison.runs)).toBe(true);
  },
);

it("keeps native all-run mean, negative values, full cost and every missing row", async () => {
  const admitted = await parseMethodComparison(captured.cases.population);
  if (!admitted.ok) throw new Error(admitted.message);
  expect(admitted.value.body.comparison.methods[0]?.mean).toBe(1);
  expect(admitted.value.body.comparison.methods[1]?.mean).toBe(2);
  expect(admitted.value.body.comparison.methods[0]?.total_cost_ms).toBe(30);
  expect(admitted.value.body.comparison.runs[0]?.value).toBe(-1);
  const missing = await parseMethodComparison(captured.cases["missing-population"]);
  if (!missing.ok) throw new Error(missing.message);
  expect(missing.value.body.comparison.runs).toHaveLength(6);
  expect(missing.value.body.comparison.ranking_allowed).toBe(false);
  expect(missing.value.body.comparison.methods[1]?.missing_run_ids).toEqual(["candidate-1"]);
});

it.each(["model-mismatch", "precision-mismatch", "unknown-cost", "budget-exceeded"] as const)(
  "retains the native comparison refusal for %s",
  async (name) => {
    const result = await parseMethodComparison(captured.cases[name]);
    if (!result.ok) throw new Error(result.message);
    expect(result.value.body.comparison.ranking_allowed).toBe(false);
    expect(result.value.body.comparison.blockers.length).toBeGreaterThan(0);
    expect(result.value.body.comparison.methods[1]?.difference_vs_reference).toBe(null);
  },
);

it("preserves all400 original intervals and separate nominal confidence semantics", async () => {
  const result = await parseMethodComparison(captured.cases.intervals);
  if (!result.ok) throw new Error(result.message);
  expect(result.value.body.comparison.runs).toHaveLength(400);
  expect(result.value.body.comparison.runs[0]?.interval?.coverage).toBe(0.95);
  expect(result.value.body.comparison.runs[0]?.interval?.n_shots).toBe(1000n);
  expect(result.value.sha256).toBe(captured.interval_protocol.artifact_sha256);
  expect(captured.interval_protocol.methods["shot-noise-delta"].observed_coverage).toBe(0.91);
});

it.each([
  "{",
  captured.cases.population.replace("studio.method_comparison.v1", "studio.method_comparison.v2"),
  captured.cases.population.replace('"value":-1.0', '"value":999.0'),
])(
  "refuses malformed/future/modified originals without returning replacement data",
  async (text) => {
    const result = await parseMethodComparison(text);
    expect(result.ok).toBe(false);
    if (result.ok) throw new Error("Invalid replacement admitted");
    expect(result.message).toContain("refused");
  },
);

it.each(["null", "[]", "42"])("refuses a non-object original root %s", async (text) => {
  expect((await parseMethodComparison(text)).ok).toBe(false);
});

it("preserves native negative zero, exact large seeds/resources and persisted display-only selection", async () => {
  const result = await parseMethodComparison(captured.cases["numeric-boundary"]);
  if (!result.ok) throw new Error(result.message);
  const source = result.value.body.comparison;
  expect(source.runs[0]?.seed).toBe(9007199254740993n);
  expect(source.runs[0]?.budget.peak_bytes).toBe(9007199254740993n);
  expect(Object.is(source.runs[0]?.value, -0)).toBe(true);
  expect(source.selected_run_id).toBe("candidate-large-2");
  expect(source.methods[1]?.mean).toBe(2);
  expect(source.runs).toHaveLength(6);
});

it("retains actual original17-oscillator unavailable exact/quantum rows", async () => {
  const result = await parseMethodComparison(captured.cases["original-ode-only"]);
  if (!result.ok) throw new Error(result.message);
  expect(result.value.body.comparison.runs).toHaveLength(3);
  expect(result.value.body.comparison.runs[0]?.status).toBe("missing");
  expect(result.value.body.comparison.runs[0]?.value).toBe(null);
  expect(result.value.body.comparison.runs[0]?.reason).toContain("intentionally not run");
});

type BudgetDraft = { -readonly [Key in keyof MethodBudget]: MethodBudget[Key] };
type Population = {
  runs: { status: string; method: string; budget: BudgetDraft }[];
  methods: { method: string; total_cost_ms: number | null }[];
  ranking_allowed: boolean;
  cost_comparison_allowed: boolean;
  blockers: string[];
};

async function revised(
  edit: (source: Population, first: BudgetDraft) => void,
  original: string = captured.cases.population,
): Promise<string> {
  const wire = readJson(original) as {
    schema: string;
    body: { comparison: Population };
    extensions: object;
    sha256: string;
  };
  const { schema, body, extensions } = wire;
  const budget = body.comparison.runs[0]?.budget;
  if (!budget) throw new Error("Expected a populated native fixture");
  edit(body.comparison, budget);
  wire.sha256 = await canonicalDigest(schema, { schema, body, extensions });
  return writeJson(wire);
}

const contradictions: [string, (source: Population, budget: BudgetDraft) => void][] = [
  [
    "execution_ms",
    (_, b) => {
      b.execution_ms = -1;
    },
  ],
  [
    "observed_wall_ms",
    (_, b) => {
      b.observed_wall_ms = -1;
    },
  ],
  [
    "wall_limit_ms",
    (_, b) => {
      b.wall_limit_ms = -1;
    },
  ],
  [
    "runs.budget.total_cost_ms",
    (_, b) => {
      b.total_cost_ms = 99;
    },
  ],
  [
    "runs.budget.total_cost_ms",
    (_, b) => {
      b.transfer_ms = null;
      b.observed_wall_ms = 10;
    },
  ],
  [
    "methods.total_cost_ms",
    (s) => {
      Object.assign(s.methods[0] as object, { total_cost_ms: 150 });
    },
  ],
  [
    "within_budget",
    (_, b) => {
      b.memory_limit_bytes = 1n;
    },
  ],
  [
    "within_budget",
    (_, b) => {
      b.peak_bytes = 9007199254740993n;
      b.memory_limit_bytes = 9007199254740992n;
    },
  ],
  [
    "within_budget",
    (_, b) => {
      b.wall_limit_ms = 9.999;
    },
  ],
  [
    "within_budget",
    (_, b) => {
      b.peak_bytes = null;
    },
  ],
  [
    "within_budget",
    (_, b) => {
      b.memory_limit_bytes = null;
    },
  ],
  [
    "within_budget",
    (_, b) => {
      b.wall_limit_ms = null;
    },
  ],
  [
    "cost_comparison_allowed",
    (s) => {
      s.cost_comparison_allowed = false;
    },
  ],
  [
    "cost_comparison_allowed",
    (s) => {
      s.ranking_allowed = false;
      s.blockers = ["blocked"];
    },
  ],
  [
    "cost_comparison_allowed",
    (_, b) => {
      b.wall_limit_ms = 0;
      b.within_budget = false;
    },
  ],
];

it.each(contradictions)("refuses a freshly digested contradiction in %s", async (field, edit) => {
  const result = await parseMethodComparison(await revised(edit));
  expect(result.ok).toBe(false);
  if (!result.ok) expect(result.message).toContain(field);
});

it("includes failed repetitions in cost checks", async () => {
  const text = await revised((source) => {
    const run = source.runs.find((row) => row.status === "failed");
    if (!run) throw new Error("Expected candidate");
    run.budget.execution_ms = 6;
    run.budget.total_cost_ms = 11;
  }, captured.cases["missing-population"]);
  expect((await parseMethodComparison(text)).ok).toBe(false);
});

// Python math.fsum reference totals for three components, then the other two runs (10 ms each).
const nativeCosts: [number, number, number, number | null, number | null][] = [
  [1e16, 1, 1, 10000000000000002, 10000000000000022],
  [1e16, 1, 0, 1e16, 10000000000000020],
  [10000000000000002, 1, 0, 10000000000000004, 10000000000000024],
  [1, 2 ** -53, 2 ** -54, 1.0000000000000002, 21],
  [Number.MIN_VALUE, Number.MIN_VALUE, 0, 1e-323, 20],
  [0, 0, 0, 0, 20],
  [Number.MAX_VALUE, Number.MAX_VALUE, 0, null, null],
];
it.each(nativeCosts)(
  "matches the native rounded sum of %s, %s and %s",
  async (a, b, c, total, groupTotal) => {
    const text = await revised((source, budget) => {
      Object.assign(budget, {
        compilation_ms: a,
        transfer_ms: b,
        execution_ms: c,
        total_cost_ms: total,
        wall_limit_ms: total,
        within_budget: total !== null,
      });
      Object.assign(source.methods[0] as object, { total_cost_ms: groupTotal });
      if (total === null) {
        source.ranking_allowed = source.cost_comparison_allowed = false;
        source.blockers = ["Full cost or declared resource budget is unavailable or exceeded"];
      }
    });
    const result = await parseMethodComparison(text);
    if (!result.ok) throw new Error(result.message);
    expect(result.value.text).toBe(text);
  },
);
it("refuses a permitted method whose complete sum overflows", async () => {
  const text = await revised((source) => {
    for (const run of source.runs.filter((row) => row.method === "reference")) {
      Object.assign(run.budget, {
        execution_ms: Number.MAX_VALUE,
        total_cost_ms: Number.MAX_VALUE,
        wall_limit_ms: Number.MAX_VALUE,
      });
    }
    Object.assign(source.methods[0] as object, { total_cost_ms: null });
  });
  expect(await parseMethodComparison(text)).toMatchObject({
    ok: false,
    message: expect.stringContaining("cost_comparison_allowed"),
  });
});

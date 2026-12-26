// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SCPN Quantum Control — native browser coverage conversion

import { readFile } from "node:fs/promises";
import { convert } from "ast-v8-to-istanbul";
import type { CoverageMapData } from "istanbul-lib-coverage";
import type { ESTree } from "vite";
import { parseAstAsync } from "vitest/node";

import {
  browserOwners,
  coverageObject,
  experimentBrowserOwners,
  panelBrowserOwners,
  parameterBrowserOwners,
  qualifyBrowserRecord,
  resultBrowserOwners,
  workbenchBrowserOwners,
  workflowBrowserOwners,
} from "./browserRecord";
import { refreshAdditions } from "./refreshAdditions";

/**
 * Convert a successful real browser journey, retaining all original native zero counters.
 *
 * Only the parts that React Fast Refresh added on the development server are left out,
 * because no source line contains them.
 *
 * @param filename - Evidence file of one journey.
 * @param root - Root of the web workspace whose sources the journey ran.
 * @returns One coverage map for each source file of the journey.
 */
export async function readBrowserCoverage(
  filename: string,
  root: string,
): Promise<CoverageMapData[]> {
  const evidence = coverageObject(JSON.parse(await readFile(filename, "utf8")) as unknown);
  const workbench =
    evidence["scenario"] === "workbench_navigation" ||
    evidence["scenario"] === "method_comparison_instrument";
  const parameters = evidence["scenario"] === "parameter_graph_editor";
  const experiments = evidence["scenario"] === "local_experiment_journey";
  const results = evidence["scenario"] === "result_value_inspector";
  const workflows = evidence["scenario"] === "experiment_workflow_runner";
  if (
    (evidence["scenario"] !== "workspace_recovery" &&
      evidence["scenario"] !== "workspace_panel_refusal" &&
      !workbench &&
      !parameters &&
      !experiments &&
      !results &&
      !workflows) ||
    evidence["passed"] !== true ||
    evidence["coverage_percentage"] !== "not_calculated" ||
    !Array.isArray(evidence["native_v8_coverage"]) ||
    evidence["native_v8_coverage"].length === 0
  )
    throw new Error("Successful native workspace journey evidence required");
  if (typeof evidence["source_url"] !== "string")
    throw new Error("Native coverage source origin missing");
  const covered = new Set<string>();
  const maps: CoverageMapData[] = [];
  for (const record of evidence["native_v8_coverage"]) {
    const qualified = await qualifyBrowserRecord(
      record,
      root,
      evidence["source_url"],
      workbench,
      parameters,
      experiments,
      results,
      workflows,
      evidence["scenario"] === "workspace_panel_refusal",
    );
    const ast = await parseAstAsync(qualified.code);
    const added = refreshAdditions(ast);
    const converted = await convert({
      code: qualified.code,
      ast,
      wrapperLength: 0,
      coverage: qualified.coverage,
      sourceMap: qualified.sourceMap,
      ignoreNode: (node: ESTree.Node) => (added(node) ? "ignore-this-and-nested-nodes" : false),
    });
    const entries = Object.entries(converted);
    if (
      entries.length !== 1 ||
      entries[0]?.[0] !== qualified.owner ||
      entries[0][1].path !== qualified.owner ||
      Object.keys(entries[0][1].statementMap).length === 0
    )
      throw new Error("Converted counters escaped or omitted the original owner");
    covered.add(qualified.owner.slice(root.length).replaceAll("\\", "/"));
    maps.push(converted);
  }
  const required = workflows
    ? workflowBrowserOwners
    : results
      ? resultBrowserOwners
      : experiments
        ? experimentBrowserOwners
        : parameters
          ? parameterBrowserOwners
          : workbench
            ? workbenchBrowserOwners
            : evidence["scenario"] === "workspace_panel_refusal"
              ? panelBrowserOwners
              : browserOwners;
  if ([...required].some((owner) => !covered.has(owner)))
    throw new Error("Native workspace coverage has missing production owners");
  return maps;
}

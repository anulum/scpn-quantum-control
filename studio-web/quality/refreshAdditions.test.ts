// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SCPN Quantum Control — recognition of the parts that React Fast Refresh adds

// @vitest-environment node
import { readFile, readdir } from "node:fs/promises";
import { join } from "node:path";
import { type Options, convert } from "ast-v8-to-istanbul";
import { type ESTree, transformWithOxc } from "vite";
import { parseAstAsync } from "vitest/node";
import { describe, expect, it } from "vitest";

import { requirePresent } from "../test-support/requirePresent";
import { refreshAdditions } from "./refreshAdditions";

/** Return the text of every statement of a module that counts as added by Fast Refresh. */
async function addedTexts(code: string): Promise<string[]> {
  const program = await parseAstAsync(code);
  const added = refreshAdditions(program);
  const nodes: ESTree.Node[] = program.body.flatMap((statement): ESTree.Node[] =>
    statement.type === "VariableDeclaration"
      ? [statement, ...statement.declarations]
      : statement.type === "FunctionDeclaration"
        ? [statement, ...(statement.body?.body ?? [])]
        : [statement],
  );
  return nodes.filter(added).map((node) => code.slice(node.start, node.end));
}

/**
 * Return the source positions of all statements, functions and branches of a transformed module.
 *
 * The transform is the one that the development server applies to a component file.
 *
 * @param name - File name, which selects the syntax.
 * @param source - Source text of the module.
 * @param refresh - Whether the transform adds the parts of Fast Refresh.
 * @param filtered - Whether the recognised parts are left out.
 */
async function positions(
  name: string,
  source: string,
  refresh: boolean,
  filtered: boolean,
): Promise<string[]> {
  const { code, map } = await transformWithOxc(source, name, {
    jsx: { runtime: "automatic", development: true, refresh },
    sourcemap: true,
  });
  const ast = await parseAstAsync(code);
  const added = refreshAdditions(ast);
  const converted = await convert({
    code,
    ast,
    coverage: {
      url: "file:///component.tsx",
      functions: [
        {
          functionName: "",
          isBlockCoverage: true,
          ranges: [{ startOffset: 0, endOffset: code.length, count: 0 }],
        },
      ],
    },
    sourceMap: map as unknown as NonNullable<Options["sourceMap"]>,
    ignoreNode: (node: ESTree.Node) =>
      filtered && added(node) ? "ignore-this-and-nested-nodes" : false,
  });
  const file = requirePresent(Object.values(converted)[0]);
  return [
    ...Object.values(file.statementMap).map((range) => ["statement", range]),
    ...Object.values(file.fnMap).map((entry) => ["function", entry.loc]),
    ...Object.values(file.branchMap).map((entry) => ["branch", entry.locations]),
  ]
    .map((entry) => JSON.stringify(entry))
    .sort();
}

describe("statements that Fast Refresh adds", () => {
  it("recognises signature variables, their calls, component handles and registrations", async () => {
    const code = [
      "var _s = $RefreshSig$(), other = 1;",
      "function Panel() { _s(); report(); }",
      '_s(Panel, "signature");',
      "_c = Panel;",
      "var _c;",
      '$RefreshReg$(_c, "Panel");',
    ].join("\n");
    expect(await addedTexts(code)).toEqual([
      "_s = $RefreshSig$()",
      "_s();",
      '_s(Panel, "signature");',
      "_c = Panel;",
      '$RefreshReg$(_c, "Panel");',
    ]);
  });

  it("keeps every statement whose names Fast Refresh did not introduce", async () => {
    const code = [
      "const { first, second } = values;",
      "const created = make(), empty = null;",
      "let current;",
      "function run() { created(); report(); }",
      "created(run);",
      "current = first;",
      "values.current = first;",
      "current += second;",
      "values.run();",
      "if (first) report();",
    ].join("\n");
    expect(await addedTexts(code)).toEqual([]);
  });

  it("keeps an assignment that holds a source expression and a call without a handle", async () => {
    const code = [
      "_c = memo(() => null);",
      "_c2 = Panel;",
      '$RefreshReg$(_c, "Panel");',
      '$RefreshReg$("no handle");',
      "$RefreshReg$();",
    ].join("\n");
    expect(await addedTexts(code)).toEqual([
      '$RefreshReg$(_c, "Panel");',
      '$RefreshReg$("no handle");',
      "$RefreshReg$();",
    ]);
  });
});

describe("component files after the transform of the development server", () => {
  it("have the positions of their source alone once the added parts are left out", async () => {
    const components = (await readdir("src", { recursive: true }))
      .filter((name) => name.endsWith(".tsx") && !name.endsWith(".test.tsx"))
      .sort();
    expect(components).toContain("modules/atlas/AtlasView.tsx");
    for (const name of components) {
      const source = await readFile(join("src", name), "utf8");
      expect(await positions(name, source, true, true), name).toEqual(
        await positions(name, source, false, false),
      );
    }
  }, 120_000);

  it("carry further positions in a component with a hook when nothing is left out", async () => {
    const name = "src/modules/atlas/AtlasView.tsx";
    const source = await readFile(name, "utf8");
    const own = new Set(await positions(name, source, false, false));
    const further = (await positions(name, source, true, false)).filter((entry) => !own.has(entry));
    expect(further.length).toBeGreaterThan(0);
  });

  it("keep the source of wrapped components and custom hooks", async () => {
    const source = [
      'import { forwardRef, memo, useState } from "react";',
      "export function useCount(start: number) {",
      "  const [count] = useState(start);",
      "  return count;",
      "}",
      "export const Shown = memo(() => {",
      "  const count = useCount(1);",
      "  return <p>{count}</p>;",
      "});",
      "export const Field = forwardRef<HTMLInputElement>(function Field(_props, ref) {",
      "  useState(0);",
      "  return <input ref={ref} />;",
      "});",
      "export default memo(function Main() {",
      "  useCount(2);",
      "  return <Shown />;",
      "});",
      "",
    ].join("\n");
    expect(await positions("forms.tsx", source, true, true)).toEqual(
      await positions("forms.tsx", source, false, false),
    );
  });
});

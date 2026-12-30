// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SCPN Quantum Control — real source inventory and import-equals isolation

// @vitest-environment node
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, it } from "vitest";
import { inspectModuleBoundaries } from "../../quality/moduleBoundary";

const inventory = ["modules/example/index.ts", "shared/value.ts", "shared/contracts/value.ts"];

it.each([
  { name: "any source", absent: inventory },
  ...inventory.map((path) => ({ name: path, absent: [path] })),
])("refuses an inventory without $name, because it has no forbidden edge either", ({ absent }) => {
  const root = mkdtempSync(join(tmpdir(), "studio-boundary-inventory-"));
  const write = (path: string) => {
    mkdirSync(join(root, path, ".."), { recursive: true });
    writeFileSync(join(root, path), "export {};");
  };
  try {
    for (const path of inventory) {
      if (!absent.includes(path)) write(path);
      else mkdirSync(join(root, path, ".."), { recursive: true });
    }
    expect(() => inspectModuleBoundaries(root)).toThrow(
      "Modules, shared owners and shared contracts must each hold a source",
    );
    for (const path of absent) write(path);
    expect(inspectModuleBoundaries(root)).toEqual([]);
  } finally {
    rmSync(root, { recursive: true });
  }
});

it("refuses a tree without any folder", () => {
  expect(() => inspectModuleBoundaries(join(tmpdir(), "studio-no-such-tree"))).toThrow(
    "must each hold a source",
  );
});

it("inspects root entries, import-equals and local exports while excluding test and data files", () => {
  const root = mkdtempSync(join(tmpdir(), "studio-boundary-import-equals-"));
  try {
    mkdirSync(join(root, "modules/second"), { recursive: true });
    mkdirSync(join(root, "shared/contracts"), { recursive: true });
    writeFileSync(join(root, "shared/contracts/value.ts"), "export {};");
    writeFileSync(
      join(root, "modules/root.ts"),
      "import other = require('./second/source'); export const local = 1;",
    );
    writeFileSync(
      join(root, "modules/second/source.ts"),
      "export { local }; const local = 1; import localModule = local.Namespace;",
    );
    writeFileSync(
      join(root, "shared/value.ts"),
      "export { local }; const local = 1; const unavailable = import();",
    );
    writeFileSync(join(root, "modules/second/ignored.test.ts"), "import '../../app/shell';");
    writeFileSync(join(root, "modules/second/data.json"), "{}");
    expect(inspectModuleBoundaries(root)).toEqual([
      {
        file: join("modules", "root.ts"),
        target: "./second/source",
        reason: "Module imports another module",
      },
    ]);
  } finally {
    rmSync(root, { recursive: true });
  }
});

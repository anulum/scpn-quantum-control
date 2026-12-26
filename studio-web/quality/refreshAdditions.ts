// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SCPN Quantum Control — parts that React Fast Refresh adds to a delivered module

import type { ESTree } from "vite";

/** Function that Fast Refresh calls once for each component or hook with a signature. */
const signatureFactory = "$RefreshSig$";
/** Function that Fast Refresh calls to register each component of a module. */
const componentRegistrar = "$RefreshReg$";

/** Return the call that an expression makes to a plain name, or null for every other expression. */
function plainCall(
  expression: ESTree.Expression | null,
): { readonly name: string; readonly given: readonly ESTree.Argument[] } | null {
  return expression?.type === "CallExpression" && expression.callee.type === "Identifier"
    ? { name: expression.callee.name, given: expression.arguments }
    : null;
}

/** Return every node below a value of a syntax tree, in no promised order. */
function nodesBelow(value: unknown): ESTree.Node[] {
  const found: ESTree.Node[] = [];
  const open: unknown[] = [value];
  while (open.length > 0) {
    const next = open.pop();
    if (typeof next !== "object" || next === null) continue;
    if ("type" in next) found.push(next as ESTree.Node);
    open.push(...Object.values(next));
  }
  return found;
}

/**
 * Tell the parts of a delivered module that Fast Refresh added from those of its source.
 *
 * The development server adds signature and registration statements to every module with a
 * component. The production build and the source do not contain them. The source map still gives
 * each of them a source position, such as the parenthesis before a component's body, so a counter
 * of such a statement would be read as the counter of a source line.
 *
 * The parts are recognised by their names: a signature variable is one that the module initialises
 * with `$RefreshSig$()`, a component handle is one that it passes to `$RefreshReg$`. An assignment
 * to a handle counts only when its value is a name, because a wrapped component keeps its source
 * expression there. A signature call around such an expression stays for the same reason; only the
 * function that lists its custom hooks is added.
 *
 * @param program - Syntax tree of the module as the development server delivered it.
 * @returns A test for one node of that tree; it holds for the added parts only.
 */
export function refreshAdditions(program: ESTree.Program): (node: ESTree.Node) => boolean {
  const nodes = nodesBelow(program.body);
  const signatures = new Set<string>();
  const handles = new Set<string>();
  const hookLists = new Set<ESTree.Node>();
  for (const node of nodes) {
    if (node.type === "VariableDeclarator") {
      if (node.id.type === "Identifier" && plainCall(node.init)?.name === signatureFactory)
        signatures.add(node.id.name);
    } else if (node.type === "CallExpression") {
      const call = plainCall(node);
      if (call?.name === componentRegistrar && call.given[0]?.type === "Identifier")
        handles.add(call.given[0].name);
    }
  }
  for (const node of nodes) {
    if (node.type !== "CallExpression") continue;
    const call = plainCall(node);
    if (call !== null && signatures.has(call.name))
      for (const argument of call.given.slice(3)) hookLists.add(argument);
  }
  return (node) => {
    if (hookLists.has(node)) return true;
    if (node.type === "VariableDeclarator") return plainCall(node.init)?.name === signatureFactory;
    if (node.type !== "ExpressionStatement") return false;
    const { expression } = node;
    const call = plainCall(expression);
    if (call !== null) return call.name === componentRegistrar || signatures.has(call.name);
    return (
      expression.type === "AssignmentExpression" &&
      expression.left.type === "Identifier" &&
      expression.right.type === "Identifier" &&
      handles.has(expression.left.name)
    );
  };
}

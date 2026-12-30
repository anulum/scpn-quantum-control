// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SCPN Quantum Control — linked public workflow graph editor tests

import { readFileSync } from "node:fs";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { limitOnlyHangingTests } from "../../../test-support/hangingTestLimits";
import { readJson, writeJson } from "../../shared/contracts";
import { WorkflowEditor } from "./WorkflowEditor";
import {
  parseWorkflow,
  workflowDocument,
  WorkflowRefusal,
} from "../../shared/workflows/workflowModel";
import type { WorkflowDefinition } from "../../shared/workflows/workflowModel";
import { createDraftStore, DraftProvider } from "../../shared/drafts/draftStore";
import type { DraftStore } from "../../shared/drafts/draftStore";

limitOnlyHangingTests();
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});
function graph() {
  const corpus = readJson(
    readFileSync("../tests/data/studio_workflow/contract_cases.json", "utf8"),
  ) as Record<string, unknown>;
  return parseWorkflow(corpus["workflow"]);
}
it("graph and JSON keep the same original stages, ports and six cells before the real save callback", async () => {
  const definition = graph(),
    saved: WorkflowDefinition[] = [];
  render(
    <WorkflowEditor
      definition={definition}
      disabled={false}
      onCompose={async () => definition}
      onSave={async (original) => {
        saved.push(original);
      }}
    />,
  );
  fireEvent.click(screen.getByRole("button", { name: "Preview workflow graph" }));
  await waitFor(() => expect(screen.getByText(/6 exact cells/)).toBeTruthy());
  expect(screen.getByRole("list", { name: "Original workflow dependency graph" })).toBeTruthy();
  fireEvent.click(screen.getByRole("button", { name: "Save workflow graph" }));
  await waitFor(() => expect(saved).toHaveLength(1));
  expect(writeJson(workflowDocument(saved[0] as WorkflowDefinition))).toBe(
    writeJson(workflowDocument(definition)),
  );
});
it("cycle refuses before saving and leaves the original supplied graph unchanged", async () => {
  const definition = graph(),
    before = writeJson(workflowDocument(definition));
  let writes = 0;
  render(
    <WorkflowEditor
      definition={definition}
      disabled={false}
      onCompose={async () => definition}
      onSave={async () => {
        writes++;
      }}
    />,
  );
  const doc = readJson(before) as Record<string, unknown>,
    body = doc["body"] as Record<string, unknown>;
  const stages = body["stages"] as Record<string, unknown>[];
  (stages[1] as Record<string, unknown>)["depends_on"] = ["trace"];
  fireEvent.change(screen.getByRole("textbox", { name: "Workflow JSON" }), {
    target: { value: writeJson(doc) },
  });
  fireEvent.click(screen.getByRole("button", { name: "Preview workflow graph" }));
  await waitFor(() => expect(screen.getByRole("status").textContent).toMatch(/cycle/));
  expect(screen.getByRole("button", { name: "Save workflow graph" })).toHaveProperty(
    "disabled",
    true,
  );
  expect(writes).toBe(0);
  expect(writeJson(workflowDocument(definition))).toBe(before);
});

it("retains a replacement source when an earlier real graph composition completes", async () => {
  const original = graph();
  const wire = readJson(writeJson(workflowDocument(original))) as Record<string, unknown>;
  (wire["body"] as Record<string, unknown>)["workflow_id"] = "replacement-compile-source";
  const replacement = parseWorkflow(wire);
  let release: (() => void) | undefined;
  const gate = new Promise<void>((resolve) => {
    release = resolve;
  });
  const compose = async () => {
    await gate;
    return original;
  };
  const saved: WorkflowDefinition[] = [];
  const save = async (definition: WorkflowDefinition) => {
    saved.push(definition);
  };
  const view = render(
    <WorkflowEditor definition={original} disabled={false} onCompose={compose} onSave={save} />,
  );
  fireEvent.click(screen.getByRole("button", { name: "Compose local workflow" }));
  view.rerender(
    <WorkflowEditor definition={replacement} disabled={false} onCompose={compose} onSave={save} />,
  );
  await act(async () => release?.());
  expect(screen.getByRole("textbox", { name: "Workflow JSON" })).toHaveProperty(
    "value",
    writeJson(workflowDocument(replacement)),
  );
  expect(screen.getByText(/Workflow replacement-compile-source/)).toBeTruthy();
  expect(saved).toHaveLength(0);
});

it("composes the exact original graph from an empty editor without executing or saving", async () => {
  const definition = graph();
  const saved: WorkflowDefinition[] = [];
  render(
    <WorkflowEditor
      definition={null}
      disabled={false}
      onCompose={async () => definition}
      onSave={async (value) => {
        saved.push(value);
      }}
    />,
  );
  expect(screen.getByRole("textbox", { name: "Workflow JSON" })).toHaveProperty("value", "");
  fireEvent.click(screen.getByRole("button", { name: "Compose local workflow" }));
  await waitFor(() => expect(screen.getByText(/6 exact cells/)).toBeTruthy());
  expect(screen.getByRole("textbox", { name: "Workflow JSON" })).toHaveProperty(
    "value",
    writeJson(workflowDocument(definition)),
  );
  expect(saved).toHaveLength(0);
});

it("retains the latest edited text when an earlier real preview settles", async () => {
  const definition = graph();
  render(
    <WorkflowEditor
      definition={definition}
      disabled={false}
      onCompose={async () => definition}
      onSave={async () => {
        throw new Error("unexpected save");
      }}
    />,
  );
  await act(async () => {
    fireEvent.click(screen.getByRole("button", { name: "Preview workflow graph" }));
    fireEvent.change(screen.getByRole("textbox", { name: "Workflow JSON" }), {
      target: { value: "new unsaved source" },
    });
  });
  expect(screen.getByRole("textbox", { name: "Workflow JSON" })).toHaveProperty(
    "value",
    "new unsaved source",
  );
  expect(screen.queryByRole("list", { name: "Original workflow dependency graph" })).toBeNull();
  expect(screen.getByRole("button", { name: "Save workflow graph" })).toHaveProperty(
    "disabled",
    true,
  );
});

it.each(["complete", "refused"])(
  "does not label a replaced graph with a prior save that %s",
  async (outcome) => {
    const definition = graph();
    const document = readJson(writeJson(workflowDocument(definition))) as Record<string, unknown>;
    (document["body"] as Record<string, unknown>)["workflow_id"] = "replacement-save-source";
    const replacement = parseWorkflow(document);
    let release: (() => void) | undefined;
    const gate = new Promise<void>((resolve) => {
      release = resolve;
    });
    const save = async () => {
      await gate;
      if (outcome === "refused") throw new WorkflowRefusal("old source transaction refused");
    };
    const compose = async () => definition;
    const view = render(
      <WorkflowEditor definition={definition} disabled={false} onCompose={compose} onSave={save} />,
    );
    fireEvent.click(screen.getByRole("button", { name: "Save workflow graph" }));
    view.rerender(
      <WorkflowEditor
        definition={replacement}
        disabled={false}
        onCompose={compose}
        onSave={save}
      />,
    );
    await act(async () => release?.());
    expect(screen.getByRole("textbox", { name: "Workflow JSON" })).toHaveProperty(
      "value",
      writeJson(workflowDocument(replacement)),
    );
    expect(screen.getByRole("status").textContent).toBe("Preview the original graph before saving");
  },
);

it.each(["compose", "save"])(
  "ignores the prior %s completion after actual unmount",
  async (operation) => {
    const definition = graph();
    let release: (() => void) | undefined;
    const gate = new Promise<void>((resolve) => {
      release = resolve;
    });
    const compose = async () => {
      await gate;
      return definition;
    };
    const save = async () => {
      await gate;
    };
    const view = render(
      <WorkflowEditor definition={definition} disabled={false} onCompose={compose} onSave={save} />,
    );
    fireEvent.click(
      screen.getByRole("button", {
        name: operation === "compose" ? "Compose local workflow" : "Save workflow graph",
      }),
    );
    view.unmount();
    await act(async () => release?.());
    expect(screen.queryByRole("region", { name: "Workflow graph editor" })).toBeNull();
  },
);

it.each(["source-refusal", "storage-failure"])(
  "keeps original graph visible on %s",
  async (fault) => {
    const definition = graph();
    const before = writeJson(workflowDocument(definition));
    render(
      <WorkflowEditor
        definition={definition}
        disabled={false}
        onCompose={async () => definition}
        onSave={async () => {
          throw fault === "source-refusal"
            ? new WorkflowRefusal("source transaction changed")
            : new Error("original storage unavailable");
        }}
      />,
    );
    fireEvent.click(screen.getByRole("button", { name: "Save workflow graph" }));
    await waitFor(() =>
      expect(screen.getByRole("status").textContent).toBe(
        fault === "source-refusal"
          ? "source transaction changed"
          : "Original workflow transaction refused; prior saved data retained",
      ),
    );
    expect(screen.getByRole("textbox", { name: "Workflow JSON" })).toHaveProperty("value", before);
    expect(writeJson(workflowDocument(definition))).toBe(before);
  },
);

it("refuses malformed transport without replacing the original saved definition", async () => {
  const definition = graph();
  const saved: WorkflowDefinition[] = [];
  render(
    <WorkflowEditor
      definition={definition}
      disabled={false}
      onCompose={async () => definition}
      onSave={async (value) => {
        saved.push(value);
      }}
    />,
  );
  fireEvent.change(screen.getByRole("textbox", { name: "Workflow JSON" }), {
    target: { value: "{broken" },
  });
  fireEvent.click(screen.getByRole("button", { name: "Preview workflow graph" }));
  await waitFor(() =>
    expect(screen.getByRole("status").textContent).toBe(
      "Original graph JSON refused; prior saved data retained",
    ),
  );
  expect(saved).toHaveLength(0);
  expect(screen.getByRole("button", { name: "Save workflow graph" })).toHaveProperty(
    "disabled",
    true,
  );
});

it("starts one workspace save when two activation events arrive before the pending render", async () => {
  const definition = graph();
  let release: (() => void) | undefined;
  const gate = new Promise<void>((resolve) => {
    release = resolve;
  });
  const started: WorkflowDefinition[] = [];
  render(
    <WorkflowEditor
      definition={definition}
      disabled={false}
      onCompose={async () => definition}
      onSave={async (value) => {
        started.push(value);
        await gate;
      }}
    />,
  );
  const save = screen.getByRole("button", { name: "Save workflow graph" });
  await act(async () => {
    fireEvent.click(save);
    fireEvent.click(save);
  });
  try {
    expect(started).toHaveLength(1);
    expect(save).toHaveProperty("disabled", true);
  } finally {
    await act(async () => release?.());
  }
  expect(save).toHaveProperty("disabled", false);
});

it.each(["current", "edited", "unmounted"])(
  "retains original data when unavailable WebCrypto rejects a %s preview",
  async (state) => {
    const definition = graph();
    const before = writeJson(workflowDocument(definition));
    const writes: WorkflowDefinition[] = [];
    const view = render(
      <WorkflowEditor
        definition={definition}
        disabled={false}
        onCompose={async () => definition}
        onSave={async (value) => {
          writes.push(value);
        }}
      />,
    );
    vi.stubGlobal("crypto", undefined);
    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "Preview workflow graph" }));
      if (state === "edited")
        fireEvent.change(screen.getByRole("textbox", { name: "Workflow JSON" }), {
          target: { value: "new unavailable-host source" },
        });
      else if (state === "unmounted") view.unmount();
    });
    expect(writes).toHaveLength(0);
    expect(writeJson(workflowDocument(definition))).toBe(before);
    if (state === "unmounted")
      expect(screen.queryByRole("region", { name: "Workflow graph editor" })).toBeNull();
    else if (state === "edited") {
      expect(screen.getByRole("textbox", { name: "Workflow JSON" })).toHaveProperty(
        "value",
        "new unavailable-host source",
      );
      expect(screen.getByRole("status").textContent).toBe(
        "Preview the original graph before saving",
      );
    } else {
      expect(screen.getByRole("status").textContent).toBe(
        "Original graph JSON refused; prior saved data retained",
      );
      expect(screen.getByRole("button", { name: "Save workflow graph" })).toHaveProperty(
        "disabled",
        true,
      );
    }
  },
);

it("previews an original graph while omitted host actions keep composition and persistence unavailable", async () => {
  const definition = graph();
  render(<WorkflowEditor definition={definition} disabled={false} />);
  expect(screen.getByRole("button", { name: "Compose local workflow" })).toHaveProperty(
    "disabled",
    true,
  );
  expect(screen.getByRole("button", { name: "Save workflow graph" })).toHaveProperty(
    "disabled",
    true,
  );
  fireEvent.click(screen.getByRole("button", { name: "Preview workflow graph" }));
  await waitFor(() => expect(screen.getByText(/6 exact cells/)).toBeTruthy());
  expect(
    parseWorkflow(
      readJson(
        (screen.getByRole("textbox", { name: "Workflow JSON" }) as HTMLTextAreaElement).value,
      ),
    ),
  ).toEqual(definition);
  expect(screen.getByRole("button", { name: "Save workflow graph" })).toHaveProperty(
    "disabled",
    true,
  );
});

const unpreviewedText = "Preview the original graph before saving";
const admittedText = "Original graph admitted; preview does not execute or save it";
const savedText = "Original workflow graph saved; prior journals and evidence retained";
const status = () => screen.getByRole("status").textContent;

/** Preview the shown graph and wait until it is admitted. */
async function previewAdmitted() {
  fireEvent.click(screen.getByRole("button", { name: "Preview workflow graph" }));
  await waitFor(() => expect(status()).toBe(admittedText));
}

/** The same graph read back from its own document, as a store returns it. */
function readBack(definition: WorkflowDefinition): WorkflowDefinition {
  return parseWorkflow(readJson(writeJson(workflowDocument(definition))));
}

/** The graph of the test corpus under another identifier. */
function otherGraph(): WorkflowDefinition {
  const document = readJson(writeJson(workflowDocument(graph()))) as Record<string, unknown>;
  (document["body"] as Record<string, unknown>)["workflow_id"] = "another-graph";
  return parseWorkflow(document);
}

it("withdraws the admission of a graph at the first edit of its text", async () => {
  render(<WorkflowEditor definition={graph()} disabled={false} />);
  expect(status()).toBe(unpreviewedText);
  await previewAdmitted();
  const editor = screen.getByRole("textbox", { name: "Workflow JSON" });
  fireEvent.change(editor, { target: { value: "{" } });
  expect(status()).toBe(unpreviewedText);
  expect(screen.queryByRole("list", { name: "Original workflow dependency graph" })).toBeNull();
});

it("withdraws a refusal at the next edit of the text", async () => {
  render(<WorkflowEditor definition={graph()} disabled={false} />);
  const editor = screen.getByRole("textbox", { name: "Workflow JSON" });
  fireEvent.change(editor, { target: { value: "{" } });
  fireEvent.click(screen.getByRole("button", { name: "Preview workflow graph" }));
  await waitFor(() => expect(status()).toContain("refused"));
  fireEvent.change(editor, { target: { value: writeJson(workflowDocument(graph())) } });
  expect(status()).toBe(unpreviewedText);
});

it.each([
  ["another graph", otherGraph],
  ["the same graph", graph],
  ["no graph", () => null],
])("withdraws an admission when %s replaces the definition", async (_name, replacement) => {
  const view = render(<WorkflowEditor definition={graph()} disabled={false} />);
  await previewAdmitted();
  view.rerender(<WorkflowEditor definition={replacement()} disabled={false} />);
  expect(status()).toBe(unpreviewedText);
});

it("keeps the notice of a save when the store returns the saved graph, and no longer", async () => {
  const definition = graph();
  const save = async () => {};
  const view = render(<WorkflowEditor definition={definition} disabled={false} onSave={save} />);
  fireEvent.click(screen.getByRole("button", { name: "Save workflow graph" }));
  await waitFor(() => expect(status()).toBe(savedText));
  view.rerender(
    <WorkflowEditor definition={readBack(definition)} disabled={false} onSave={save} />,
  );
  expect(status()).toBe(savedText);
  view.rerender(<WorkflowEditor definition={otherGraph()} disabled={false} onSave={save} />);
  expect(status()).toBe(unpreviewedText);
});

/** The same graph under another name: another original for the editor. */
function renamed(definition: WorkflowDefinition, name: string) {
  const wire = readJson(writeJson(workflowDocument(definition))) as Record<string, unknown>;
  (wire["body"] as Record<string, unknown>)["workflow_id"] = name;
  return parseWorkflow(wire);
}
const textOf = (definition: WorkflowDefinition) => writeJson(workflowDocument(definition));
const jsonField = () => screen.getByRole("textbox", { name: "Workflow JSON" });
const saveButton = () => screen.getByRole("button", { name: "Save workflow graph" });
const keptButton = () => screen.queryByRole("button", { name: "Discard kept Workflow JSON" });

function inWorkbench(
  drafts: DraftStore,
  definition: WorkflowDefinition | null,
  onSave: (saved: WorkflowDefinition) => Promise<void> = async () => {},
) {
  return (
    <DraftProvider value={drafts}>
      <WorkflowEditor
        definition={definition}
        disabled={false}
        onCompose={async () => graph()}
        onSave={onSave}
      />
    </DraftProvider>
  );
}

it("returns unfinished graph text only to the graph it began from, and without a verdict", async () => {
  const drafts = createDraftStore(),
    definition = graph(),
    other = renamed(definition, "another-graph");
  const first = render(inWorkbench(drafts, definition));
  expect(saveButton()).toHaveProperty("disabled", false);
  fireEvent.change(jsonField(), { target: { value: textOf(other) } });
  first.unmount();

  // As on a real return: the editor opens before the workspace has read its graph.
  const second = render(inWorkbench(drafts, null));
  expect(jsonField()).toHaveProperty("value", "");
  second.rerender(inWorkbench(drafts, definition));
  expect(jsonField()).toHaveProperty("value", textOf(other));
  expect(saveButton()).toHaveProperty("disabled", true);
  expect(screen.queryByRole("list", { name: "Original workflow dependency graph" })).toBeNull();
  second.rerender(inWorkbench(drafts, renamed(definition, "third-graph")));
  expect(screen.getByText(/Workflow third-graph/)).toBeTruthy();
  expect(keptButton()).toBeNull();
  second.unmount();

  render(inWorkbench(drafts, definition));
  expect(jsonField()).toHaveProperty("value", textOf(other));
  expect(saveButton()).toHaveProperty("disabled", true);
  fireEvent.click(keptButton() as HTMLElement);
  expect(jsonField()).toHaveProperty("value", textOf(definition));
  expect(saveButton()).toHaveProperty("disabled", false);
  expect(keptButton()).toBeNull();
});

it("keeps a composed graph that was not saved and forgets it once it is saved", async () => {
  const drafts = createDraftStore(),
    definition = graph(),
    earlier = renamed(definition, "earlier-graph"),
    saved: WorkflowDefinition[] = [];
  const first = render(inWorkbench(drafts, earlier));
  fireEvent.click(screen.getByRole("button", { name: "Compose local workflow" }));
  await waitFor(() => expect(screen.getByText(/6 exact cells/)).toBeTruthy());
  first.unmount();

  const second = render(
    inWorkbench(drafts, earlier, async (value) => {
      saved.push(value);
    }),
  );
  expect(jsonField()).toHaveProperty("value", textOf(definition));
  fireEvent.click(screen.getByRole("button", { name: "Preview workflow graph" }));
  await waitFor(() => expect(saveButton()).toHaveProperty("disabled", false));
  fireEvent.click(saveButton());
  await waitFor(() => expect(screen.getByRole("status").textContent).toContain("graph saved"));
  expect(saved.map(textOf)).toEqual([textOf(definition)]);
  second.unmount();

  // The earlier graph is opened again from the history: it shows its own text.
  render(inWorkbench(drafts, earlier));
  expect(jsonField()).toHaveProperty("value", textOf(earlier));
  expect(keptButton()).toBeNull();
});

it("forgets text that was typed back to the original graph", () => {
  const drafts = createDraftStore(),
    definition = graph();
  const first = render(inWorkbench(drafts, definition));
  fireEvent.change(jsonField(), { target: { value: "{" } });
  fireEvent.change(jsonField(), { target: { value: textOf(definition) } });
  first.unmount();
  render(inWorkbench(drafts, definition));
  expect(jsonField()).toHaveProperty("value", textOf(definition));
  expect(saveButton()).toHaveProperty("disabled", false);
});

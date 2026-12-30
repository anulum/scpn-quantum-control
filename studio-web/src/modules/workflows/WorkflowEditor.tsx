// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SCPN Quantum Control — linked original workflow graph and JSON editor

import { useEffect, useMemo, useRef, useState } from "react";
import { readJson, writeJson } from "../../shared/contracts";
import {
  parseWorkflow,
  topologicalOrder,
  WorkflowRefusal,
  workflowDocument,
} from "../../shared/workflows/workflowModel";
import type { WorkflowDefinition } from "../../shared/workflows/workflowModel";
import { buildWorkflowCells } from "../../shared/workflows/workflowSweep";
import { KeptDraftNotice } from "../../shared/drafts/KeptDraftNotice";
import { useDraftStore } from "../../shared/drafts/draftStore";

/** Original selected graph and workspace transaction owner supplied by the caller. */
export interface WorkflowEditorProps {
  /** Saved immutable graph, or null before composing. */ readonly definition: WorkflowDefinition | null;
  /** Actual operation/source ownership disables edits and saves. */ readonly disabled: boolean;
  /** Available original save action; omission keeps graph persistence unavailable. */ readonly onSave?:
    | ((definition: WorkflowDefinition) => Promise<void>)
    | undefined;
  /** Available original graph template, with no numerical parameter defaults. */ readonly onCompose?:
    | (() => Promise<WorkflowDefinition>)
    | undefined;
}

/** What was decided about one graph. */
interface GraphNotice {
  readonly message: string;
  /** Document of a graph this editor saved, or null. */ readonly saved: string | null;
}
const unpreviewed: GraphNotice = {
  message: "Preview the original graph before saving",
  saved: null,
};
const documentText = (definition: WorkflowDefinition) => writeJson(workflowDocument(definition));
/** Field of the graph text in the draft store. */
const graphField = "workflow-graph";

/** Edit one exact JSON source and display its admitted typed dependency graph from the same document. */
export function WorkflowEditor({ definition, disabled, onSave, onCompose }: WorkflowEditorProps) {
  const drafts = useDraftStore();
  const original = useMemo(
    () => (definition === null ? "" : documentText(definition)),
    [definition],
  );
  const [kept, setKept] = useState(() => drafts.read(graphField, original));
  const [text, setText] = useState(kept ?? original);
  const [admitted, setAdmitted] = useState<WorkflowDefinition | null>(
    kept === null ? definition : null,
  );
  const [cellCount, setCellCount] = useState<number | null>(null);
  const [notice, setNotice] = useState(unpreviewed);
  const [pending, setPending] = useState(false);
  const generation = useRef(0),
    live = useRef(true),
    operationPending = useRef(false);
  const announce = (message: string, saved: string | null = null) => setNotice({ message, saved });
  useEffect(() => {
    // Text typed on this very graph comes back without a verdict: it has to be previewed again.
    const unfinished = drafts.read(graphField, original);
    ++generation.current;
    setKept(unfinished);
    setText(unfinished ?? original);
    setAdmitted(unfinished === null ? definition : null);
    setCellCount(null);
    // The workspace returns a saved graph as a new definition. The notice of that save stays true.
    setNotice((prior) => (prior.saved === original ? prior : unpreviewed));
  }, [definition, original, drafts]);
  useEffect(() => {
    live.current = true;
    return () => {
      live.current = false;
      ++generation.current;
    };
  }, []);
  const write = (next: string) => {
    if (next === original) drafts.forget(graphField);
    else drafts.keep(graphField, original, next);
    setText(next);
  };
  const edit = (next: string, graph: WorkflowDefinition | null) => {
    ++generation.current;
    write(next);
    setAdmitted(graph);
    setCellCount(null);
    setNotice(unpreviewed);
  };
  const preview = async (json: string) => {
    const epoch = ++generation.current;
    try {
      const original = parseWorkflow(readJson(json));
      const cells = await buildWorkflowCells(original);
      if (!live.current || epoch !== generation.current) return;
      setAdmitted(original);
      setCellCount(cells.length);
      announce("Original graph admitted; preview does not execute or save it");
    } catch (cause: unknown) {
      if (!live.current || epoch !== generation.current) return;
      setAdmitted(null);
      setCellCount(null);
      announce(
        cause instanceof WorkflowRefusal
          ? cause.message
          : "Original graph JSON refused; prior saved data retained",
      );
    }
  };
  const perform = async (operation: () => Promise<void>) => {
    if (disabled || operationPending.current) return;
    const epoch = generation.current;
    operationPending.current = true;
    setPending(true);
    try {
      await operation();
    } catch (cause: unknown) {
      if (live.current && epoch === generation.current)
        announce(
          cause instanceof WorkflowRefusal
            ? cause.message
            : "Original workflow transaction refused; prior saved data retained",
        );
    } finally {
      operationPending.current = false;
      if (live.current) setPending(false);
    }
  };
  return (
    <section aria-label="Workflow graph editor">
      <h4>Workflow graph and JSON</h4>
      <p>
        Declared ports retain their original schema, dtype, shape and unit. A matching declaration
        does not prove model equivalence.
      </p>
      <button
        type="button"
        disabled={disabled || pending || onCompose === undefined}
        onClick={
          onCompose === undefined
            ? undefined
            : () => {
                const epoch = generation.current;
                void perform(async () => {
                  const original = await onCompose();
                  if (!live.current || epoch !== generation.current) return;
                  const json = documentText(original);
                  write(json);
                  await preview(json);
                });
              }
        }
      >
        Compose local workflow
      </button>
      <label>
        Workflow JSON
        <textarea
          aria-label="Workflow JSON"
          rows={12}
          value={text}
          disabled={disabled || pending}
          onChange={(event) => edit(event.currentTarget.value, null)}
        />
      </label>
      <KeptDraftNotice
        restored={kept !== null && text !== original}
        field="Workflow JSON"
        disabled={disabled || pending}
        discard={() => edit(original, definition)}
      />
      <button
        type="button"
        disabled={disabled || pending || text.length === 0}
        onClick={() => {
          void preview(text);
        }}
      >
        Preview workflow graph
      </button>
      <button
        type="button"
        disabled={disabled || pending || admitted === null || onSave === undefined}
        onClick={
          admitted === null || onSave === undefined
            ? undefined
            : () => {
                const epoch = generation.current;
                void perform(async () => {
                  await onSave(admitted);
                  // Saved text is not unfinished, whatever graph it began from.
                  drafts.forget(graphField);
                  if (live.current && epoch === generation.current)
                    announce(
                      "Original workflow graph saved; prior journals and evidence retained",
                      documentText(admitted),
                    );
                });
              }
        }
      >
        Save workflow graph
      </button>
      <p role="status">{notice.message}</p>
      {admitted !== null && (
        <div>
          <p>
            Workflow {admitted.workflow_id} · {admitted.stages.length} stages
            {cellCount === null ? "" : ` · ${cellCount} exact cells`} · evaluation budget{" "}
            {admitted.sweep.evaluation_budget.toString()}
          </p>
          <ol aria-label="Original workflow dependency graph">
            {topologicalOrder(admitted).map((id) => {
              const stage = admitted.stages.find(
                (item) => item.id === id,
              ) as WorkflowDefinition["stages"][number];
              return (
                <li key={id}>
                  <strong>{id}</strong> · {stage.adapter} / {stage.verb} / {stage.backend}
                  <p>
                    Parents:{" "}
                    {[
                      ...new Set([
                        ...stage.depends_on,
                        ...stage.inputs.map((input) => input.source_stage),
                      ]),
                    ].join(", ") || "none"}
                  </p>
                  <ul aria-label={`Ports for ${id}`}>
                    {stage.inputs.map((input) => (
                      <li key={input.parameter}>
                        Input {input.parameter} ← {input.source_stage}.{input.source_port} ·{" "}
                        {input.type.schema} · {input.type.dtype} · [
                        {input.type.shape.map(String).join(",")}] · {input.type.unit}
                      </li>
                    ))}
                    {stage.outputs.map((output) => (
                      <li key={output.name}>
                        Output {output.name} · {output.path.join(".")} · {output.type.schema} ·{" "}
                        {output.type.dtype} · [{output.type.shape.map(String).join(",")}] ·{" "}
                        {output.type.unit}
                      </li>
                    ))}
                  </ul>
                </li>
              );
            })}
          </ol>
        </div>
      )}
    </section>
  );
}

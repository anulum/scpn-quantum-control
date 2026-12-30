// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SCPN Quantum Control — explicit source result import and read-only projection

import { useEffect, useId, useRef, useState } from "react";
import type { OwnedKernelOutcome } from "../../shared/workers/kernelProtocol";
import type { ExperimentPlan } from "../../shared/experiments/experimentPlan";
import { inspectAnalyseProducer, inspectKuramotoResult } from "../../shared/results/resultSources";
import { ResultRefusal } from "../../shared/results/resultModel";
import type { ResultSnapshot } from "../../shared/results/resultModel";
import { ResultInspector } from "./ResultInspector";
import { useDraftText } from "../../shared/drafts/draftStore";
import { KeptDraftNotice } from "../../shared/drafts/KeptDraftNotice";

/** Original source run supplied by the continuously mounted Workbench owner. */
export interface ResultLoaderProps {
  /** Original immutable plan, or no current source-bound plan. */ readonly plan?: ExperimentPlan | null;
  /** Original worker result, accepted only when disposed and bound to the plan. */ readonly outcome?: OwnedKernelOutcome | null;
}

/** An admitted producer result and the input that supplied its bytes. */
interface ImportedResult {
  readonly snapshot: ResultSnapshot;
  /** Name of the opened file, or null for the text area. */ readonly file: string | null;
}
/** What was decided about the current input. */
interface ImportDecision {
  readonly admitted: boolean;
  readonly message: string;
}
const undecided: ImportDecision = { admitted: false, message: "" };

/** Admit producer metadata before replacing a result; asynchronous stale imports cannot win. */
export function ResultLoader({ plan = null, outcome = null }: ResultLoaderProps) {
  const { text: json, write: setJson, restored } = useDraftText("result-producer", "");
  const [native, setNative] = useState<ResultSnapshot | null>(null),
    [imported, setImported] = useState<ImportedResult | null>(null);
  const [decision, setDecision] = useState(undecided),
    [runMessage, setRunMessage] = useState("");
  const [busy, setBusy] = useState(false);
  const [selectedFile, setSelectedFile] = useState<string | null>(null);
  const selectedFileId = useId();
  const generation = useRef(0),
    live = useRef(true);
  useEffect(() => {
    live.current = true;
    return () => {
      live.current = false;
      ++generation.current;
    };
  }, []);
  useEffect(() => {
    let current = true;
    setNative(null);
    setRunMessage("");
    if (plan !== null && outcome !== null) {
      void inspectKuramotoResult(plan, outcome)
        .then((result) => {
          if (current) setNative(result);
        })
        .catch((cause: unknown) => {
          if (current)
            setRunMessage(
              cause instanceof ResultRefusal
                ? cause.message
                : "Original run result unavailable; source and workspace retained.",
            );
        });
    }
    return () => {
      current = false;
    };
  }, [plan, outcome]);
  const isCurrent = (epoch: number) => live.current && generation.current === epoch;
  /**
   * Take a new input: a file by its name, or the text area.
   *
   * Reads and inspections of the earlier input are ignored when they finish, so they cannot release
   * the button themselves. It is released here, and the earlier decision is withdrawn.
   */
  const takeInput = (file: string | null) => {
    setBusy(false);
    setDecision(undecided);
    setSelectedFile(file);
    return ++generation.current;
  };
  const change = (text: string) => {
    takeInput(null);
    setJson(text);
  };
  const refuse = (message: string) => setDecision({ admitted: false, message });
  const inspect = async (text: string, file: string | null) => {
    const epoch = takeInput(file);
    setBusy(true);
    try {
      const snapshot = await inspectAnalyseProducer(text);
      if (isCurrent(epoch)) {
        setImported({ snapshot, file });
        setDecision({
          admitted: true,
          message: "Original producer metadata admitted; saved workspace unchanged.",
        });
      }
    } catch (cause: unknown) {
      if (isCurrent(epoch))
        refuse(
          cause instanceof ResultRefusal
            ? cause.message
            : "Producer result refused; previous result and saved workspace retained.",
        );
    } finally {
      if (isCurrent(epoch)) setBusy(false);
    }
  };
  // A file is read and inspected directly: tens of MiB in the text area take minutes to lay out.
  const open = (file: File) => {
    const epoch = takeInput(file.name);
    void file.text().then(
      (text) => {
        if (isCurrent(epoch)) void inspect(text, file.name);
      },
      () => {
        if (isCurrent(epoch))
          refuse("Producer file could not be read; previous result and saved workspace retained.");
      },
    );
  };
  return (
    <section aria-label="Source result inspector" className="qsp-workspace">
      <h4>Inspect original result values</h4>
      <p>
        The latest disposed local experiment is displayed with its original source. Paste or open an
        original executive analyse JSON export to inspect its producer-declared axes and raw values.
        This reads data locally and does not execute a script or submit a job.
      </p>
      {runMessage && <p role="status">{runMessage}</p>}
      {native === null && plan === null && (
        <p>
          No current local run result. Run an experiment explicitly in Experiments, or inspect an
          existing analyse export.
        </p>
      )}
      {native !== null && <ResultInspector key={native.sourceSha256} result={native} />}
      <label>
        Result producer JSON
        <textarea value={json} onChange={(event) => change(event.target.value)} />
      </label>
      <KeptDraftNotice
        restored={restored}
        field="Result producer JSON"
        discard={() => change("")}
      />
      <button
        type="button"
        disabled={busy || json === ""}
        onClick={() => {
          void inspect(json, null);
        }}
      >
        Inspect producer result
      </button>
      <label>
        Open a producer JSON file
        <input
          type="file"
          accept=".json,application/json"
          aria-describedby={selectedFile === null ? undefined : selectedFileId}
          onChange={(event) => {
            const file = event.target.files?.[0];
            if (file !== undefined) open(file);
            event.target.value = "";
          }}
        />
      </label>
      {selectedFile !== null && (
        <dl>
          <dt>Selected file</dt>
          <dd id={selectedFileId}>{selectedFile}</dd>
        </dl>
      )}
      <p role="status" aria-label="Result import status">
        {decision.message}
      </p>
      {imported !== null && (
        <>
          <p role="status" aria-label="Imported result state">
            {decision.admitted
              ? "The result below comes from the current input."
              : "The result below is an earlier one. The current input has no admitted result."}
          </p>
          <dl>
            <dt>Taken from</dt>
            <dd>{imported.file === null ? "Text area" : `File ${imported.file}`}</dd>
            <dt>Source SHA256</dt>
            <dd>{imported.snapshot.sourceSha256}</dd>
          </dl>
          <ResultInspector key={imported.snapshot.sourceSha256} result={imported.snapshot} />
        </>
      )}
    </section>
  );
}

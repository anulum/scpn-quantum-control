// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SCPN Quantum Control — actual result import and asynchronous source custody

import { Blob as DiskBlob, File as DiskFile } from "node:buffer";
import { createHash } from "node:crypto";
import { openAsBlob, readFileSync } from "node:fs";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, expect, it } from "vitest";
import { BuiltKernelWorker } from "../../../test-support/kernelWorker";
import { requirePresent } from "../../../test-support/requirePresent";
import { createOwnedKuramotoRun, instantiateKuramoto } from "../../shared/browser/kuramoto";
import {
  createLocalExperiment,
  readLocalExperiment,
} from "../../shared/experiments/experimentArchive";
import { prepareExperimentPlan } from "../../shared/experiments/experimentPlan";
import { localExperimentCodecs } from "../../shared/experiments/kuramotoArtifacts";
import { resultLimits } from "../../shared/results/resultModel";
import { inspectAnalyseProducer, inspectKuramotoResult } from "../../shared/results/resultSources";
import { ResultLoader } from "./ResultLoader";
import { expectKeptText } from "../../../test-support/keptText";

afterEach(cleanup);

const fixturePath = process.env["STUDIO_ANALYSE_RESULT_PATH"];
if (!fixturePath) throw new Error("Actual original CLI export required");
const json = readFileSync(fixturePath, "utf8");
const witnessHeading = { name: "Phase-cloud synchronisation witness" };
const admittedMessage = "Original producer metadata admitted; saved workspace unchanged.";
const unreadableMessage =
  "Producer file could not be read; previous result and saved workspace retained.";
const currentState = "The result below comes from the current input.";
const earlierState =
  "The result below is an earlier one. The current input has no admitted result.";

const digest = (text: string) => createHash("sha256").update(text).digest("hex");
const importStatus = () => screen.getByRole("status", { name: "Result import status" }).textContent;
const resultState = () => screen.getByRole("status", { name: "Imported result state" }).textContent;
const inspectButton = () => screen.getByRole("button", { name: "Inspect producer result" });
const shownDigest = () =>
  within(screen.getByRole("region", { name: "Result value inspector" })).getByText(/^[0-9a-f]{64}$/)
    .textContent;
const editText = (text: string) => {
  fireEvent.change(screen.getByLabelText("Result producer JSON"), { target: { value: text } });
};
const importText = (text: string) => {
  editText(text);
  fireEvent.click(inspectButton());
};
const openFile = (file: DiskFile | null) => {
  fireEvent.change(screen.getByLabelText("Open a producer JSON file"), {
    target: { files: file === null ? [] : [file] },
  });
};

/** A readable file with the given text. */
function producerFile(name: string, text = json): DiskFile {
  return new DiskFile([text], name, { type: "application/json" });
}

/**
 * A file on disk that was deleted after it was chosen, so that reading it fails.
 *
 * `readable` blanks come before the missing part. The more there are, the later the failure.
 */
async function withdrawnFile(name: string, readable = 0): Promise<DiskFile> {
  const folder = await mkdtemp(join(tmpdir(), "studio-producer-"));
  const path = join(folder, name);
  await writeFile(path, json);
  const content = await openAsBlob(path);
  if (!(content instanceof DiskBlob)) throw new Error("A file-backed blob is required");
  await rm(folder, { recursive: true });
  return new DiskFile([" ".repeat(readable), content], name, { type: "application/json" });
}

/** Wait until work that was started before this call has ended, by doing the same work twice. */
async function afterSame(work: () => Promise<unknown>): Promise<void> {
  await act(async () => {
    for (const _turn of [1, 2]) await work().catch(() => undefined);
  });
}

it("reads actual original CLI values through public controls and preserves the admitted result on refusal", async () => {
  render(<ResultLoader />);
  expect(inspectButton()).toMatchObject({ disabled: true });
  importText(json);
  await screen.findByRole("heading", witnessHeading);
  expect(screen.getByRole("table", { name: "Betti H0 raw values" }).textContent).toContain("0.125");
  expect(importStatus()).toBe(admittedMessage);
  importText("{");
  await waitFor(() => expect(importStatus()).toContain("previous result"));
  expect(screen.getByRole("heading", witnessHeading)).toBeTruthy();
  importText(
    json.replace(
      '"analysis_schema": "studio.sync-analysis.v1"',
      '"analysis_schema": "studio.sync-analysis.v2"',
    ),
  );
  await waitFor(() => expect(importStatus()).toContain("Unsupported"));
  expect(screen.getByRole("table", { name: "Betti H0 raw values" })).toBeTruthy();
});

it("withdraws the admission at an edit and marks the shown result as an earlier one", async () => {
  render(<ResultLoader />);
  importText(json);
  await screen.findByRole("heading", witnessHeading);
  expect(resultState()).toBe(currentState);
  editText("{}");
  expect(importStatus()).toBe("");
  expect(resultState()).toBe(earlierState);
  expect(screen.getByText("Text area")).toBeTruthy();
  expect(shownDigest()).toBe(digest(json));
  fireEvent.click(inspectButton());
  await waitFor(() => expect(importStatus()).not.toBe(""));
  expect(resultState()).toBe(earlierState);
  expect(shownDigest()).toBe(digest(json));
});

it.each(["", `${json}\n`])(
  "withdraws a refusal at an edit, before the new text is inspected (%#)",
  async (replacement) => {
    render(<ResultLoader />);
    importText("{");
    await waitFor(() => expect(importStatus()).toContain("refused"));
    editText(replacement);
    expect(importStatus()).toBe("");
    expect(screen.queryByRole("status", { name: "Imported result state" })).toBeNull();
    expect(inspectButton()).toMatchObject({ disabled: replacement === "" });
  },
);

it("returns to the current state when the edited text is inspected and admitted", async () => {
  render(<ResultLoader />);
  importText(json);
  await screen.findByRole("heading", witnessHeading);
  const newer = `${json}\n`;
  editText(newer);
  expect(resultState()).toBe(earlierState);
  fireEvent.click(inspectButton());
  await waitFor(() => expect(importStatus()).toBe(admittedMessage));
  expect(resultState()).toBe(currentState);
  expect(shownDigest()).toBe(digest(newer));
});

it("opens a producer JSON file and inspects it directly, without filling the text area", async () => {
  render(<ResultLoader />);
  openFile(null);
  expect(importStatus()).toBe("");
  openFile(producerFile("export.json"));
  await screen.findByRole("heading", witnessHeading);
  expect(importStatus()).toBe(admittedMessage);
  expect((screen.getByLabelText("Result producer JSON") as HTMLTextAreaElement).value).toBe("");
});

it("names the selected file and keeps the origin of its result after an edit", async () => {
  render(<ResultLoader />);
  const input = screen.getByLabelText("Open a producer JSON file");
  const description = () => {
    const id = input.getAttribute("aria-describedby");
    return id === null ? null : requirePresent(document.getElementById(id)).textContent;
  };
  expect(description()).toBeNull();
  openFile(producerFile("export.json"));
  expect(description()).toBe("export.json");
  await screen.findByRole("heading", witnessHeading);
  expect(description()).toBe("export.json");
  expect(resultState()).toBe(currentState);
  expect(screen.getByText("File export.json")).toBeTruthy();
  editText("{}");
  expect(description()).toBeNull();
  expect(resultState()).toBe(earlierState);
  expect(screen.getByText("File export.json")).toBeTruthy();
  expect(shownDigest()).toBe(digest(json));
});

it("keeps the decision when the file dialogue is cancelled", async () => {
  render(<ResultLoader />);
  openFile(producerFile("export.json"));
  await screen.findByRole("heading", witnessHeading);
  openFile(null);
  expect(importStatus()).toBe(admittedMessage);
  expect(resultState()).toBe(currentState);
  expect(screen.getByText("export.json")).toBeTruthy();
});

it("keeps the previous result when a producer file cannot be read", async () => {
  render(<ResultLoader />);
  importText(json);
  await screen.findByRole("heading", witnessHeading);
  openFile(await withdrawnFile("withdrawn.json"));
  await waitFor(() => expect(importStatus()).toBe(unreadableMessage));
  expect(screen.getByText("withdrawn.json")).toBeTruthy();
  expect(resultState()).toBe(earlierState);
  expect(shownDigest()).toBe(digest(json));
});

/** Select an unreadable file while a text is inspected, and tell which of the two ended first. */
async function replaceInspection(blanks: number, readable: number) {
  const file = await withdrawnFile("withdrawn.json", readable);
  const text = json + " ".repeat(blanks);
  const bytes = new TextEncoder().encode(text);
  importText(text);
  expect(inspectButton()).toMatchObject({ disabled: true });
  openFile(file);
  // The inspection ends with the digest of these bytes, so the same digest tells when it is over.
  const inspection = crypto.subtle.digest("SHA-256", bytes).then(() => "inspection");
  const failure = waitFor(() => expect(importStatus()).toBe(unreadableMessage)).then(() => "file");
  const first = await Promise.race([inspection, failure]);
  await Promise.all([inspection, failure]);
  return first;
}

it.each([
  { ended: "file", blanks: 32 * 1024 * 1024, readable: 0 },
  { ended: "inspection", blanks: 0, readable: 32 * 1024 * 1024 },
])(
  "allows another inspection when an unreadable file replaced one and the $ended ended first",
  async ({ ended, blanks, readable }) => {
    // The sizes make this order likely. A busy host may turn it round; larger sizes then follow.
    let first = "";
    for (let scale = 1; first !== ended; scale *= 2) {
      cleanup();
      render(<ResultLoader />);
      const most = resultLimits.importBytes - json.length;
      first = await replaceInspection(Math.min(blanks * scale, most), readable * scale);
      expect(inspectButton()).toMatchObject({ disabled: false });
      expect(importStatus()).toBe(unreadableMessage);
      expect(screen.queryByRole("heading", witnessHeading)).toBeNull();
    }
    editText(json);
    fireEvent.click(inspectButton());
    await waitFor(() => expect(importStatus()).toBe(admittedMessage));
    expect(shownDigest()).toBe(digest(json));
  },
);

it("keeps a newer inspection busy when the file it replaced cannot be read", async () => {
  render(<ResultLoader />);
  const file = await withdrawnFile("withdrawn.json");
  const newest = json + " ".repeat(32 * 1024 * 1024);
  openFile(file);
  importText(newest);
  await afterSame(() => file.text());
  // Undecided means that the newest inspection still runs, and the button must wait for it.
  expect(["", admittedMessage]).toContain(importStatus());
  expect(inspectButton()).toMatchObject({ disabled: importStatus() === "" });
  await waitFor(() => expect(importStatus()).toBe(admittedMessage));
  expect(inspectButton()).toMatchObject({ disabled: false });
  expect(shownDigest()).toBe(digest(newest));
});

it("ignores a file read that finishes after a newer import, whether it succeeds or fails", async () => {
  render(<ResultLoader />);
  const late = producerFile("late.json", "{");
  const failing = await withdrawnFile("failing.json");
  openFile(late);
  openFile(failing);
  importText(json);
  await waitFor(() => expect(importStatus()).toBe(admittedMessage));
  await afterSame(() => late.text());
  await afterSame(() => failing.text());
  expect(importStatus()).toBe(admittedMessage);
  expect(resultState()).toBe(currentState);
  expect(screen.queryByText("failing.json")).toBeNull();
  expect(shownDigest()).toBe(digest(json));
});

it("writes no state when a file read finishes after unmount", async () => {
  for (const file of [producerFile("read.json"), await withdrawnFile("failed.json")]) {
    const view = render(<ResultLoader />);
    openFile(file);
    view.unmount();
    await afterSame(() => file.text());
    expect(view.container.textContent).toBe("");
  }
});

it("retains newest actual source bytes when an older real digest completion arrives later", async () => {
  render(<ResultLoader />);
  const older = json + " ".repeat(16 * 1024 * 1024);
  importText(older);
  expect(inspectButton()).toMatchObject({ disabled: true });
  const newer = `${json}\n`;
  importText(newer);
  await waitFor(() => expect(importStatus()).toBe(admittedMessage));
  expect(shownDigest()).toBe(digest(newer));
  await afterSame(() => inspectAnalyseProducer(older));
  expect(importStatus()).toBe(admittedMessage);
  expect(shownDigest()).toBe(digest(newer));
});

/** A producer record that is refused only after its bytes were hashed. */
function lateRefusal(): string {
  const record = JSON.parse(json) as {
    result: { outputs: { inspection: { panels: unknown[] } } };
  };
  record.result.outputs.inspection.panels = [];
  return JSON.stringify(record);
}

it("ignores late real completion and late refusal after unmount without a state write", async () => {
  for (const text of [json, lateRefusal()]) {
    const view = render(<ResultLoader />);
    importText(text);
    view.unmount();
    await afterSame(() => inspectAnalyseProducer(text));
    expect(view.container.textContent).toBe("");
  }
});

it("ignores an older failed import after current text changes while retaining the original result", async () => {
  render(<ResultLoader />);
  importText(json);
  await screen.findByRole("heading", witnessHeading);
  const refused = lateRefusal();
  await expect(inspectAnalyseProducer(refused)).rejects.toThrow();
  importText(refused);
  editText("current unsent text");
  await afterSame(() => inspectAnalyseProducer(refused));
  expect(screen.getByRole("heading", witnessHeading)).toBeTruthy();
  expect(importStatus()).toBe("");
  expect(resultState()).toBe(earlierState);
  expect(inspectButton()).toMatchObject({ disabled: false });
});

/** Use a genuinely executed stationary native source for lifecycle fault companions. */
async function nativeRun() {
  const wasmPath = process.env["STUDIO_EXPERIMENT_WASM_PATH"];
  if (!wasmPath) throw new Error("Actual original WASM required");
  const kernel = await instantiateKuramoto(new Uint8Array(readFileSync(wasmPath)));
  const archive = await createLocalExperiment(
    kernel,
    { mode: "mean-field", omega: [0, 0], theta0: [0, 0], coupling: 0, dt: 0.125, steps: 2 },
    "stationary native oracle",
    localExperimentCodecs,
    "native test runtime",
  );
  const source = await readLocalExperiment(archive.json, localExperimentCodecs),
    plan = await prepareExperimentPlan(source, kernel);
  const handle = createOwnedKuramotoRun({
    runId: crypto.randomUUID(),
    revisionHash: plan.revisionHash,
    planHash: plan.planHash,
    buildFingerprint: plan.buildFingerprint,
    request: plan.request,
    wasmBytes: plan.wasmBytes,
    bounds: plan.bounds,
    resourcePolicy: plan.policy,
    deadlineMs: plan.deadlineMs,
    workerFactory: () => new BuiltKernelWorker(),
  });
  const outcome = await handle.result;
  if (!outcome.ok) throw new Error(outcome.reason);
  const notFinite = {
    ...outcome,
    run: { ...outcome.run, orderParameter: new Float64Array([NaN, 1, 1]) },
  };
  return { archive, source, plan, outcome, notFinite };
}

it("presents a real disposed native run and honest mismatch/unexpected-source refusals without a new worker", async () => {
  const { archive, source, plan, outcome, notFinite } = await nativeRun();
  const started = BuiltKernelWorker.started;
  const rendered = render(<ResultLoader plan={plan} outcome={outcome} />);
  await screen.findByRole("heading", { name: "Original classical Kuramoto run" });
  expect(
    screen.getByRole("table", { name: "Original order parameter raw values" }).textContent,
  ).toContain("0.25");
  rendered.rerender(
    <ResultLoader
      plan={plan}
      outcome={{
        ok: false,
        code: "cancelled",
        reason: "injected terminal refusal",
        disposed: true,
      }}
    />,
  );
  await screen.findByText("Disposed current-source successful original run required");
  rendered.rerender(<ResultLoader plan={plan} outcome={notFinite} />);
  await screen.findByText("Original run result unavailable; source and workspace retained.");
  expect(BuiltKernelWorker.started).toBe(started);
  expect(BuiltKernelWorker.activeCount).toBe(0);
  expect(source.archive.preview.json).toBe(archive.json);
});

it("ignores stale native projection success and failure after changing the original source props", async () => {
  const { plan, outcome, notFinite } = await nativeRun();
  for (const late of [outcome, notFinite]) {
    const rendered = render(<ResultLoader plan={plan} outcome={late} />);
    // The projection has started and needs several digests. Its late result has no current source.
    rendered.rerender(<ResultLoader plan={null} outcome={null} />);
    await afterSame(() => inspectKuramotoResult(plan, late));
    expect(screen.queryByRole("heading", { name: "Original classical Kuramoto run" })).toBeNull();
    expect(
      screen.queryByText("Original run result unavailable; source and workspace retained."),
    ).toBeNull();
    rendered.unmount();
  }
});

it("keeps unfinished text for the next visit until it is discarded", () => {
  expectKeptText(<ResultLoader />, "Result producer JSON");
});

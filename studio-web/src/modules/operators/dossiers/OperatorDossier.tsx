// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SCPN Quantum Control — original operator review evidence

import { useEffect, useRef, useState } from "react";
import { flushSync } from "react-dom";
import example from "../../../../../data/studio/operator_review_dossier.json?raw";
import { writeJson } from "../../../shared/contracts/jsonTransport";
import { parseOperatorDossier, reviewDocument, reviewStatus } from "./operatorDossierModel";
import type { HumanReview, OperatorDossierSnapshot } from "./operatorDossierModel";
import { useDraftText } from "../../../shared/drafts/draftStore";
import { KeptDraftNotice } from "../../../shared/drafts/KeptDraftNotice";

function download(text: string, filename: string): void {
  const url = URL.createObjectURL(new Blob([text], { type: "text/plain;charset=utf-8" }));
  try {
    const link = document.createElement("a");
    link.href = url;
    link.download = filename;
    link.click();
  } finally {
    URL.revokeObjectURL(url);
  }
}

/** Display immutable source and record separate in-memory human review choices. */
export function OperatorDossier() {
  const { text: draft, write: setDraft, restored } = useDraftText("operator-dossier", "");
  const [snapshot, setSnapshot] = useState<OperatorDossierSnapshot | null>(null);
  const [receipt, setReceipt] = useState<{
    record: HumanReview;
    text: string;
    source: OperatorDossierSnapshot;
  } | null>(null);
  const review = receipt?.record ?? null;
  const [feedback, setFeedback] = useState<string[]>([]);
  const tail = useRef<Promise<void> | null>(null);
  const denial = useRef(0);
  const [error, setError] = useState<string | null>(null),
    [pending, setPending] = useState(false),
    [clean, setClean] = useState(false),
    [clock, setClock] = useState(() => new Date());
  const ticket = useRef(0),
    mounted = useRef(true);
  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
      ticket.current++;
    };
  }, []);
  useEffect(() => {
    if (snapshot === null) return;
    const interval = window.setInterval(() => setClock(new Date()), 250);
    return () => window.clearInterval(interval);
  }, [snapshot]);
  function change(value: string) {
    ticket.current++;
    setDraft(value);
    setClean(false);
    setError(null);
    setPending(false);
  }
  async function inspect(raw: string) {
    const current = ++ticket.current;
    setPending(true);
    setClean(false);
    setError(null);
    const result = await parseOperatorDossier(raw);
    if (!mounted.current || current !== ticket.current) return;
    setPending(false);
    if (!result.ok) {
      setError(result.message);
      return;
    }
    setSnapshot(result.value);
    setClean(true);
    setClock(new Date());
  }
  function decide(source: OperatorDossierSnapshot, choice: HumanReview["choice"]) {
    const click = new Date();
    const initial = reviewStatus(source, null, click);
    const current = ticket.current;
    const previous = tail.current;
    const label = choice === "denied" ? "Denial" : "Approval";
    const report = (message: string) => setFeedback((prior) => [...prior, label + message]);
    if (!previous) setFeedback([]);
    if (choice === "denied") {
      denial.current++;
      // Retract the previous export even for a second click in the same browser task.
      flushSync(() => setReceipt(null));
    }
    const generation = denial.current;
    if (
      !Number.isFinite(click.getTime()) ||
      initial === "not_yet_valid" ||
      (choice === "approved" && initial !== "pending")
    ) {
      setClock(click);
      report(" not recorded. Check source eligibility and time.");
      return;
    }
    const record = Object.freeze({
      dossierSha256: source.sha256,
      executionSha256: source.executionSha256,
      choice,
      recordedAt: `${click.toISOString().slice(0, 19)}Z`,
    });
    async function seal() {
      try {
        const text = await reviewDocument(record);
        if (!mounted.current) return;
        const now = new Date();
        setClock(now);
        if (current !== ticket.current) {
          report(" not recorded. The dossier draft changed.");
          return;
        }
        if (
          choice === "approved" &&
          (!(now.getTime() >= click.getTime()) || reviewStatus(source, null, now) !== "pending")
        ) {
          report(" not recorded. Check source eligibility and time.");
          return;
        }
        if (generation === denial.current) setReceipt({ record, text, source });
        report(
          generation === denial.current
            ? " recorded."
            : " sealed and superseded by a later denial.",
        );
      } catch {
        report(" not recorded. The review could not be sealed.");
      }
    }
    report(" requested.");
    const next = previous ? previous.then(seal) : seal();
    tail.current = next;
    void next.then(() => {
      if (tail.current === next) tail.current = null;
    });
  }
  const status =
    snapshot === null
      ? "no dossier"
      : !clean
        ? "draft changed"
        : reviewStatus(snapshot, review, clock);
  const eligibility = snapshot === null ? null : reviewStatus(snapshot, null, clock);
  const ready = snapshot !== null && clean && !pending && Number.isFinite(clock.getTime());
  const eligible = ready && eligibility === "pending";
  const canDeny = ready && eligibility !== "not_yet_valid";
  return (
    <section className="qsp-workspace" aria-label="Operator review dossier">
      <h3>Operator review dossier</h3>
      <p>
        Review the original deployment, exact payload, dated price and calibration. Human review
        grants no provider submission authority. Synthetic examples retain their source dates.
      </p>
      <label>
        Operator dossier JSON
        <textarea
          aria-label="Operator dossier JSON"
          value={draft}
          rows={6}
          spellCheck={false}
          onChange={(event) => change(event.target.value)}
        />
      </label>
      <KeptDraftNotice
        restored={restored}
        field="Operator dossier JSON"
        discard={() => change("")}
      />
      <button
        type="button"
        disabled={pending}
        onClick={() => {
          void inspect(draft);
        }}
      >
        {pending ? "Inspecting dossier…" : "Inspect operator dossier"}
      </button>
      <button
        type="button"
        onClick={() => {
          change(example);
          void inspect(example);
        }}
      >
        Open dossier example
      </button>
      <button
        type="button"
        disabled={snapshot === null}
        onClick={
          snapshot === null
            ? undefined
            : () => download(snapshot.dossierText, "operator-review-dossier.json")
        }
      >
        Export admitted dossier
      </button>
      <button
        type="button"
        disabled={snapshot === null}
        onClick={
          snapshot === null
            ? undefined
            : () => download(snapshot.script, "verify_operator_review.py")
        }
      >
        Export native verifier
      </button>
      <button
        type="button"
        disabled={!eligible}
        onClick={
          eligible && snapshot !== null
            ? () => {
                decide(snapshot, "approved");
              }
            : undefined
        }
      >
        Approve human review
      </button>
      <button
        type="button"
        disabled={!canDeny}
        onClick={canDeny ? () => decide(snapshot, "denied") : undefined}
      >
        Deny human review
      </button>
      <button
        type="button"
        disabled={receipt === null}
        onClick={
          receipt === null
            ? undefined
            : () =>
                download(
                  writeJson({ original_export: receipt.source.text, review_text: receipt.text }) +
                    "\n",
                  "operator-human-review.json",
                )
        }
      >
        Export human review
      </button>
      <p aria-label="Operator review status" role="status">
        {status}
      </p>
      <p role="status" aria-label="Human review actions">
        {feedback.join(" ")}
      </p>
      {snapshot !== null && (
        <p role="note" aria-label="Source eligibility">
          Source eligibility: {eligibility === "pending" ? "open for review" : eligibility}. Policy:{" "}
          {snapshot.policy.decision.allowed ? "allowed" : "refused"}.
        </p>
      )}
      {error !== null && <p role="alert">{error}</p>}
      {snapshot !== null && (
        <section aria-label="Admitted operator dossier">
          <p>
            Dossier SHA-256:{" "}
            <code role="note" aria-label="Admitted dossier identity">
              {snapshot.sha256}
            </code>
          </p>
          <p>
            Execution SHA-256:{" "}
            <code role="note" aria-label="Admitted execution identity">
              {snapshot.executionSha256}
            </code>
          </p>
          <dl aria-label="Original deployment plan">
            {Object.entries(snapshot.body["plan"] as Record<string, unknown>).map(
              ([key, value]) => (
                <div key={key}>
                  <dt>{key}</dt>
                  <dd>{writeJson(value)}</dd>
                </div>
              ),
            )}
          </dl>
          <dl aria-label="Original compiled payload">
            {Object.entries(snapshot.body["payload"] as Record<string, unknown>).map(
              ([key, value]) => (
                <div key={key}>
                  <dt>{key}</dt>
                  <dd>{writeJson(value)}</dd>
                </div>
              ),
            )}
          </dl>
          <p role="note" aria-label="Original backend profile">
            {writeJson(snapshot.body["profile"])}
          </p>
          <p role="note" aria-label="Original resolved settings">
            {writeJson(snapshot.body["settings"])}
          </p>
          <p role="note" aria-label="Original policy verdict">
            {writeJson(snapshot.body["policy_decision"])}
          </p>
          <p role="note" aria-label="Original price estimate">
            {snapshot.policy.decision.estimate === null ||
            snapshot.policy.decision.estimate["amount"] === null
              ? "unknown"
              : writeJson(snapshot.policy.decision.estimate)}
          </p>
          <p role="note" aria-label="Original calibration">
            {snapshot.body["calibration"] === null
              ? "unknown"
              : writeJson(snapshot.body["calibration"])}
          </p>
          <p>
            Source creation: <time>{String(snapshot.body["created_at"])}</time>. Exclusive expiry:{" "}
            <time>{String(snapshot.body["expires_at"])}</time>.
          </p>
          {review !== null && (
            <p role="note" aria-label="Original human review reference">
              {review.choice}: {review.dossierSha256}, recorded {review.recordedAt}
            </p>
          )}
        </section>
      )}
    </section>
  );
}

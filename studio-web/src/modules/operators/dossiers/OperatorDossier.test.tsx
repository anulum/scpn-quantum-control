// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SCPN Quantum Control — reachable immutable operator review dossier
import { requirePresent } from "../../../../test-support/requirePresent";
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import native from "../../../../../data/studio/operator_review_dossier.json?raw";
import OperationsView from "../OperationsView";
import { readJson, writeJson } from "../../../shared/contracts/jsonTransport";
import { canonicalDigest } from "../../../shared/contracts/canonical";
import { OperatorDossier } from "./OperatorDossier";
import { parseOperatorDossier } from "./operatorDossierModel";
import { expectKeptText } from "../../../../test-support/keptText";
afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.useRealTimers();
});
it("test_operator_review_dossiers_04: the public operations view exposes a review without a submit action", () => {
  render(<OperationsView />);
  expect(screen.getByRole("region", { name: "Operator review dossier" })).toBeTruthy();
  expect(screen.queryByRole("button", { name: /submit/i })).toBeNull();
});

function fixedTime(): void {
  vi.useFakeTimers({ toFake: ["Date"] });
  vi.setSystemTime(new Date("2026-10-04T12:00:00Z"));
}
async function changedExample(change: (body: Record<string, unknown>) => void): Promise<string> {
  type Wire = { schema: string; body: Record<string, unknown>; extensions: object; sha256: string };
  const wire = readJson(native) as Wire,
    source = readJson(String(wire.body["dossier_text"])) as Wire;
  change(source.body);
  for (const [field, identity, domain] of [
    ["plan", "plan_sha256", "execution_plan.v1"],
    ["profile", "profile_sha256", "backend_profile.v1"],
    ["settings", "settings_sha256", "resolved_settings.v1"],
    ["semantic_settings", "semantic_settings_sha256", "operator_review_settings.v1"],
    ["policy_decision", "policy_decision_sha256", "operator_policy_decision.v1"],
  ])
    source.body[requirePresent(identity)] = await canonicalDigest(
      requirePresent(domain),
      source.body[requirePresent(field)],
    );
  const keys = [
    "plan_sha256",
    "profile_sha256",
    "workload_sha256",
    "payload",
    "semantic_settings_sha256",
    "policy_decision_sha256",
    "calibration",
    "created_at",
    "expires_at",
  ];
  source.body["execution_sha256"] = await canonicalDigest(
    "studio.operator-review-execution.v1",
    Object.fromEntries(keys.map((key) => [key, source.body[key]])),
  );
  source.sha256 = await canonicalDigest(source.schema, {
    schema: source.schema,
    body: source.body,
    extensions: source.extensions,
  });
  wire.body["dossier_text"] = writeJson(source);
  wire.body["dossier_sha256"] = source.sha256;
  wire.sha256 = await canonicalDigest(wire.schema, {
    schema: wire.schema,
    body: wire.body,
    extensions: wire.extensions,
  });
  return writeJson(wire);
}
async function inspect(raw: string): Promise<void> {
  fireEvent.change(screen.getByLabelText("Operator dossier JSON"), { target: { value: raw } });
  fireEvent.click(screen.getByRole("button", { name: "Inspect operator dossier" }));
  await screen.findByLabelText("Admitted dossier identity");
  await waitFor(() =>
    expect(
      (screen.getByRole("button", { name: "Inspect operator dossier" }) as HTMLButtonElement)
        .disabled,
    ).toBe(false),
  );
}
const status = () => screen.getByLabelText("Operator review status").textContent;
const actions = () => screen.getByLabelText("Human review actions").textContent;
const disabled = (name: string) =>
  (screen.getByRole("button", { name }) as HTMLButtonElement).disabled;
/** Repeat the digests of an admission until those that a view started earlier have ended. */
async function digestsEnd(): Promise<void> {
  await act(async () => {
    for (let round = 0; round < 3; round++)
      expect((await parseOperatorDossier(native)).ok).toBe(true);
  });
}

it("test_operator_review_dossiers_01: changed execution invalidates review while malformed drafts retain original evidence", async () => {
  fixedTime();
  render(<OperatorDossier />);
  await inspect(native);
  const identity = screen.getByLabelText("Admitted dossier identity").textContent;
  fireEvent.click(screen.getByRole("button", { name: "Approve human review" }));
  await waitFor(() => expect(status()).toBe("approved"));
  expect(screen.getByLabelText("Original human review reference").textContent).toContain(identity);
  fireEvent.change(screen.getByLabelText("Operator dossier JSON"), { target: { value: "{}" } });
  expect(status()).toBe("draft changed");
  expect(disabled("Approve human review")).toBe(true);
  fireEvent.click(screen.getByRole("button", { name: "Inspect operator dossier" }));
  await screen.findByRole("alert");
  expect(screen.getByLabelText("Admitted dossier identity").textContent).toBe(identity);
  await inspect(
    await changedExample((body) => {
      const calibration = body["calibration"] as Record<string, unknown>;
      calibration["sha256"] = "d".repeat(64);
    }),
  );
  expect(status()).toBe("invalidated");
  expect(screen.getByLabelText("Original human review reference").textContent).toContain(identity);
});

it("test_operator_review_dossiers_02: denial, expiry and refused price remain distinct and observable", async () => {
  fixedTime();
  render(<OperatorDossier />);
  await inspect(native);
  expect(status()).toBe("pending");
  fireEvent.click(screen.getByRole("button", { name: "Deny human review" }));
  await waitFor(() => expect(status()).toBe("denied"));
  fireEvent.click(screen.getByRole("button", { name: "Approve human review" }));
  await waitFor(() => expect(status()).toBe("approved"));
  vi.setSystemTime(new Date("2026-10-05T00:00:00Z"));
  await waitFor(() => expect(status()).toBe("expired"));
  expect(disabled("Approve human review")).toBe(true);
  vi.setSystemTime(new Date("2026-10-04T12:00:00Z"));
  await inspect(
    await changedExample((body) => {
      const decision = body["policy_decision"] as Record<string, unknown>;
      decision["allowed"] = false;
      decision["reasons"] = ["price_unknown"];
      decision["estimate"] = null;
      body["calibration"] = null;
      delete ((body["plan"] as Record<string, unknown>)["parameters"] as Record<string, unknown>)[
        "calibration_ref"
      ];
    }),
  );
  expect(screen.getByLabelText("Original price estimate").textContent).toBe("unknown");
  expect(screen.getByLabelText("Original calibration").textContent).toBe("unknown");
  expect(disabled("Deny human review")).toBe(false);
  fireEvent.click(screen.getByRole("button", { name: "Deny human review" }));
  await waitFor(() => expect(status()).toBe("denied"));
  expect(screen.getByLabelText("Source eligibility").textContent).toContain("Policy: refused");
  expect(disabled("Approve human review")).toBe(true);
});

it("test_operator_review_dossiers_05: a display-only import preserves the original human source reference", async () => {
  fixedTime();
  render(<OperatorDossier />);
  fireEvent.click(screen.getByRole("button", { name: "Open dossier example" }));
  await screen.findByLabelText("Admitted dossier identity");
  fireEvent.click(screen.getByRole("button", { name: "Approve human review" }));
  await waitFor(() => expect(status()).toBe("approved"));
  const original = screen.getByLabelText("Original human review reference").textContent;
  await inspect(
    await changedExample((body) => {
      const settings = (body["settings"] as Record<string, unknown>)["body"] as Record<
        string,
        unknown
      >;
      for (const name of ["requested", "effective"])
        (settings[name] as Record<string, unknown>)["theme"] = "light";
    }),
  );
  expect(status()).toBe("approved");
  expect(screen.getByLabelText("Original human review reference").textContent).toBe(original);
});

it("pending genuine hash operations cannot accept a changed draft or update an unmounted view", async () => {
  fixedTime();
  const view = render(<OperatorDossier />);
  fireEvent.click(screen.getByRole("button", { name: "Open dossier example" }));
  expect(disabled("Inspecting dossier…")).toBe(true);
  fireEvent.change(screen.getByLabelText("Operator dossier JSON"), {
    target: { value: "newer draft" },
  });
  await digestsEnd();
  expect(status()).toBe("no dossier");
  expect(screen.queryByLabelText("Admitted dossier identity")).toBeNull();
  await inspect(native);
  fireEvent.click(screen.getByRole("button", { name: "Approve human review" }));
  fireEvent.change(screen.getByLabelText("Operator dossier JSON"), {
    target: { value: "changed while reviewing" },
  });
  await waitFor(() =>
    expect(actions()).toBe("Approval requested. Approval not recorded. The dossier draft changed."),
  );
  expect(screen.queryByLabelText("Original human review reference")).toBeNull();
  await inspect(native);
  fireEvent.click(screen.getByRole("button", { name: "Approve human review" }));
  view.unmount();
  const other = render(<OperatorDossier />);
  await digestsEnd();
  expect(status()).toBe("no dossier");
  expect(actions()).toBe("");
  fireEvent.click(screen.getByRole("button", { name: "Open dossier example" }));
  other.unmount();
  render(<OperatorDossier />);
  await digestsEnd();
  expect(status()).toBe("no dossier");
});

it("a clock crossing expiry during an actual review hash cannot record approval", async () => {
  fixedTime();
  render(<OperatorDossier />);
  await inspect(native);
  fireEvent.click(screen.getByRole("button", { name: "Approve human review" }));
  vi.setSystemTime(new Date("2026-10-05T00:00:00Z"));
  await waitFor(() =>
    expect(actions()).toBe(
      "Approval requested. Approval not recorded. Check source eligibility and time.",
    ),
  );
  expect(screen.queryByLabelText("Original human review reference")).toBeNull();
  await inspect(native);
  expect(status()).toBe("expired");
});

it("current expiry refuses a click before the periodic display timer catches up", async () => {
  fixedTime();
  render(<OperatorDossier />);
  await inspect(native);
  vi.setSystemTime(new Date("2026-10-05T00:00:00Z"));
  fireEvent.click(screen.getByRole("button", { name: "Approve human review" }));
  expect(screen.queryByLabelText("Original human review reference")).toBeNull();
});

it("test_operator_review_dossiers_03: downloads original native source, verifier and separately referenced review", async () => {
  fixedTime();
  // jsdom has no object addresses and follows no link. The browser journey reads the saved files.
  const exports: Blob[] = [];
  const revoked: string[] = [];
  vi.stubGlobal(
    "URL",
    class extends URL {
      static override createObjectURL(blob: Blob) {
        exports.push(blob);
        return "blob:review";
      }
      static override revokeObjectURL(url: string) {
        revoked.push(url);
      }
    },
  );
  const click = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {});
  try {
    render(<OperatorDossier />);
    expect(disabled("Export admitted dossier")).toBe(true);
    expect(disabled("Export native verifier")).toBe(true);
    expect(disabled("Export human review")).toBe(true);
    await inspect(native);
    fireEvent.click(screen.getByRole("button", { name: "Approve human review" }));
    await waitFor(() => expect(status()).toBe("approved"));
    const wire = readJson(native) as { body: { dossier_text: string; script: { source: string } } };
    for (const name of ["Export admitted dossier", "Export native verifier", "Export human review"])
      fireEvent.click(screen.getByRole("button", { name }));
    expect(requirePresent(exports[0]).size).toBe(
      new TextEncoder().encode(wire.body.dossier_text).length,
    );
    expect(requirePresent(exports[1]).size).toBe(
      new TextEncoder().encode(wire.body.script.source).length,
    );
    expect(requirePresent(exports[2]).size).toBeGreaterThan(
      new TextEncoder().encode(writeJson({ original_export: native })).length,
    );
    expect(click).toHaveBeenCalledTimes(3);
    expect(revoked).toEqual(["blob:review", "blob:review", "blob:review"]);
  } finally {
    vi.unstubAllGlobals();
  }
});

it("withdraws approval immediately and records denial across exclusive expiry", async () => {
  fixedTime();
  render(<OperatorDossier />);
  await inspect(native);
  fireEvent.click(screen.getByRole("button", { name: "Approve human review" }));
  await waitFor(() => expect(status()).toBe("approved"));
  expect(disabled("Export human review")).toBe(false);
  fireEvent.click(screen.getByRole("button", { name: "Deny human review" }));
  expect(disabled("Export human review")).toBe(true);
  expect(screen.queryByLabelText("Original human review reference")).toBeNull();
  vi.setSystemTime(new Date("2026-10-05T00:00:00Z"));
  await waitFor(() => expect(actions()).toBe("Denial requested. Denial recorded."));
  expect(status()).toBe("denied");
  expect(screen.getByLabelText("Source eligibility").textContent).toContain("expired");
  expect(disabled("Approve human review")).toBe(true);
  expect(disabled("Deny human review")).toBe(false);
  expect(disabled("Export human review")).toBe(false);
  fireEvent.click(screen.getByRole("button", { name: "Deny human review" }));
  await waitFor(() =>
    expect(screen.getByLabelText("Original human review reference").textContent).toContain(
      "2026-10-05T00:00:00Z",
    ),
  );
});

it("reports both choices when denial follows approval within one digest", async () => {
  fixedTime();
  render(<OperatorDossier />);
  await inspect(native);
  fireEvent.click(screen.getByRole("button", { name: "Approve human review" }));
  fireEvent.click(screen.getByRole("button", { name: "Deny human review" }));
  expect(disabled("Export human review")).toBe(true);
  const shown: (string | null)[] = [];
  const watch = new MutationObserver(() => shown.push(status()));
  watch.observe(screen.getByRole("region", { name: "Operator review dossier" }), {
    characterData: true,
    childList: true,
    subtree: true,
  });
  await waitFor(() => expect(status()).toBe("denied"));
  watch.disconnect();
  expect(shown).toContain("pending");
  expect(shown).not.toContain("approved");
  expect(actions()).toBe(
    "Approval requested. Denial requested. " +
      "Approval sealed and superseded by a later denial. Denial recorded.",
  );
});

it("keeps a failed denial visible without restoring the earlier approval", async () => {
  fixedTime();
  render(<OperatorDossier />);
  await inspect(native);
  fireEvent.click(screen.getByRole("button", { name: "Approve human review" }));
  await waitFor(() => expect(status()).toBe("approved"));
  // A record holds a year of four digits. A clock beyond them makes the seal refuse the choice.
  vi.setSystemTime(new Date("+010000-01-01T00:00:00Z"));
  fireEvent.click(screen.getByRole("button", { name: "Deny human review" }));
  await waitFor(() =>
    expect(actions()).toBe(
      "Denial requested. Denial not recorded. The review could not be sealed.",
    ),
  );
  expect(disabled("Export human review")).toBe(true);
  expect(screen.queryByLabelText("Original human review reference")).toBeNull();
  vi.setSystemTime(new Date("2026-10-04T12:00:00Z"));
  await waitFor(() => expect(status()).toBe("pending"));
  fireEvent.click(screen.getByRole("button", { name: "Deny human review" }));
  await waitFor(() => expect(status()).toBe("denied"));
});

it("keeps the denial click time when the clock steps back during hashing", async () => {
  fixedTime();
  render(<OperatorDossier />);
  await inspect(native);
  expect(screen.getByLabelText("Source eligibility").textContent).toContain("open for review");
  fireEvent.click(screen.getByRole("button", { name: "Approve human review" }));
  await waitFor(() => expect(status()).toBe("approved"));
  fireEvent.click(screen.getByRole("button", { name: "Deny human review" }));
  vi.setSystemTime(new Date("2026-10-04T11:59:59.999Z"));
  await waitFor(() => expect(actions()).toBe("Denial requested. Denial recorded."));
  expect(status()).toBe("not_yet_valid");
  const reference = screen.getByLabelText("Original human review reference").textContent;
  expect(reference).toContain("denied:");
  expect(reference).toContain("2026-10-04T12:00:00Z");
  expect(disabled("Export human review")).toBe(false);
  vi.setSystemTime(new Date("2026-10-04T12:00:00Z"));
  await waitFor(() => expect(status()).toBe("denied"));
});

it("keeps unfinished text for the next visit until it is discarded", () => {
  expectKeptText(<OperatorDossier />, "Operator dossier JSON");
});

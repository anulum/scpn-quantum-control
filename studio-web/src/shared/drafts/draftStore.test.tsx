// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// scpn-quantum-control — tests of the unfinished text of one workbench

import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { createDraftStore, DraftProvider, useDraftText } from "./draftStore";
import type { DraftStore } from "./draftStore";
import { KeptDraftNotice } from "./KeptDraftNotice";

afterEach(cleanup);

function Field({ original = "start", disabled }: { original?: string; disabled?: boolean }) {
  const { text, write, restored } = useDraftText("field", original);
  return (
    <>
      <label>
        Text
        <input value={text} onChange={(event) => write(event.target.value)} />
      </label>
      <KeptDraftNotice
        restored={restored}
        field="Text"
        discard={() => write(original)}
        {...(disabled === undefined ? {} : { disabled })}
      />
    </>
  );
}
const input = () => screen.getByRole("textbox", { name: "Text" });
const type = (value: string) => fireEvent.change(input(), { target: { value } });
const discard = () => screen.queryByRole("button", { name: "Discard kept Text" });
/** Open the field in a new view of the same workbench. */
function visit(store: DraftStore, props: Parameters<typeof Field>[0] = {}) {
  cleanup();
  render(
    <DraftProvider value={store}>
      <Field {...props} />
    </DraftProvider>,
  );
}

describe("draft store", () => {
  it("returns a text only for its field and for the original it began from", () => {
    const store = createDraftStore();
    expect(store.read("a", "")).toBeNull();
    store.keep("a", "", '{"unfinished": ');
    store.keep("b", "graph 1", "");
    expect(store.read("a", "")).toBe('{"unfinished": ');
    expect(store.read("b", "graph 1")).toBe("");
    expect(store.read("b", "graph 2")).toBeNull();
    store.keep("a", "", "žltý kôň 🐎");
    expect(store.read("a", "")).toBe("žltý kôň 🐎");
    store.forget("a");
    store.forget("never kept");
    expect(store.read("a", "")).toBeNull();
    expect(store.read("b", "graph 1")).toBe("");
  });

  it("keeps two workbenches apart", () => {
    const [left, right] = [createDraftStore(), createDraftStore()];
    left.keep("a", "", "left");
    expect(right.read("a", "")).toBeNull();
  });
});

describe("a field of a view", () => {
  it("comes back with the exact text and says that it did", () => {
    const store = createDraftStore();
    visit(store);
    expect(input()).toHaveProperty("value", "start");
    type("start of something");
    expect(discard()).toBeNull();
    visit(store);
    expect(input()).toHaveProperty("value", "start of something");
    expect(screen.getByText(/Text shows the text it held when you left this view/)).toBeTruthy();
    type("start of something else");
    visit(store);
    expect(input()).toHaveProperty("value", "start of something else");
  });

  it("comes back empty when it was emptied, and with the original when that was typed again", () => {
    const store = createDraftStore();
    visit(store);
    type("");
    visit(store);
    expect(input()).toHaveProperty("value", "");
    expect(discard()).not.toBeNull();
    type("start");
    expect(discard()).toBeNull();
    visit(store);
    expect(input()).toHaveProperty("value", "start");
    expect(discard()).toBeNull();
  });

  it("gives the kept text up on request, unless the field is locked", () => {
    const store = createDraftStore();
    store.keep("field", "start", "kept");
    visit(store, { disabled: true });
    expect(discard()).toHaveProperty("disabled", true);
    visit(store);
    fireEvent.click(discard() as HTMLElement);
    expect(input()).toHaveProperty("value", "start");
    expect(discard()).toBeNull();
    visit(store);
    expect(input()).toHaveProperty("value", "start");
  });

  it("starts from a new original when the old one is gone", () => {
    const store = createDraftStore();
    visit(store, { original: "first" });
    type("first, changed");
    visit(store, { original: "second" });
    expect(input()).toHaveProperty("value", "second");
    visit(store, { original: "first" });
    expect(input()).toHaveProperty("value", "first, changed");
  });

  it("forgets its text with the view outside a workbench", () => {
    const view = render(<Field />);
    type("typed");
    expect(input()).toHaveProperty("value", "typed");
    type("start");
    type("typed");
    view.unmount();
    render(<Field />);
    expect(input()).toHaveProperty("value", "start");
    expect(discard()).toBeNull();
  });
});

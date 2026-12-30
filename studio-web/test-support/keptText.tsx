// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SCPN Quantum Control Studio — one view, left with unfinished text and opened again

import { fireEvent, render, screen } from "@testing-library/react";
import type { ReactElement } from "react";
import { expect } from "vitest";
import { createDraftStore, DraftProvider } from "../src/shared/drafts/draftStore";

const unfinished = '{"unfinished": "žltý kôň 🐎",';

/**
 * Type into a view, close it, open it again in the same workbench and give the kept text up.
 *
 * @param view - The view as its module renders it.
 * @param name - Accessible name of its text field.
 * @param original - Text of the untouched field.
 */
export function expectKeptText(view: ReactElement, name: string, original = ""): void {
  const drafts = createDraftStore();
  const open = () => render(<DraftProvider value={drafts}>{view}</DraftProvider>);
  const field = () => screen.getByRole("textbox", { name });
  const discard = { name: `Discard kept ${name}` };
  const first = open();
  expect(field()).toHaveProperty("value", original);
  fireEvent.change(field(), { target: { value: unfinished } });
  expect(screen.queryByRole("button", discard)).toBeNull();
  first.unmount();

  const second = open();
  expect(field()).toHaveProperty("value", unfinished);
  fireEvent.click(screen.getByRole("button", discard));
  expect(field()).toHaveProperty("value", original);
  expect(screen.queryByRole("button", discard)).toBeNull();
  second.unmount();
}

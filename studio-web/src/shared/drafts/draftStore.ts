// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// scpn-quantum-control — unfinished text that outlives the view it was typed in

import { createContext, useContext, useState } from "react";

/**
 * The unfinished text of one workbench, at most one text for each field.
 *
 * It lives in the memory of the page. Nothing reaches the browser storage, the address or the
 * saved workspace, and a reload forgets it.
 */
export interface DraftStore {
  /**
   * Return the text a field was left with.
   *
   * @param field - Name of the field, the same at every visit.
   * @param original - The text the field starts from now.
   * @returns The kept text, or null when there is none or it began from another original.
   */
  readonly read: (field: string, original: string) => string | null;
  /** Keep a field's text, an empty one too, with the original it began from. */
  readonly keep: (field: string, original: string, text: string) => void;
  /** Forget a field's text, for example after it was saved. */
  readonly forget: (field: string) => void;
}

/**
 * Create the draft store of one workbench.
 *
 * @returns A store that keeps no text yet.
 */
export function createDraftStore(): DraftStore {
  const kept = new Map<string, { readonly original: string; readonly text: string }>();
  return Object.freeze({
    read: (field: string, original: string) => {
      const draft = kept.get(field);
      return draft !== undefined && draft.original === original ? draft.text : null;
    },
    keep: (field: string, original: string, text: string) => {
      kept.set(field, Object.freeze({ original, text }));
    },
    forget: (field: string) => {
      kept.delete(field);
    },
  });
}

/** Outside a workbench a field forgets its text with its view. */
const forgetful: DraftStore = Object.freeze({
  read: () => null,
  keep: () => {},
  forget: () => {},
});
const DraftContext = createContext<DraftStore>(forgetful);
/** Supplies one workbench's store to every view below it. */
export const DraftProvider = DraftContext.Provider;

/**
 * Return the workbench's draft store.
 *
 * @returns The store; outside a workbench, one that keeps nothing.
 */
export function useDraftStore(): DraftStore {
  return useContext(DraftContext);
}

/** The text of one field and what the workbench kept of it. */
export interface DraftText {
  /** The text shown in the field. */ readonly text: string;
  /** Show a new text and keep it for the next visit. */ readonly write: (text: string) => void;
  /** Whether the field opened with a kept text and still differs from its original. */ readonly restored: boolean;
}

/**
 * Hold the text of a field that starts from the same original at every visit.
 *
 * @param field - Name of the field, unique in the workbench.
 * @param original - The text of an untouched field.
 * @returns The text, its writer and whether it was restored.
 */
export function useDraftText(field: string, original: string): DraftText {
  const drafts = useDraftStore();
  const [kept] = useState(() => drafts.read(field, original));
  const [text, setText] = useState(kept ?? original);
  return {
    text,
    write: (next: string) => {
      // The original text is not unfinished: the next visit starts from it again.
      if (next === original) drafts.forget(field);
      else drafts.keep(field, original, next);
      setText(next);
    },
    restored: kept !== null && text !== original,
  };
}

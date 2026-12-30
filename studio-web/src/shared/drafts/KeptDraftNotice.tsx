// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// scpn-quantum-control — says that a field shows text from an earlier visit

/** What the notice says and how the text is given up. */
export interface KeptDraftNoticeProps {
  /** Whether the field shows kept text. */ readonly restored: boolean;
  /** Label of the field, as the reader sees it. */ readonly field: string;
  /** Put the original text back. */ readonly discard: () => void;
  /** Whether the field cannot be edited now. */ readonly disabled?: boolean;
}

/**
 * Tell the reader that a field kept its unfinished text, and offer the original back.
 *
 * @param props - The state of the field and its reset.
 * @returns The notice, or nothing for a field that opened with its original text.
 */
export function KeptDraftNotice({
  restored,
  field,
  discard,
  disabled = false,
}: KeptDraftNoticeProps) {
  if (!restored) return null;
  return (
    <p>
      {field} shows the text it held when you left this view. The text has not been checked again.{" "}
      <button type="button" disabled={disabled} onClick={discard}>
        Discard kept {field}
      </button>
    </p>
  );
}

// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SCPN Quantum Control Studio — how long a test waits before it counts as hanging

/** Ten minutes for a test or a hook. */
export const HANGING_TEST_MS = 600_000;
/** Five minutes for one wait inside a test, so that its own message is reported first. */
export const HANGING_WAIT_MS = 300_000;

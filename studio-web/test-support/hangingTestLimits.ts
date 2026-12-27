// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SCPN Quantum Control — time limits that only end a hanging component test

import { configure } from "@testing-library/react";
import { vi } from "vitest";

/**
 * Give every wait of the calling test file five minutes, and every test and hook ten.
 *
 * The limits only end a test that hangs. A busy host runs a passing test many times slower, so they
 * are no measure of the product. Call this before the file defines its tests and hooks: Vitest reads
 * the limit of a test when the test is defined. The wait is the shorter one, so its own message is
 * reported. Both settings end with the file.
 */
export function limitOnlyHangingTests(): void {
  configure({ asyncUtilTimeout: 300_000 });
  vi.setConfig({ testTimeout: 600_000, hookTimeout: 600_000 });
}

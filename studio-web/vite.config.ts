// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// scpn-quantum-control — studio-web Vite build (portal + MF remote)

/// <reference types="vitest/config" />
import { federation } from "@module-federation/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

import { moduleFederationConfig } from "./module-federation.config";
import { HANGING_TEST_MS } from "./test-support/hangingTestLimits";

export default defineConfig({
  plugins: [react(), federation({ ...moduleFederationConfig })],
  build: {
    target: "esnext",
    // The committed evidence artefacts live one level above this workspace;
    // Vite inlines them at build time so the served panel needs no API.
    assetsInlineLimit: 0,
  },
  server: {
    fs: {
      // Allow build-time imports of the committed repo artefacts.
      allow: [".."],
    },
  },
  test: {
    environment: "jsdom",
    globals: true,
    include: ["src/**/*.test.{ts,tsx}", "quality/**/*.test.ts"],
    includeSource: ["quality/wholeProgramReplay.ts"],
    // The limits only end a test that hangs. A busy host runs a passing test many times slower, so
    // they are no measure of the product; a budget under test stands in the test that measures it.
    testTimeout: HANGING_TEST_MS,
    hookTimeout: HANGING_TEST_MS,
    setupFiles: ["./test-support/setupHangingWaits.ts"],
    coverage: {
      provider: process.env["STUDIO_WORKSPACE_COVERAGE"] ? "custom" : "v8",
      ...(process.env["STUDIO_WORKSPACE_COVERAGE"]
        ? { customProviderModule: "./quality/workspaceProvider.ts" }
        : {}),
      include: ["src/**/*.{ts,tsx}"],
      exclude: ["src/main.tsx", "src/**/*.test.{ts,tsx}"],
      thresholds: {
        statements: 95,
        branches: 95,
        functions: 95,
        lines: 95,
      },
    },
  },
});

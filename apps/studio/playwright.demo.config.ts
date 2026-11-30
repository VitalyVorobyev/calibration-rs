import { defineConfig, devices } from "@playwright/test";
import { DEMO_PORT, DEMO_TOKEN } from "./e2e/demo/support";

/** Records the read-only demo (`bun run record:demo`): the real debug
 * `calibration-studio-server` over a calibrated copy of the `opencv_stereo`
 * sample (`scripts/demo-server.mjs`), read screen by screen by
 * `e2e/demo/record.spec.ts`, which writes `demo-data/`. Not part of the test
 * runs: it needs the Rust toolchain and, without the library's sample cache,
 * the network. */
export default defineConfig({
  testDir: "./e2e/demo",
  testMatch: "record.spec.ts",
  fullyParallel: false,
  workers: 1,
  reporter: [["list"]],
  use: {
    baseURL: `http://127.0.0.1:${DEMO_PORT}`,
    viewport: { width: 1440, height: 900 },
  },
  webServer: {
    command: `bun scripts/demo-server.mjs ${DEMO_PORT}`,
    url: `http://127.0.0.1:${DEMO_PORT}/api/health`,
    env: { STUDIO_DEMO_TOKEN: DEMO_TOKEN },
    // The first run may compile the server, build the frontend, download
    // the sample and calibrate it.
    timeout: 900_000,
    reuseExistingServer: !!process.env.STUDIO_DEMO_REUSE,
  },
  projects: [{ name: "chromium", use: { ...devices["Desktop Chrome"] } }],
});

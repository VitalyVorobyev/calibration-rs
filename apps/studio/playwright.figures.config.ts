import { defineConfig, devices } from "@playwright/test";

const FIGURES_PORT = 1437;

/** Takes the documentation's screenshots (`bun run build:demo`, then
 * `bun run figures`): the read-only demo build, `dist-demo/`, served by Vite
 * and photographed by `e2e/demo/figures.spec.ts`, which writes
 * `book/src/img/studio-*.png`. No Rust toolchain and no network. Not part of
 * the test runs. */
export default defineConfig({
  testDir: "./e2e/demo",
  testMatch: "figures.spec.ts",
  fullyParallel: false,
  workers: 1,
  reporter: [["list"]],
  use: {
    ...devices["Desktop Chrome"],
    baseURL: `http://127.0.0.1:${FIGURES_PORT}`,
    deviceScaleFactor: 1.25,
    colorScheme: "light",
  },
  webServer: {
    command: `bunx vite preview --mode demo --host 127.0.0.1 --port ${FIGURES_PORT} --strictPort`,
    url: `http://127.0.0.1:${FIGURES_PORT}`,
    reuseExistingServer: false,
    timeout: 30_000,
  },
});

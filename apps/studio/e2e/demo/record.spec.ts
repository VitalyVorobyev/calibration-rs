import { expect, test, type Page } from "@playwright/test";
import { realpathSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { Recorder } from "./recorder";
import { DEMO_TOKEN } from "./support";

/** Records the read-only demo: the app on the real server over the
 * calibrated `opencv_stereo` sample (`scripts/demo-server.mjs`), every
 * read-only screen, each camera and view where a screen shows one, every
 * camera's maps, the epipolar line of every feature, and the run's report.
 * Every reply is written to `demo-data/` (`recorder.ts`), with the project
 * at `/demo/samples/opencv_stereo`. Run with `bun run record:demo`. */

/** Playwright runs this file under Node, which this project does not type. */
declare const process: { cwd(): string };

/** The server's state folder (`scripts/demo-server.mjs`), made when the
 * server starts: read in the test, after it has. */
const STATE = join(tmpdir(), "calibration-studio-demo");
const OUT = join(process.cwd(), "demo-data");
const VIEWS = 13;
const CAMERAS = 2;
const enc = encodeURIComponent;

/** What the demo says about itself (`demo.json`): the sample and whose
 * images they are (the library's sample catalogue), and its project. */
const DEMO = {
  sample: {
    id: "opencv_stereo",
    title: "OpenCV's stereo sample",
    licence: "Apache-2.0",
    citation: "OpenCV, samples/data/left01–14 and right01–14",
    source_url:
      "https://github.com/opencv/opencv/tree/d195a5ad7eb52aafc3585e494a9af2dc06a3b111/samples/data",
  },
  /** What a visitor should know to read the numbers. */
  note: "OpenCV publishes no square size, so the board is declared with 1 m squares: lengths and distances are in board squares.",
  project: "/demo/samples/opencv_stereo",
};

let recorder: Recorder;
/** The project's folder as the server names it. */
let dir = "";

async function go(page: Page, address: string) {
  await page.goto(`/#/${address}?project=${enc(dir)}&run=run-001`);
  await recorder.idle();
}

async function press(page: Page, key: string) {
  await page.keyboard.press(key);
  await recorder.idle();
}

/** Every cell of the camera × view matrix (Dataset, Detect), with the
 * keys of its grid: down the first camera's column, up the next one's. */
async function everyMatrixCell(page: Page) {
  await page.getByRole("gridcell").first().click();
  await recorder.idle();
  for (let c = 0; c < CAMERAS; c += 1) {
    for (let v = 1; v < VIEWS; v += 1) await press(page, c % 2 ? "ArrowUp" : "ArrowDown");
    if (c + 1 < CAMERAS) await press(page, "ArrowRight");
  }
}

/** Click the toolbar button `name` (`next pose`, `next camera`). */
async function step(page: Page, name: string) {
  await page.getByRole("button", { name, exact: true }).first().click();
  await recorder.idle();
}

/** Every camera, and in each every view, of a viewer with a frame stepper
 * (both wrap around). */
async function everyFrame(page: Page) {
  for (let c = 0; c < CAMERAS; c += 1) {
    for (let v = 0; v < VIEWS; v += 1) await step(page, "next pose");
    await step(page, "next camera");
  }
}

/** Click camera `index` in the picker named `name`. */
async function pickCamera(page: Page, index: number, name = "Camera") {
  const group = page.getByRole("radiogroup", { name, exact: true });
  await group.getByText(`cam ${index}`, { exact: true }).click();
  await recorder.idle();
}

/** The centres of the feature dots drawn in the epipolar workspace's pane
 * A, in viewport pixels. */
async function featureDots(page: Page): Promise<[number, number][]> {
  return page.evaluate(() => {
    const panes = document.querySelectorAll("section .grid.grid-cols-2 > *");
    const pane = panes[0];
    if (!pane) return [];
    const seen = new Map<string, [number, number]>();
    for (const path of pane.querySelectorAll<SVGPathElement>("svg path")) {
      const svg = path.ownerSVGElement;
      const ctm = svg?.getScreenCTM();
      if (!ctm) continue;
      const d = path.getAttribute("d") ?? "";
      for (const m of d.matchAll(/M(-?[\d.]+) (-?[\d.]+)a(-?[\d.]+)/g)) {
        const r = Number(m[3]);
        const x = Number(m[1]) + r;
        const y = Number(m[2]);
        const key = `${Math.round(x)},${Math.round(y)}`;
        seen.set(key, [ctm.a * x + ctm.c * y + ctm.e, ctm.b * x + ctm.d * y + ctm.f]);
      }
    }
    return [...seen.values()];
  });
}

test("record the read-only demo", async ({ page, context }) => {
  test.setTimeout(3_600_000);
  const root = realpathSync(STATE);
  dir = `${root}/samples/opencv_stereo`;
  recorder = new Recorder([root, STATE]);
  recorder.attach(context);

  // The boot, the Library, the project opened from it.
  await page.goto(`/#token=${DEMO_TOKEN}`);
  await expect(page.getByRole("navigation", { name: "Screens" })).toBeVisible();
  await recorder.idle();
  await go(page, "library");

  // Dataset and Detect: every cell, Detect's other tabs.
  await go(page, "dataset");
  await everyMatrixCell(page);
  await go(page, "detect");
  await everyMatrixCell(page);
  for (const tab of [/^Rejected/, /^Detector/, /^Features/]) {
    await page.getByRole("tab", { name: tab }).click();
    await recorder.idle();
  }

  await go(page, "calibrate");

  // Inspect's viewers: the scene's views, every frame.
  await go(page, "inspect/scene");
  for (let v = 0; v < VIEWS; v += 1) await step(page, "next pose");
  await go(page, "inspect/frames");
  await everyFrame(page);
  // The per-camera tabs, each camera.
  for (const tab of ["parameters", "distortion", "residuals", "sigma"]) {
    await go(page, `inspect/${tab}`);
    for (let c = CAMERAS - 1; c >= 0; c -= 1) await pickCamera(page, c);
  }
  await go(page, "inspect/quality");

  // Epipolar: each view, both ways round, the line of every feature.
  await go(page, "inspect/epipolar");
  for (const a of [0, 1]) {
    await pickCamera(page, a, "Camera A");
    for (let v = 0; v < VIEWS; v += 1) {
      await step(page, "next pose");
      for (const [x, y] of await featureDots(page)) {
        await page.mouse.click(x, y);
        await recorder.idle(150);
      }
    }
  }

  await go(page, "inspect/depth");
  await go(page, "compare");
  await go(page, "device");

  // The report, from the run's menu.
  await go(page, "inspect/scene");
  const popup = context.waitForEvent("page");
  await page.getByRole("button", { name: "Actions for run-001" }).click();
  await page.getByRole("menuitem", { name: "Open report" }).click();
  const report = await popup;
  await report.waitForLoadState("load");
  await recorder.idle();

  recorder.write(OUT, { "demo.json": DEMO });
});

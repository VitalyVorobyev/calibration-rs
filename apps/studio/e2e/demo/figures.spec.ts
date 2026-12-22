import { expect, test, type Locator, type Page } from "@playwright/test";
import { readdirSync } from "node:fs";
import { join } from "node:path";

/** The documentation's screenshots, from the read-only demo build: the
 * project it opens is OpenCV's stereo sample (Apache-2.0), so the images may
 * be published. Run with `bun run figures` (`playwright.figures.config.ts`). */

/** Playwright runs this file under Node, which this project does not type. */
declare const process: { cwd(): string };

const OUT = join(process.cwd(), "..", "..", "book", "src", "img");
const PROJECT = encodeURIComponent("/demo/samples/opencv_stereo");

/** The recorded run's report, the one page of `demo-data/r/report/`. */
function reportPath(): string {
  const [name] = readdirSync(join(process.cwd(), "demo-data", "r", "report"));
  if (!name) throw new Error("figures: demo-data has no report");
  return `demo-data/r/report/${name}`;
}

async function open(page: Page, address: string) {
  await page.goto(`/#/${address}?project=${PROJECT}&run=run-001`);
  await expect(page.getByRole("combobox", { name: "Run" })).toContainText("run-001");
  await page.waitForLoadState("networkidle");
}

async function box(locator: Locator) {
  const found = await locator.boundingBox();
  if (!found) throw new Error("figures: an element of the figure is not visible");
  return found;
}

/** Save the page from the top of `first` to the bottom of `last`, with a
 * margin, as `studio-<name>.png`. */
async function shoot(page: Page, name: string, first: Locator, last: Locator) {
  const margin = 10;
  const a = await box(first);
  const b = await box(last);
  const x = Math.min(a.x, b.x) - margin;
  const y = a.y - margin;
  const right = Math.max(a.x + a.width, b.x + b.width) + margin;
  await page.screenshot({
    path: join(OUT, `studio-${name}.png`),
    animations: "disabled",
    clip: { x, y, width: right - x, height: b.y + b.height + margin - y },
  });
}

test("residual overlay", async ({ page }) => {
  await page.setViewportSize({ width: 1140, height: 800 });
  await open(page, "inspect/frames");
  await expect(page.locator("section svg").first()).toBeVisible();
  await page.mouse.move(0, 0);
  await shoot(
    page,
    "residuals",
    page.getByRole("tablist").first(),
    page.getByText("Reprojection error").first(),
  );
});

test("rig in 3D", async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 800 });
  await open(page, "inspect/scene");
  const canvas = page.locator("canvas").first();
  await expect(canvas).toBeVisible();
  await page.getByRole("button", { name: "All poses" }).click();
  // Orbit to the side, from an empty corner: a press on a board selects it.
  const view = await box(canvas);
  const x = view.x + view.width / 2;
  const y = view.y + view.height - 60;
  await page.mouse.move(x, y);
  await page.mouse.down();
  await page.mouse.move(x - 150, y, { steps: 10 });
  await page.mouse.up();
  await page.mouse.move(0, 0);
  // The orbit has inertia: let it settle.
  await page.waitForTimeout(1_500);
  // The canvas alone: the panels beside it name lengths in millimetres, and
  // the sample's board is declared with squares of 1.
  await shoot(page, "scene", canvas, canvas);
});

test("report figures", async ({ page }) => {
  await page.setViewportSize({ width: 1140, height: 1600 });
  await page.goto(`/${reportPath()}`);
  // The left camera's histogram, per-view errors and projection σ.
  const shown = ["Histogram of", "Mean reprojection", "Projection uncertainty"];
  const panels = page.locator("section.camera").first().locator(".panel");
  await panels.evaluateAll((elements, labels) => {
    for (const element of elements) {
      const label = element.querySelector("svg")?.getAttribute("aria-label") ?? "";
      if (!labels.some((start) => label.startsWith(start))) element.remove();
    }
  }, shown);
  await expect(panels).toHaveCount(shown.length);
  await shoot(page, "report", panels.first(), panels.last());
});

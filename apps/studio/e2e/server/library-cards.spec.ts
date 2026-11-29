import { expect, test } from "@playwright/test";
import { openLoggedIn, trackErrors } from "./support";

/** The Library's cards on the real server: the projects with a picture of
 * their dataset, the choice of cards or table remembered, and a Quick start
 * sample that is downloaded already (the server script seeds one, so no
 * network is needed) opening on the Dataset screen. */

test("lists the projects as cards with a preview, and remembers the table", async ({
  page,
}) => {
  const errors = trackErrors(page);
  await openLoggedIn(page);
  await page.goto("/#/library");
  const cards = page.getByRole("list", { name: "Projects" });
  const planar = cards.getByRole("listitem", { name: "planar-demo" });
  await expect(planar).toBeVisible();
  // The first image of its dataset, through the image resource.
  const image = planar.locator("img");
  await expect(image).toBeAttached();
  await expect
    .poll(() => image.evaluate((img: HTMLImageElement) => img.naturalWidth))
    .toBeGreaterThan(0);

  await page.getByRole("button", { name: "Table view" }).click();
  await expect(page.getByRole("table", { name: "Projects" })).toBeVisible();
  await page.reload();
  await expect(page.getByRole("table", { name: "Projects" })).toBeVisible();
  await page.getByRole("button", { name: "Cards view" }).click();
  await expect(cards).toBeVisible();
  expect(errors).toEqual([]);
});

test("opens a downloaded sample on the Dataset screen", async ({ page }) => {
  await openLoggedIn(page);
  await page.goto("/#/library");
  await page.getByText("Quick start samples").click();
  await expect(page.getByText("Downloaded", { exact: true })).toBeVisible();
  await page
    .getByRole("button", { name: "Open OpenCV chessboard · stereo pair" })
    .click();
  await expect(page).toHaveURL(/#\/dataset\?project=.*opencv_stereo/);
  await expect(page.getByRole("button", { name: "Project", exact: true })).toContainText(
    "OpenCV chessboard · stereo pair",
  );
});

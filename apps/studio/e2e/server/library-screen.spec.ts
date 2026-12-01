import { expect, test, type Page } from "@playwright/test";
import { command, libraryRoot, openLoggedIn, trackErrors } from "./support";

/** The Library screen and the New project and Import dialogs on the real
 * server and the fixture library: the projects by device type and device,
 * a project made of a folder of images (the library infers its layout), a
 * project opened from the Library, and an export imported as a run. */

/** Choose `folder` (a name under the library root) in the open path picker. */
async function pick(page: Page, title: string, root: string, folder: string) {
  const picker = page.getByRole("dialog", { name: title });
  await picker.getByRole("option", { name: root }).dblclick();
  await picker.getByRole("option", { name: new RegExp(`^${folder}`) }).click();
  await picker.getByRole("button", { name: "Choose", exact: true }).click();
  await expect(picker).toHaveCount(0);
}

test("lists the projects by device type and device, and searches them", async ({
  page,
}) => {
  const errors = trackErrors(page);
  await openLoggedIn(page);
  await page.goto("/#/library");
  await page.getByRole("button", { name: "Table view" }).click();
  const tree = page.getByRole("tree", { name: "Projects by device" });
  await expect(tree).toBeVisible();
  await expect(tree.getByRole("treeitem", { name: /Stereo-X1/ })).toBeVisible();
  await expect(
    tree.getByRole("treeitem", { name: /Bench cell 3 · SN-0042/ }),
  ).toBeVisible();
  await expect(tree.getByRole("treeitem", { name: /\(no device\)/ })).toBeVisible();

  // The latest run of each: its verdict in words and its RMS.
  const table = page.getByRole("table", { name: "Projects" });
  const second = table.getByRole("row", { name: /Second unit/ });
  await expect(second).toContainText("Fail");
  await expect(second).toContainText("1.958");

  await page.getByRole("searchbox", { name: "Search projects" }).fill("sn-0057");
  await expect(table.getByRole("row", { name: /Second unit/ })).toBeVisible();
  await expect(table.getByRole("row", { name: /Bench calibration/ })).toHaveCount(0);
  // The search is in the address, so a link reopens it.
  await expect(page).toHaveURL(/q=sn-0057/);
  expect(errors).toEqual([]);
});

test("opens a project from the Library on Inspect, and one with no run on Calibrate", async ({
  page,
  request,
}) => {
  await openLoggedIn(page);
  await page.goto("/#/library");
  await page.getByRole("button", { name: "Table view" }).click();
  const table = page.getByRole("table", { name: "Projects" });
  await table
    .getByRole("row", { name: /Bench calibration/ })
    .getByRole("button", { name: "Open" })
    .click();
  await expect(page).toHaveURL(/#\/inspect\/frames\?project=.*stereo-sn0042/);
  await expect(page.getByRole("button", { name: "Project", exact: true })).toContainText(
    "Bench calibration",
  );
  // The device is in the breadcrumb, from the project file.
  await expect(page.getByRole("navigation", { name: "Project" })).toContainText(
    "Stereo-X1",
  );

  await page.goto("/#/library");
  await table
    .getByRole("row", { name: /Four-camera cell/ })
    .getByRole("button", { name: "Open" })
    .click();
  await expect(page).toHaveURL(/#\/calibrate\?project=.*rig-four-cam/);
  const root = await libraryRoot(request);
  const { body } = await command(request, "recent_projects", {});
  expect((body as unknown as string[])[0]).toBe(`${root}/rig-four-cam`);
});

test("creates a project from a folder of images through the five steps", async ({
  page,
  request,
}) => {
  const errors = trackErrors(page);
  const root = await libraryRoot(request);
  await openLoggedIn(page);
  await page.goto("/#/library");
  await page.getByRole("button", { name: "New project" }).click();
  const dialog = page.getByRole("dialog", { name: "New project" });

  // 1. The folder: only read, its layout inferred.
  await dialog.getByRole("button", { name: /A folder of images/ }).click();
  await pick(page, "Pick the folder of images", root, "captures-pair");
  await expect(dialog.getByText("2 cameras, 2 to decide in the next step")).toBeVisible();
  await dialog.getByRole("button", { name: "Next" }).click();

  // 2. The layout: two cameras of four views as a matrix of thumbnails, and
  // the one thing the sniffer left open, asked in words.
  await expect(dialog.getByText("1 thing the layout does not say")).toBeVisible();
  await expect(
    dialog.getByRole("grid", { name: "First views of the new project" }),
  ).toBeVisible();
  await expect(dialog.getByRole("button", { name: "Next" })).toBeDisabled();
  await dialog.getByRole("button", { name: /Confirm: What are you calibrating/ }).click();
  await expect(dialog.getByRole("button", { name: "Next" })).toBeEnabled();
  await dialog.getByRole("button", { name: "Next" }).click();

  // 3. The target.
  await dialog.getByRole("spinbutton", { name: /rows/i }).first().fill("4");
  await dialog.getByRole("spinbutton", { name: /cols/i }).first().fill("5");
  // In millimetres: the manifest stores 0.02 m.
  await dialog
    .getByRole("spinbutton", { name: /^Square/ })
    .first()
    .fill("20");
  await dialog.getByRole("button", { name: "Next" }).click();

  // 4. The device (optional).
  await dialog.getByLabel("Device type").fill("Stereo-X1");
  await dialog.getByLabel("Device id").fill("SN-0777");
  await dialog.getByRole("button", { name: "Next" }).click();

  // 5. Name and place; nothing was written until now.
  await expect(dialog.getByLabel("Project name")).toHaveValue("captures-pair");
  const before = await command(request, "open_project", {
    dir: `${root}/Stereo-X1/captures-pair`,
  });
  expect(before.status).not.toBe(200);
  await dialog.getByRole("button", { name: "Create project" }).click();
  await expect(dialog).toHaveCount(0);

  const made = await command(request, "open_project", {
    dir: `${root}/Stereo-X1/captures-pair`,
  });
  expect(made.status).toBe(200);
  const spec = made.body.spec as { device: { id: string }; dataset: { root: string } };
  expect(spec.device.id).toBe("SN-0777");
  expect(spec.dataset.root).toBe("../../captures-pair");
  // It is in the Library, under its device.
  await page.goto("/#/library");
  const tree = page.getByRole("tree", { name: "Projects by device" });
  await expect(tree.getByRole("treeitem", { name: "SN-0777" })).toBeVisible();
  expect(errors).toEqual([]);
});

test("splits one camera's image into tiles in the Layout step", async ({
  page,
  request,
}) => {
  const errors = trackErrors(page);
  const root = await libraryRoot(request);
  await openLoggedIn(page);
  await page.goto("/#/library");
  await page.getByRole("button", { name: "New project" }).click();
  const dialog = page.getByRole("dialog", { name: "New project" });

  // One camera's folder of 96 × 72 px images.
  await dialog.getByRole("button", { name: /A folder of images/ }).click();
  const picker = page.getByRole("dialog", { name: "Pick the folder of images" });
  await picker.getByRole("option", { name: root }).dblclick();
  await picker.getByRole("option", { name: /^captures-pair/ }).dblclick();
  await picker.getByRole("option", { name: /^left/ }).click();
  await picker.getByRole("button", { name: "Choose", exact: true }).click();
  await expect(dialog.getByText(/^1 camera/)).toBeVisible();
  await dialog.getByRole("button", { name: "Next" }).click();

  // Three tiles side by side: three cameras in the preview, and the
  // workflow asked again rather than guessed.
  const tiles = dialog.getByRole("group", { name: "Tiles of cam0" });
  await expect(tiles.getByText("96 × 72 px")).toBeVisible();
  await tiles.getByRole("spinbutton", { name: "Number of tiles of cam0" }).fill("3");
  const matrix = dialog.getByRole("grid", { name: "First views of the new project" });
  for (const cam of ["cam0_0", "cam0_1", "cam0_2"]) {
    await expect(matrix.getByRole("columnheader", { name: cam })).toBeVisible();
  }
  await expect(dialog.getByRole("button", { name: "Next" })).toBeDisabled();
  // Stacked instead, and the workflow a rig.
  await tiles.getByRole("button", { name: "Stacked" }).click();
  await dialog.getByRole("combobox", { name: "What are you calibrating?" }).click();
  await page.getByRole("option", { name: "rig_extrinsics" }).click();
  await expect(dialog.getByRole("button", { name: "Next" })).toBeEnabled();
  await dialog.getByRole("button", { name: "Next" }).click();

  await dialog.getByRole("spinbutton", { name: /rows/i }).first().fill("4");
  await dialog.getByRole("spinbutton", { name: /cols/i }).first().fill("5");
  await dialog
    .getByRole("spinbutton", { name: /^Square/ })
    .first()
    .fill("20");
  await dialog.getByRole("button", { name: "Next" }).click();
  await dialog.getByRole("button", { name: /^(Next|Set later)$/ }).click();
  await dialog.getByRole("button", { name: "Create project" }).click();
  await expect(dialog).toHaveCount(0);

  // The manifest: each tile a camera reading the same files with its
  // region, paired by order.
  const made = await command(request, "open_project", { dir: `${root}/left` });
  expect(made.status).toBe(200);
  const manifest = (
    made.body.spec as {
      dataset: {
        manifest: {
          topology: string;
          pose_pairing: unknown;
          cameras: { id: string; images: unknown; roi_xywh?: number[] }[];
        };
      };
    }
  ).dataset.manifest;
  expect(manifest.topology).toBe("rig_extrinsics");
  expect(manifest.pose_pairing).toEqual({ kind: "by_index" });
  expect(manifest.cameras.map((c) => [c.id, c.roi_xywh])).toEqual([
    ["cam0_0", [0, 0, 96, 24]],
    ["cam0_1", [0, 24, 96, 24]],
    ["cam0_2", [0, 48, 96, 24]],
  ]);
  expect(new Set(manifest.cameras.map((c) => JSON.stringify(c.images))).size).toBe(1);
  expect(errors).toEqual([]);
});

test("drafts a robot pose file's columns from its header and asks only to confirm the convention", async ({
  page,
  request,
}) => {
  const errors = trackErrors(page);
  const root = await libraryRoot(request);
  await openLoggedIn(page);
  await page.goto("/#/library");
  await page.getByRole("button", { name: "New project" }).click();
  const dialog = page.getByRole("dialog", { name: "New project" });

  // Two cameras' images named by time, and a KUKA pose file `id,x,y,z,a,b,c`.
  await dialog.getByRole("button", { name: /A folder of images/ }).click();
  // A server's folders are its own: the picker says so instead of adding one.
  await expect(
    page
      .getByRole("dialog", { name: "Pick the folder of images" })
      .getByText("The server reads only the folders it was started with."),
  ).toBeVisible();
  await pick(page, "Pick the folder of images", root, "robot-pair");
  await expect(dialog.getByText("2 cameras, 4 to decide in the next step")).toBeVisible();
  await dialog.getByRole("button", { name: "Next" }).click();

  // The convention, pre-filled from the header and the values, confirmed
  // one question at a time.
  await expect(dialog.getByText("3 things the layout does not say")).toBeVisible();
  await expect(dialog.getByText(/read from the header of poses\.csv/)).toBeVisible();
  await expect(dialog.getByRole("button", { name: "Next" })).toBeDisabled();
  for (const question of [
    "What does each robot pose row hold?",
    "How is the robot rotation written?",
    "In which units are the robot translations?",
  ]) {
    await dialog.getByRole("button", { name: `Confirm: ${question}` }).click();
  }
  await expect(dialog.getByRole("button", { name: "Next" })).toBeEnabled();
  await dialog.getByRole("button", { name: "Next" }).click();

  // The target: a plain ring grid with its origin dots.
  await dialog.getByRole("radio", { name: "Ring grid" }).click();
  await dialog.getByRole("radio", { name: "Plain + origin dots" }).click();
  await expect(dialog.getByRole("radio", { name: "Plain + origin dots" })).toBeChecked();
  await expect(dialog.getByRole("switch", { name: /origin dots/i })).toHaveCount(0);
  await dialog.getByRole("button", { name: "Next" }).click();
  await dialog.getByRole("button", { name: /^(Next|Set later)$/ }).click();
  await dialog.getByRole("button", { name: "Create project" }).click();
  await expect(dialog).toHaveCount(0);

  const made = await command(request, "open_project", { dir: `${root}/robot-pair` });
  expect(made.status).toBe(200);
  const dataset = (
    made.body.spec as {
      dataset: {
        manifest: {
          robot_poses: unknown;
          pose_pairing: unknown;
          pose_convention: unknown;
          target: { kind: string; coding: unknown };
          _unresolved?: string[];
        };
      };
    }
  ).dataset.manifest;
  expect(dataset.robot_poses).toEqual({
    path: "poses.csv",
    format: "csv",
    columns: { pose_id: "id", tx: "x", ty: "y", tz: "z", rotation: ["a", "b", "c"] },
  });
  expect(dataset.pose_pairing).toEqual({ kind: "by_index" });
  expect(dataset.pose_convention).toEqual({
    transform: "t_base_tcp",
    rotation_format: "euler_zyx_deg",
    translation_units: "mm",
  });
  expect(dataset.target.kind).toBe("ringgrid");
  expect(dataset.target.coding).toEqual({ plain: { origin_dots: true } });
  expect(dataset._unresolved).toBeUndefined();
  expect(errors).toEqual([]);
});

test("refuses a project folder that already holds a project, keeping what was entered", async ({
  page,
  request,
}) => {
  const root = await libraryRoot(request);
  await openLoggedIn(page);
  await page.goto("/#/library");
  await page.getByRole("button", { name: "New project" }).click();
  const dialog = page.getByRole("dialog", { name: "New project" });
  await dialog.getByRole("button", { name: /An existing dataset manifest/ }).click();
  // The manifest of the old format's project: a bare manifest file.
  const picker = page.getByRole("dialog", { name: /Pick a dataset/ });
  await picker.getByRole("option", { name: root }).dblclick();
  await picker.getByRole("option", { name: /^rig-demo/ }).dblclick();
  await picker.getByRole("option", { name: /^dataset.json/ }).click();
  await picker.getByRole("button", { name: "Choose", exact: true }).click();
  await expect(dialog.getByText(/2 cameras/)).toBeVisible();
  for (let i = 0; i < 4; i++) {
    await dialog.getByRole("button", { name: /^(Next|Set later)$/ }).click();
  }
  // Into a folder that is a project already.
  await dialog
    .getByRole("textbox", { name: "Project folder" })
    .fill(`${root}/rig-four-cam`);
  await dialog.getByRole("button", { name: "Create project" }).click();
  await expect(dialog.getByText(/already holds a project/)).toBeVisible();
  await expect(dialog.getByLabel("Project name")).toHaveValue("rig-demo");
  await dialog.getByRole("button", { name: "Cancel" }).click();
  await page.getByRole("button", { name: "Discard" }).click();
});

test("imports an export as a run and opens it in Inspect", async ({ page, request }) => {
  const root = await libraryRoot(request);
  await openLoggedIn(page);
  await page.goto("/#/library");
  await page.getByRole("button", { name: "Import export" }).click();
  const dialog = page.getByRole("dialog", { name: "Import an export" });
  await dialog.getByLabel("Export file or run folder").fill(`${root}/vcal-run`);
  await dialog.getByRole("combobox", { name: "Project" }).click();
  await page.getByRole("option", { name: /Second unit/ }).click();
  await dialog.getByLabel("Run label").fill("vendor tool");
  await dialog.getByRole("button", { name: "Import", exact: true }).click();
  await expect(dialog.getByText(/Imported as run-002/)).toBeVisible();
  await dialog.getByRole("button", { name: "Open in Inspect" }).click();
  await expect(page).toHaveURL(/#\/inspect\/frames\?project=.*stereo-sn0057&run=run-002/);
  const runs = await command(request, "list_runs", { dir: `${root}/stereo-sn0057` });
  const list = runs.body as unknown as {
    id: string;
    notes: { label?: string };
    state: { kind: string; source: { kind: string } };
  }[];
  expect(list.map((r) => r.id)).toEqual(["run-001", "run-002"]);
  expect(list[1].notes.label).toBe("vendor tool");
  expect(list[1].state.source.kind).toBe("imported");
});

test("an export of another workflow is refused in the dialog, with the project still chosen", async ({
  page,
  request,
}) => {
  const root = await libraryRoot(request);
  await openLoggedIn(page);
  await page.goto("/#/library");
  await page.getByRole("button", { name: "Import export" }).click();
  const dialog = page.getByRole("dialog", { name: "Import an export" });
  await dialog.getByLabel("Export file or run folder").fill(`${root}/vcal-run`);
  await dialog.getByRole("combobox", { name: "Project" }).click();
  await page.getByRole("option", { name: /planar-demo/ }).click();
  await dialog.getByRole("button", { name: "Import", exact: true }).click();
  await expect(dialog.getByText(/does not belong to that project/)).toBeVisible();
  await expect(dialog.getByRole("combobox", { name: "Project" })).toContainText(
    "planar-demo",
  );
});

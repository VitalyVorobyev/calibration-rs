import { describe, expect, it } from "vitest";
import { curateConfig } from "./curate";
import { changedCounts, sheetTabs, tabUi } from "./sheet";
import planar from "./__fixtures__/config_form_planar_intrinsics.json";
import rigHandeyeLaser from "./__fixtures__/config_form_rig_handeye_laserline.json";

const planarUi = curateConfig(planar.schema, planar.default);
const rigUi = curateConfig(rigHandeyeLaser.schema, rigHandeyeLaser.default);

describe("sheetTabs", () => {
  it("makes a tab of each curated stage that has fields, in a fixed order", () => {
    expect(sheetTabs(planarUi).map((t) => t.id)).toEqual(["camera", "fix", "solver"]);
    expect(sheetTabs(rigUi).map((t) => t.id)).toEqual([
      "camera",
      "fix",
      "solver",
      "init",
      "other",
    ]);
  });

  it("puts the robust losses with the solver", () => {
    const solver = sheetTabs(planarUi).find((t) => t.id === "solver");
    expect(solver?.groups.map((g) => g.id)).toEqual(["loss", "solver"]);
    expect(solver?.fields).toEqual(
      expect.arrayContaining(["optimize.reprojection_loss", "solver"]),
    );
  });

  it("holds every claimed field in exactly one tab", () => {
    for (const ui of [planarUi, rigUi]) {
      const all = sheetTabs(ui).flatMap((t) => t.fields);
      const claimed = (ui.groups ?? []).flatMap((g) => g.fields);
      expect([...all].sort()).toEqual([...claimed].sort());
    }
  });
});

describe("tabUi", () => {
  it("shows the active tab's groups and hides every other tab's fields", () => {
    const tabs = sheetTabs(planarUi);
    const ui = tabUi(planarUi, tabs, "solver");
    expect(ui.groups?.map((g) => g.id)).toEqual(["loss", "solver"]);
    expect(ui.fields?.["camera.model"]?.hidden).toBe(true);
    expect(ui.fields?.["camera.fix"]?.hidden).toBe(true);
    expect(ui.fields?.["solver"]?.hidden).toBeUndefined();
    // The curated labels survive.
    expect(ui.fields?.["camera.model"]?.label).toBe("Camera model");
  });
});

describe("changedCounts", () => {
  const tabs = sheetTabs(planarUi);

  it("counts a changed path in the tab that holds it", () => {
    const counts = changedCounts(tabs, ["solver.max_iters", "camera.fix.k1"]);
    expect(counts.get("solver")).toBe(1);
    expect(counts.get("fix")).toBe(1);
    expect(counts.has("camera")).toBe(false);
  });

  it("finds a leaf under a claimed object, and an object over claimed leaves", () => {
    expect(changedCounts(tabs, ["camera.model.projection"]).get("camera")).toBe(1);
    expect(changedCounts(tabs, ["intrinsics_init"]).size).toBeGreaterThan(0);
  });

  it("is empty with no change", () => {
    expect(changedCounts(tabs, []).size).toBe(0);
  });
});

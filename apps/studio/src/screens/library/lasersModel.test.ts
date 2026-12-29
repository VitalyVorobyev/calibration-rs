import { describe, expect, it } from "vitest";
import { LASERS_DRAFT, laserViews } from "./__fixtures__/lasersFixtures";
import {
  countText,
  inDataFolder,
  isApexTable,
  isNotNumber,
  laserCount,
  lasersForm,
  lasersSpec,
  missing,
  parseApexTable,
  typedPattern,
  type ApexText,
  type LasersForm,
} from "./lasersModel";

const DRAFT = LASERS_DRAFT;
const APEXES: ApexText[] = [
  ["0", "60.5", "-8"],
  ["1.5", "61", "2"],
];
const form = (edit: Partial<LasersForm> = {}): LasersForm => ({
  ...lasersForm(DRAFT),
  ...edit,
});
/** The form with everything a project needs. */
const COMPLETE = form({
  apexes: APEXES,
  images: [form().images[0]!, { kind: "glob", pattern: "cam1/line_*.png" }],
});
const counts = (f: LasersForm, views = laserViews([20, 20])) =>
  DRAFT.cameras.map((_, i) => laserCount(DRAFT, f, views, i));

describe("the apex table", () => {
  const ids = ["cam0", "cam1"];

  it("reads one row per camera, whatever separates the numbers", () => {
    for (const text of [
      "0\t60.5\t-8\n1.5\t61\t2\n",
      "0, 60.5, -8\r\n1.5, 61, 2",
      "0;60.5;-8\n\n1.5 61 2",
    ]) {
      expect(parseApexTable(text, ids)).toEqual({ value: APEXES });
    }
  });

  it("goes by the cameras' ids where every row starts with one", () => {
    expect(parseApexTable("cam1 1.5 61 2\ncam0 0 60.5 -8", ids)).toEqual({
      value: APEXES,
    });
    expect(parseApexTable("cam1 1.5 61 2\ncam1 0 60.5 -8", ids)).toEqual({
      problem: "The pasted table names cam1 twice.",
    });
  });

  it("refuses a table that is not one row of three numbers per camera", () => {
    expect(parseApexTable("0 60.5 -8", ids)).toEqual({
      problem: "The pasted table has 1 row for 2 cameras.",
    });
    for (const second of [
      "1.5 61",
      "1.5 61 2 9",
      "1.5 61 two",
      "cam7 1.5 61 2",
      "1,5 61 2",
    ]) {
      expect(parseApexTable(`0 60.5 -8\n${second}`, ids)).toEqual({
        problem: `Row 2 of the pasted table is not x, y, z in numbers with a decimal point: “${second.replace(",", " ")}”.`,
      });
    }
  });

  it("tells a decimal comma from a number", () => {
    expect(["60,5", "60.5", " ", "-8"].map(isNotNumber)).toEqual([
      true,
      false,
      false,
      false,
    ]);
  });

  it("is told from one value", () => {
    expect(isApexTable(" 60.5\n")).toBe(false);
    expect(isApexTable("0\t60.5\t-8")).toBe(true);
  });
});

describe("the spec of the form", () => {
  it("is the draft's until something is changed", () => {
    expect(lasersSpec(DRAFT, form())).toEqual(DRAFT.spec);
  });

  it("carries the apexes in metres and the edited laser images", () => {
    const spec = lasersSpec(DRAFT, COMPLETE);
    expect(spec.config?.["laser_apexes_cam"]).toEqual([
      [0, 0.0605, -0.008],
      [0.0015, 0.061, 0.002],
    ]);
    expect(spec.dataset.manifest).toMatchObject({
      cameras: [
        { laser_images: { kind: "glob", pattern: "cam0/laser_*.png" } },
        { laser_images: { kind: "glob", pattern: "cam1/line_*.png" } },
      ],
    });
    const cleared = lasersSpec(DRAFT, form({ images: [typedPattern(" "), null] }));
    expect(JSON.stringify(cleared)).not.toContain("laser_images");
  });

  it("drops the shape alone, and with the bend", () => {
    const optimize = (over: Partial<LasersForm>) =>
      lasersSpec(DRAFT, form(over)).config?.["optimize"];
    expect(optimize({})).toHaveProperty("estimate_shape", true);
    expect(optimize({ shape: false })).toEqual({
      laser_residual_type: "line_dist_normalized",
      estimate_bend: true,
      laser_loss: { kind: "arctan", scale: 0.09 },
    });
    expect(optimize({ bend: false })).not.toHaveProperty("estimate_shape");
  });

  it("drops the bend and the loss that is only safe with it together", () => {
    const spec = lasersSpec(DRAFT, form({ bend: false }));
    expect(spec.config).toEqual({
      optimize: { laser_residual_type: "line_dist_normalized" },
    });
    // The draft is not edited in place.
    expect(DRAFT.spec.config?.["optimize"]).toHaveProperty("estimate_bend", true);
  });

  it("keeps naming the data folder when the project folder moves", () => {
    const moved = lasersSpec(DRAFT, form({ dir: "/data/lasers/unit-7" }));
    expect(moved.dataset.root).toBe("../../rig/images");
    expect(inDataFolder(moved).dataset.root).toBe(".");
  });
});

describe("the laser images' counts", () => {
  it("are the draft's until the library pairs them", () => {
    const at = (f: LasersForm, i: number) => countText(laserCount(DRAFT, f, null, i));
    expect(at(form(), 0)).toBe("20 of 20");
    expect(at(form(), 1)).toBe("none found");
    expect(at(COMPLETE, 1)).toBe("…");
  });

  it("are then the views each camera has a laser frame in", () => {
    const at = (views: ReturnType<typeof laserViews>) =>
      counts(COMPLETE, views).map(countText);
    expect(at(laserViews([20, 18]))).toEqual(["20 of 20", "18 of 20"]);
    expect(at(laserViews([20, 0]))).toEqual(["20 of 20", "none found"]);
    expect(at(laserViews([20, 20], [1, 1]))).toEqual([
      "20 of 20",
      "20 of 20, 2 unpaired",
    ]);
  });
});

describe("what is missing", () => {
  it("names the cameras without laser images and without an apex", () => {
    const f = form({ dir: " ", apexes: [APEXES[0]!, ["1", "", "x"]] });
    expect(missing(DRAFT, f, counts(f))).toBe(
      "Missing: a folder; laser images of cam1; x, y, z of the laser apex of cam1.",
    );
    expect(missing(DRAFT, COMPLETE, counts(COMPLETE))).toBeNull();
  });

  it("asks for the apexes only where the calibration needs them", () => {
    const flat = { ...COMPLETE, bend: false, apexes: form().apexes };
    expect(missing(DRAFT, flat, counts(flat))).toBeNull();
    const onTop = { ...DRAFT, laser_scatter: "cover_top" as const };
    expect(missing(onTop, flat, counts(flat))).toBeNull();
    const under = { ...DRAFT, laser_scatter: "pattern" as const };
    expect(missing(under, flat, counts(flat))).toContain("apex of cam0, cam1");
    // Half a table is a mistake, not an option.
    const half = { ...flat, apexes: [APEXES[0]!, form().apexes[1]!] };
    expect(missing(DRAFT, half, counts(half))).toContain("apex of cam1");
  });
});

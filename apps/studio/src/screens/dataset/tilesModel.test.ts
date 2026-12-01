import { describe, expect, it } from "vitest";
import type { CameraSource, ProjectViews } from "../../api/generated/types";
import {
  firstImage,
  groupOf,
  maxTiles,
  MAX_TILES,
  splitCameras,
  tileCameras,
  tileGroups,
  tileRois,
  type Roi,
} from "./tilesModel";

const strip: CameraSource = {
  id: "cam0",
  images: { kind: "glob", pattern: "strip/*.png" },
  laser_images: { kind: "glob", pattern: "laser/*.png" },
};
const other: CameraSource = {
  id: "side",
  images: { kind: "glob", pattern: "side/*.png" },
};

/** Every pixel of a `width` × `height` image is in exactly one of `rois`. */
function coverage(rois: Roi[], width: number, height: number): number[] {
  const hits = Array.from({ length: width * height }, () => 0);
  for (const [x, y, w, h] of rois) {
    for (let j = y; j < y + h; j++)
      for (let i = x; i < x + w; i++) hits[j * width + i]!++;
  }
  return [...new Set(hits)];
}

describe("tileRois", () => {
  it("splits side by side and stacked, the remainder to the first tiles", () => {
    expect(tileRois({ width: 100, height: 40 }, 3, "horizontal")).toEqual([
      [0, 0, 34, 40],
      [34, 0, 33, 40],
      [67, 0, 33, 40],
    ]);
    expect(tileRois({ width: 100, height: 40 }, 3, "vertical")).toEqual([
      [0, 0, 100, 14],
      [0, 14, 100, 13],
      [0, 27, 100, 13],
    ]);
    expect(tileRois({ width: 96, height: 72 }, 1, "horizontal")).toEqual([
      [0, 0, 96, 72],
    ]);
  });

  it("covers the image exactly, without gaps or overlaps", () => {
    for (const [w, h] of [
      [97, 13],
      [64, 64],
      [17, 31],
    ] as const) {
      for (let n = 1; n <= Math.min(MAX_TILES, w); n++) {
        expect(
          coverage(tileRois({ width: w, height: h }, n, "horizontal"), w, h),
        ).toEqual([1]);
      }
      for (let n = 1; n <= Math.min(MAX_TILES, h); n++) {
        expect(coverage(tileRois({ width: w, height: h }, n, "vertical"), w, h)).toEqual([
          1,
        ]);
      }
    }
  });

  it("refuses a count that leaves a tile empty", () => {
    expect(() => tileRois({ width: 4, height: 4 }, 5, "horizontal")).toThrow(RangeError);
    expect(() => tileRois({ width: 4, height: 4 }, 0, "vertical")).toThrow(RangeError);
    expect(() => tileRois({ width: 4, height: 4 }, 1.5, "vertical")).toThrow(RangeError);
    expect(maxTiles({ width: 4, height: 400 }, "horizontal")).toBe(4);
    expect(maxTiles({ width: 4, height: 400 }, "vertical")).toBe(MAX_TILES);
  });
});

describe("tileCameras", () => {
  it("names tile k <id>_k, keeping the files and setting each region", () => {
    const tiles = tileCameras(
      strip,
      { width: 96, height: 72 },
      3,
      "horizontal",
      new Set(),
    );
    expect(tiles).toEqual([
      { ...strip, id: "cam0_0", roi_xywh: [0, 0, 32, 72] },
      { ...strip, id: "cam0_1", roi_xywh: [32, 0, 32, 72] },
      { ...strip, id: "cam0_2", roi_xywh: [64, 0, 32, 72] },
    ]);
  });

  it("steps past ids other cameras have", () => {
    const tiles = tileCameras(
      strip,
      { width: 96, height: 72 },
      3,
      "horizontal",
      new Set(["cam0_1"]),
    );
    expect(tiles.map((c) => c.id)).toEqual(["cam0_0", "cam0_2", "cam0_3"]);
  });

  it("is one camera without a region for one tile", () => {
    const tiled = { ...strip, roi_xywh: [0, 0, 10, 10] as Roi };
    expect(
      tileCameras(tiled, { width: 96, height: 72 }, 1, "vertical", new Set()),
    ).toEqual([strip]);
  });
});

describe("tile groups and a split again", () => {
  const size = { width: 96, height: 72 };

  it("groups the cameras that read the same files, with their layout", () => {
    const tiled = splitCameras([other, strip], 1, size, 2, "vertical");
    expect(tiled.map((c) => c.id)).toEqual(["side", "cam0_0", "cam0_1"]);
    expect(tileGroups(tiled)).toEqual([
      { indices: [0], stem: "side", direction: null },
      { indices: [1, 2], stem: "cam0", direction: "vertical" },
    ]);
    expect(groupOf(tiled, 2).stem).toBe("cam0");
    // Regions edited into neither layout.
    const edited = tiled.map((c, i) =>
      i === 2 ? { ...c, roi_xywh: [10, 30, 50, 20] as Roi } : c,
    );
    expect(groupOf(edited, 1).direction).toBeNull();
  });

  it("splits again from the stem, and one tile restores the camera", () => {
    const two = splitCameras([strip, other], 0, size, 2, "horizontal");
    expect(two.map((c) => [c.id, c.roi_xywh])).toEqual([
      ["cam0_0", [0, 0, 48, 72]],
      ["cam0_1", [48, 0, 48, 72]],
      ["side", undefined],
    ]);
    const four = splitCameras(two, 1, size, 4, "vertical");
    expect(four.map((c) => c.id)).toEqual([
      "cam0_0",
      "cam0_1",
      "cam0_2",
      "cam0_3",
      "side",
    ]);
    expect(four[3]!.roi_xywh).toEqual([0, 54, 96, 18]);
    expect(splitCameras(four, 2, size, 1, "vertical")).toEqual([strip, other]);
  });

  it("finds the first image of any of the cameras, as a path under the data folder", () => {
    const views: ProjectViews = {
      cameras: ["side", "cam0"],
      messages: [],
      views: [
        { token: "0", images: ["side/a.png", null] },
        { token: "1", images: ["side/b.png", "strip/b.png"] },
      ],
    };
    expect(firstImage(views, ["cam0_0", "cam0"], "/data")).toBe("/data/strip/b.png");
    expect(firstImage(views, ["cam0_0"], "/data")).toBeNull();
    expect(firstImage(null, ["cam0"], "/data")).toBeNull();
  });
});

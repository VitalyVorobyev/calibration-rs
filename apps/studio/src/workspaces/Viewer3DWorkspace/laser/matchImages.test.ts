import { describe, expect, it } from "vitest";
import { snapSets, type SnapCamera } from "./matchImages";

const globs = (pattern: (camera: number) => string, count = 2): SnapCamera[] =>
  Array.from({ length: count }, (_, i) => ({
    id: `cam${i}`,
    laser_images: { kind: "glob", pattern: pattern(i) },
  }));

describe("matching a folder's images to the cameras", () => {
  it("reads the names the dataset gives its laser images", () => {
    const cameras = globs((i) => `laser/L${i}_*.png`);
    expect(
      snapSets(cameras, "/data/part", [
        "L0_10.png",
        "L1_10.png",
        "L0_9.png",
        "notes.txt",
      ]),
    ).toEqual([
      { name: "10", files: ["L0_10.png", "L1_10.png"] },
      { name: "9", files: ["L0_9.png", null] },
    ]);
  });

  it("orders snaps of as many images by name, numbers by value", () => {
    const cameras = globs((i) => `cam${i}_*.png`, 1);
    const names = snapSets(cameras, "/d", ["cam0_10.png", "cam0_9.png"]).map(
      (s) => s.name,
    );
    expect(names).toEqual(["9", "10"]);
  });

  it("tells cameras apart by their folders where the file names do not", () => {
    const cameras = globs((i) => `cam${i}/laser/*.png`);
    expect(snapSets(cameras, "/data", ["cam0/laser/3.png", "cam1/laser/3.png"])).toEqual([
      { name: "3", files: ["cam0/laser/3.png", "cam1/laser/3.png"] },
    ]);
    // The folder picked may be a camera's own.
    expect(snapSets(cameras, "/data/cam1", ["laser/3.png"])).toEqual([
      { name: "3", files: [null, "laser/3.png"] },
    ]);
  });

  it("goes by the cameras' ids when the names are others", () => {
    const cameras = globs((i) => `laser/L${i}_*.png`);
    expect(snapSets(cameras, "/d", ["snap-cam0.png", "snap-cam1.png"])).toEqual([
      { name: "snap", files: ["snap-cam0.png", "snap-cam1.png"] },
    ]);
    // cam1 is not cam10.
    expect(snapSets(cameras, "/d", ["cam10.png"])).toEqual([]);
  });

  it("takes the laser images first where a folder holds the target's too", () => {
    const cameras = globs((i) => `cam${i}/laser_*.png`);
    const paths = ["cam0.png", "cam0_laser.png", "cam1.png", "cam1_laser.png"];
    expect(snapSets(cameras, "/d", paths)).toEqual([
      { name: "laser", files: ["cam0_laser.png", "cam1_laser.png"] },
      { name: "", files: ["cam0.png", "cam1.png"] },
    ]);
  });

  it("gives an image of every camera's region to every camera", () => {
    const cameras = globs(() => "laser/*.png").map((c, i) => ({
      ...c,
      roi_xywh: [100 * i, 0, 100, 80] as [number, number, number, number],
    }));
    expect(snapSets(cameras, "/d", ["7.png"])).toEqual([
      { name: "7", files: ["7.png", "7.png"] },
    ]);
  });

  it("leaves a file that two whole cameras claim to the user", () => {
    expect(
      snapSets(
        globs(() => "*.png"),
        "/d",
        ["7.png"],
      ),
    ).toEqual([]);
  });

  it("takes a pattern's other characters as they are", () => {
    const cameras = globs((i) => `c${i}.(a)?.png`);
    expect(snapSets(cameras, "/d", ["c0.(a)1.png", "c0x(a)1.png"])).toEqual([
      { name: "1", files: ["c0.(a)1.png", null] },
    ]);
  });
});

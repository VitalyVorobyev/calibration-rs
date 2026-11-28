import { describe, expect, it } from "vitest";
import type { Iso3Wire } from "../../store/types";
import { sceneExtent, sceneScale } from "./sceneScale";

const at = (x: number, y: number, z: number): Iso3Wire => ({
  rotation: [0, 0, 0, 1],
  translation: [x, y, z],
});

describe("sceneScale", () => {
  it("makes a 3.3 m stereo baseline with a board at 13 m clearly visible", () => {
    // cam_se3_rig is rig->camera: a camera at +3.3 m has translation -3.3.
    const { radius } = sceneExtent([at(0, 0, 0), at(-3.3, 0, 0)], [at(1.6, 0, 13)]);
    const s = sceneScale(radius);
    expect(s.frustumDepth).toBeGreaterThan(1.5);
    expect(s.frustumDepth).toBeLessThan(4);
    expect(s.far).toBeGreaterThan(5 * radius);
    expect(s.maxDistance).toBeGreaterThan(3 * radius);
  });

  it("keeps a few-centimetre rig near the minimum depth", () => {
    const { radius } = sceneExtent([at(0, 0, 0), at(-0.06, 0, 0)], [at(0.03, 0, 0.3)]);
    const s = sceneScale(radius);
    expect(s.frustumDepth).toBeGreaterThanOrEqual(0.02);
    expect(s.frustumDepth).toBeLessThan(0.15);
    expect(s.far).toBe(50);
  });

  it("is finite for an empty or degenerate scene", () => {
    for (const r of [0, NaN, -1, Infinity]) {
      const s = sceneScale(r);
      expect(Object.values(s).every(Number.isFinite)).toBe(true);
      expect(s.frustumDepth).toBe(0.02);
    }
  });

  it("scales monotonically with the extent", () => {
    expect(sceneScale(10).frustumDepth).toBeGreaterThan(sceneScale(1).frustumDepth);
  });
});

import { describe, expect, it } from "vitest";
import type { Iso3Wire, LaserPlaneWire } from "../../store/types";
import { laserCutOnTarget } from "./boardGeometry";

const bbox = { x0: -0.05, y0: -0.05, x1: 0.05, y1: 0.05 };
const rigSe3Target: Iso3Wire = { rotation: [0, 0, 0, 1], translation: [0, 0, 0.2] };
/** The plane y = 0.01, normal to the target. */
const plane: LaserPlaneWire = { normal: [0, 1, 0], distance: -0.01 };

describe("laserCutOnTarget", () => {
  it("is the segment's ends for a plane", () => {
    const cut = laserCutOnTarget(plane, rigSe3Target, bbox)!;
    expect(cut).toHaveLength(2);
    for (const [, y] of cut) expect(y).toBeCloseTo(0.01, 12);
  });

  it("is an arc on the sheet for a bent one", () => {
    const bend = {
      apex: [0, 0.01, 0] as const,
      gradient: [0, 0, 1] as const,
      bend_rad: 0.02,
    };
    const bent = {
      ...plane,
      bend: { ...bend, apex: [...bend.apex], gradient: [...bend.gradient] },
    } as LaserPlaneWire;
    const cut = laserCutOnTarget(bent, rigSe3Target, bbox)!;
    expect(cut.length).toBeGreaterThan(2);
    for (const [x, y] of cut) {
      expect(y - 0.01).toBeCloseTo(0.02 * (Math.hypot(x, 0.2) - 0.2), 9);
    }
    expect(cut[0]![1] - 0.01).toBeGreaterThan(1e-4);
  });

  it("is absent for a plane parallel to the target", () => {
    const parallel: LaserPlaneWire = { normal: [0, 0, 1], distance: -0.1 };
    expect(laserCutOnTarget(parallel, rigSe3Target, bbox)).toBeNull();
  });
});

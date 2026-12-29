import { Vector3 } from "three";
import { describe, expect, it } from "vitest";
import { extent, frameCrossing, framePoints, obliqueDirection } from "./framing";
import type { Vec3 } from "./snapModel";

/** Where `direction` points on the screen of a camera at `eye` that looks at
 * `target` with +y up: `[right, up]`. */
function onScreen(eye: Vec3, target: Vec3, direction: Vec3): [number, number] {
  const back = new Vector3(...eye).sub(new Vector3(...target)).normalize();
  const right = new Vector3(0, 1, 0).cross(back).normalize();
  const up = back.clone().cross(right);
  const d = new Vector3(...direction);
  return [d.dot(right), d.dot(up)];
}

describe("looking at a crossing", () => {
  const normals: Vec3[] = [
    [0, 0, -1],
    [0, 1, 0],
    [0.6, 0, -0.8],
  ];

  it.each(normals)("shows the surface's normal upright (%f, %f, %f)", (...normal) => {
    const ends: [Vec3, Vec3] = [
      [0.01, 0, 0.2],
      [0.01, 0, 0.2],
    ];
    const { eye, target } = frameCrossing("a", ends, normal, 0.03);
    const [right, up] = onScreen(eye, target, normal);
    expect(up).toBeGreaterThan(0.9);
    expect(Math.abs(right)).toBeLessThan(0.05);
  });

  it("looks from the side of the normal", () => {
    const d = new Vector3(...obliqueDirection([0, 0, -1], 30));
    expect(d.length()).toBeCloseTo(1);
    expect(d.dot(new Vector3(0, 0, -1))).toBeCloseTo(0.5);
  });

  it("stands back for lines that are drawn far apart", () => {
    const distance = (gap: number) => {
      const { eye, target } = frameCrossing(
        "a",
        [
          [0, 0, 0],
          [0, 0, gap],
        ],
        [0, 0, -1],
        0.03,
      );
      return new Vector3(...eye).distanceTo(new Vector3(...target));
    };
    expect(distance(0.03)).toBeGreaterThan(2 * distance(0));
  });
});

describe("looking at all the points", () => {
  const positions = Float32Array.from([-0.01, 0, 0.2, 0.01, 0, 0.2]);

  it("centres them", () => {
    const { center, radius } = extent(positions);
    expect(center[2]).toBeCloseTo(0.2);
    expect(radius).toBeCloseTo(0.01);
    const snap = { lines: [], positions, crossings: [], target: null };
    expect(framePoints(snap, "p", [0, 0, -1])?.target).toEqual(center);
  });

  it("is nothing without points", () => {
    const snap = {
      lines: [],
      positions: new Float32Array(),
      crossings: [],
      target: null,
    };
    expect(framePoints(snap, "p", [0, 0, -1])).toBeNull();
  });
});

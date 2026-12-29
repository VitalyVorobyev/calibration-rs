import { colormapRgb } from "@vitavision/charts";
import { Color, SRGBColorSpace } from "three";
import { describe, expect, it } from "vitest";
import type { Iso3Wire } from "../../../store/types";
import {
  cameraColors,
  crossingEnds,
  drawnPositions,
  heightColors,
  heightScale,
  targetNormal,
  type Snap,
  type Vec3,
} from "./snapModel";

const at = (translation: Vec3, rotation = [0, 0, 0, 1]): Iso3Wire =>
  ({ rotation, translation }) as Iso3Wire;

/** Two lines on a target at z = 0.2 that cross at (0, 0): camera 0 reads it
 * 50 µm nearer the rig, camera 2 where it is. */
function snap(): Snap {
  const near = 0.2 - 5e-5;
  return {
    lines: [
      { camera: 0, points: 3 },
      { camera: 2, points: 2 },
    ],
    positions: Float32Array.from([
      ...[-0.01, 0, near, 0, 0, near, 0.01, 0, near],
      ...[0, -0.001, 0.2, 0, 0.001, 0.2],
    ]),
    crossings: [
      {
        cameras: [0, 2],
        point: [0, 0, (near + 0.2) / 2],
        normal: [0, 0, -1],
        distance_m: 5e-5,
        sigma_m: 1e-6,
        angle_deg: 90,
      },
    ],
    target: {
      heights: Float32Array.from([5e-5, 5e-5, 5e-5, 0, 0]),
      limits: { min_mirror_angle_deg: 20 },
    },
  };
}

const NORMALS = new Map<number, Vec3>([
  [0, [0, 0, -1]],
  [2, [0, 0, -1]],
]);

describe("the target's normal", () => {
  it("is on the camera's side, whichever way the target faces", () => {
    const camera = at([0, 0, 0]);
    expect(targetNormal(at([0, 0, 0.2]), camera)[2]).toBeCloseTo(-1);
    expect(targetNormal(at([0, 0, 0.2], [1, 0, 0, 0]), camera)[2]).toBeCloseTo(-1);
  });
});

describe("exaggerating the height errors", () => {
  it("leaves the points as measured at 1×", () => {
    const s = snap();
    expect(drawnPositions(s, NORMALS, 1)).toBe(s.positions);
  });

  it("draws each error that many times as large along the normal", () => {
    const s = snap();
    const drawn = drawnPositions(s, NORMALS, 50);
    expect(drawn[2]).toBeCloseTo(0.2 - 50 * 5e-5, 6);
    expect(drawn[0]).toBeCloseTo(-0.01, 7);
    // A point without an error stays, and the measured ones are not touched.
    expect(drawn[11]).toBeCloseTo(0.2, 7);
    expect(s.positions[2]).toBeCloseTo(0.2 - 5e-5, 7);
  });

  it("moves the ends of a crossing with their lines", () => {
    const s = snap();
    const [a, b] = crossingEnds(s, s.crossings[0]!, NORMALS, 1);
    expect(a[2]).toBeCloseTo(0.2 - 5e-5, 8);
    expect(b[2]).toBeCloseTo(0.2, 8);
    const [far, still] = crossingEnds(s, s.crossings[0]!, NORMALS, 50);
    expect(far[2]).toBeCloseTo(0.2 - 50 * 5e-5, 6);
    expect(still[2]).toBeCloseTo(0.2, 6);
  });

  it("has nothing to exaggerate on an object", () => {
    const s = { ...snap(), target: null };
    expect(drawnPositions(s, NORMALS, 50)).toBe(s.positions);
  });
});

describe("the colours", () => {
  it("scale the height errors symmetrically about zero", () => {
    expect(heightScale(Float32Array.from([-3e-5, 1e-5]))).toEqual({
      top: 30,
      clipped: undefined,
    });
    const outlier = new Float32Array(1000).fill(1e-5);
    outlier[0] = -1e-3;
    expect(heightScale(outlier)).toEqual({ top: 10, clipped: "low" });
  });

  it("are neutral at zero and the map's ends at the range's", () => {
    const colors = heightColors(Float32Array.from([-3e-5, 0, 3e-5]), {
      top: 30,
      clipped: undefined,
    });
    [0, 0.5, 1].forEach((t, i) => {
      const [r, g, b] = colormapRgb("blueOrange", t);
      const color = new Color()
        .fromArray(colors, 3 * i)
        .getRGB({ r: 0, g: 0, b: 0 }, SRGBColorSpace);
      expect(color.r * 255).toBeCloseTo(r, 1);
      expect(color.g * 255).toBeCloseTo(g, 1);
      expect(color.b * 255).toBeCloseTo(b, 1);
    });
  });

  it("follow each line's camera", () => {
    const colors = cameraColors(snap(), (camera) =>
      camera === 2 ? "rgb(0, 0, 255)" : "rgb(255, 0, 0)",
    );
    expect(Array.from(colors.slice(6, 12))).toEqual([1, 0, 0, 0, 0, 1]);
    expect(colors).toHaveLength(15);
  });
});

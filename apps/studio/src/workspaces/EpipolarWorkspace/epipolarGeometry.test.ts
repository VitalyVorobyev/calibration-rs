import { describe, expect, it } from "vitest";
import type { TargetFeatureResidual } from "../../types";
import {
  distanceToPolyline,
  featureDots,
  ghostDistanceTone,
  hoverMarker,
  selectedMarkers,
  snapToFeature,
} from "./epipolarGeometry";

const feature = (id: number, x: number, y: number) =>
  ({ view: 0, camera: 0, feature: id, observed_px: [x, y] }) as TargetFeatureResidual;

describe("snapToFeature", () => {
  const features = [feature(1, 10, 10), feature(2, 13, 10)];

  it("snaps to the nearest feature within the radius", () => {
    expect(snapToFeature([12.6, 10], features)).toEqual({ px: [13, 10], feature: 2 });
  });

  it("keeps a free pick outside the radius", () => {
    expect(snapToFeature([50, 50], features)).toEqual({ px: [50, 50], feature: null });
  });
});

describe("distanceToPolyline", () => {
  it("measures to the nearest segment, clamped to its ends", () => {
    const line: [number, number][] = [
      [0, 0],
      [10, 0],
      [10, 10],
    ];
    expect(distanceToPolyline([5, 3], line)).toBeCloseTo(3);
    expect(distanceToPolyline([13, 5], line)).toBeCloseTo(3);
    expect(distanceToPolyline([-3, -4], line)).toBeCloseTo(5);
  });

  it("handles a degenerate segment", () => {
    expect(
      distanceToPolyline(
        [3, 4],
        [
          [0, 0],
          [0, 0],
        ],
      ),
    ).toBeCloseTo(5);
  });
});

describe("markers", () => {
  it("draws every feature as a dot of the given radius in the feature colour", () => {
    expect(featureDots([feature(1, 1, 2)], 4)).toEqual([
      { px: [1, 2], color: "var(--stage-feature)", dot: true, size: 4 },
    ]);
  });

  it("marks a picked feature with a dot and a ring, a free pick with a cross", () => {
    const picked = selectedMarkers([3, 4], 7);
    expect(picked.map((m) => [m.dot ?? false, m.ring ?? false])).toEqual([
      [true, false],
      [false, true],
    ]);
    expect(picked.every((m) => m.color === "var(--stage-selection)")).toBe(true);
    const free = selectedMarkers([3, 4], null);
    expect(free).toHaveLength(1);
    expect(free[0]!.dot).toBeUndefined();
    expect(free[0]!.ring).toBeUndefined();
  });

  it("rings the hovered feature", () => {
    expect(hoverMarker([1, 2])).toMatchObject({ px: [1, 2], ring: true });
  });

  it("tones the epipolar residual", () => {
    expect(ghostDistanceTone(0.5)).toBe("signal");
    expect(ghostDistanceTone(2)).toBe("fg");
    expect(ghostDistanceTone(5)).toBe("defect");
  });
});

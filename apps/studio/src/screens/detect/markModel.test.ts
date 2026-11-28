import { describe, expect, it } from "vitest";
import {
  labelsFit,
  LABEL_MIN_SPACING,
  medianSpacing,
  RING_MIN_SPACING,
  ringsFit,
} from "./markModel";

const lattice = (n: number, pitch: number) =>
  Array.from({ length: n * n }, (_, k) => ({
    x: (k % n) * pitch,
    y: Math.floor(k / n) * pitch,
  }));

describe("medianSpacing", () => {
  it("is the lattice pitch", () => {
    expect(medianSpacing(lattice(6, 20))).toBeCloseTo(20);
  });
  it("is null for fewer than two points", () => {
    expect(medianSpacing([{ x: 1, y: 1 }])).toBeNull();
  });
});

describe("ringsFit", () => {
  it("draws rings once the corners are far enough apart on screen", () => {
    expect(ringsFit(20, 0.5)).toBe(false);
    expect(ringsFit(20, RING_MIN_SPACING / 20)).toBe(true);
    expect(ringsFit(20, 12)).toBe(true);
  });
  it("draws none before the zoom or the spacing is known", () => {
    expect(ringsFit(null, 4)).toBe(false);
    expect(ringsFit(20, null)).toBe(false);
  });
});

describe("labelsFit", () => {
  it("labels every feature only when the text fits between neighbours", () => {
    expect(labelsFit(20, 1)).toBe(false);
    expect(labelsFit(20, LABEL_MIN_SPACING / 20)).toBe(true);
    expect(labelsFit(null, 5)).toBe(false);
  });
});

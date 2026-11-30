import { describe, expect, it } from "vitest";
import type { RunSummary } from "../../api/generated/types";
import type { FrameKey } from "../../types";
import { cameraImageSizes } from "./cameraImageSizes";

const summary = (sizes: ([number, number] | null)[]): RunSummary => ({
  kind: "rig_extrinsics",
  cameras: sizes.map((image_size, i) => ({
    id: `cam${i}`,
    features: 10,
    views: 2,
    ...(image_size ? { image_size } : {}),
  })),
});

const frame = (camera: number, roi?: { w: number; h: number }): FrameKey => ({
  pose: 0,
  camera,
  label: `pose 0 · cam ${camera}`,
  abs_path: null,
  ...(roi ? { roi: { x: 0, y: 0, ...roi } } : {}),
});

describe("cameraImageSizes", () => {
  it("takes each camera's size from the run's record", () => {
    const sizes = cameraImageSizes(
      summary([
        [494, 433],
        [640, 480],
      ]),
      [frame(0)],
    );
    expect(sizes.get(0)).toEqual({ width: 494, height: 433 });
    expect(sizes.get(1)).toEqual({ width: 640, height: 480 });
  });

  it("falls back to a frame's region of interest, then to nothing", () => {
    const sizes = cameraImageSizes(summary([null, null, null]), [
      frame(0, { w: 720, h: 540 }),
      frame(1),
    ]);
    expect(sizes.get(0)).toEqual({ width: 720, height: 540 });
    // No record and no region: no size, never a made-up one.
    expect(sizes.has(1)).toBe(false);
    expect(sizes.has(2)).toBe(false);
  });

  it("prefers the record over a region and works without a record", () => {
    const frames = [frame(0, { w: 100, h: 50 })];
    expect(cameraImageSizes(summary([[720, 540]]), frames).get(0)).toEqual({
      width: 720,
      height: 540,
    });
    expect(cameraImageSizes(null, frames).get(0)).toEqual({ width: 100, height: 50 });
    expect(cameraImageSizes(null, []).size).toBe(0);
  });
});

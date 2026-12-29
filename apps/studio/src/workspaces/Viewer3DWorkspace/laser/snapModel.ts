/** A snap ready to draw: its points and crossings in the rig frame, the
 * points moved by an exaggerated height error, and their colours. */
import { colormapRgb } from "@vitavision/charts";
import { Color, SRGBColorSpace, Vector3 } from "three";
import { api } from "../../../api";
import type {
  BlobRef,
  CrossingLimits,
  LaserCrossing,
  RunRef,
  SnapImage,
  SnapLine,
} from "../../../api/generated/types";
import { fetchFloats } from "../../../api/resources";
import { rangeTop } from "../../../lib/colorRange";
import { cameraPositionInRig, iso3FromWire } from "../../../lib/se3";
import type { Iso3Wire } from "../../../store/types";

export type Vec3 = [number, number, number];

/** What the points' colours say. */
export type ColorBy = "camera" | "height";

/** How many times as large the height errors are drawn. */
export const FACTORS = [1, 10, 50] as const;
export type Factor = (typeof FACTORS)[number];

/** What a snap measured, its blobs read. */
export interface Snap {
  lines: SnapLine[];
  /** Flat `[x, y, z, …]`, the lines one after the other, metres. */
  positions: Float32Array;
  crossings: LaserCrossing[];
  /** What only a view of the calibration has; `null` for an object. */
  target: { heights: Float32Array; limits: CrossingLimits } | null;
}

const read = (blob: BlobRef) => fetchFloats(api.urls.blob({ id: blob.id }));

/** View `view` of the calibration `run`, as its lasers measure the target. */
export async function loadCalibrationSnap(run: RunRef, view: number): Promise<Snap> {
  const reply = await api.laserSnap({ run, view });
  const [positions, heights] = await Promise.all([
    read(reply.positions),
    read(reply.heights),
  ]);
  const { lines, crossings, limits } = reply;
  return { lines, positions, crossings, target: { heights, limits } };
}

/** An object in one laser image per camera, measured with `run`. */
export async function loadObjectSnap(run: RunRef, images: SnapImage[]): Promise<Snap> {
  const { lines, crossings, positions } = await api.objectSnap({ run, images });
  return { lines, positions: await read(positions), crossings, target: null };
}

/** The unit normal of the target at `rigSe3Target` on the side of the camera
 * at `camSe3Rig`, rig frame: what a height error is measured along. */
export function targetNormal(rigSe3Target: Iso3Wire, camSe3Rig: Iso3Wire): Vec3 {
  const pose = iso3FromWire(rigSe3Target);
  const normal = new Vector3().setFromMatrixColumn(pose, 2).normalize();
  const toCamera = new Vector3(...cameraPositionInRig(camSe3Rig)).sub(
    new Vector3().setFromMatrixPosition(pose),
  );
  if (normal.dot(toCamera) < 0) normal.negate();
  return [normal.x, normal.y, normal.z];
}

/** Each line of `snap` with the range of its points. */
export function lineRanges(
  snap: Pick<Snap, "lines">,
): { camera: number; from: number; to: number }[] {
  let from = 0;
  return snap.lines.map(({ camera, points }) => {
    const range = { camera, from, to: from + points };
    from = range.to;
    return range;
  });
}

/** The points with their height error drawn `factor` times as large: each is
 * moved along the target's normal (`normals`, by camera) by what is missing. */
export function drawnPositions(
  snap: Snap,
  normals: ReadonlyMap<number, Vec3>,
  factor: number,
): Float32Array {
  if (!snap.target || factor === 1) return snap.positions;
  const { heights } = snap.target;
  const out = Float32Array.from(snap.positions);
  for (const { camera, from, to } of lineRanges(snap)) {
    const normal = normals.get(camera);
    if (!normal) continue;
    for (let i = from; i < to; i++) {
      const by = (factor - 1) * heights[i]!;
      for (let axis = 0; axis < 3; axis++) out[3 * i + axis]! += by * normal[axis]!;
    }
  }
  return out;
}

/** How far from the crossing a line's points give its height there, metres. */
const NEAR_M = 0.002;

/** Where the two lines of `crossing` are drawn at it, the first camera's
 * first: half the distance to either side along its normal, and moved as the
 * points are. */
export function crossingEnds(
  snap: Snap,
  crossing: LaserCrossing,
  normals: ReadonlyMap<number, Vec3>,
  factor: number,
): [Vec3, Vec3] {
  const end = (camera: number, side: number): Vec3 => {
    const height = factor === 1 ? 0 : heightNear(snap, camera, crossing.point);
    const normal = normals.get(camera) ?? [0, 0, 0];
    const at = (axis: 0 | 1 | 2) =>
      crossing.point[axis] +
      (side * crossing.distance_m * crossing.normal[axis]) / 2 +
      (factor - 1) * height * normal[axis];
    return [at(0), at(1), at(2)];
  };
  return [end(crossing.cameras[0], 1), end(crossing.cameras[1], -1)];
}

/** The mean height error of camera `camera`'s line within `NEAR_M` of `at`;
 * its nearest point's when none is that near. */
function heightNear(snap: Snap, camera: number, at: Vec3): number {
  const range = lineRanges(snap).find((line) => line.camera === camera);
  if (!snap.target || !range) return 0;
  const { heights } = snap.target;
  const { positions } = snap;
  let [sum, count, nearest, nearestHeight] = [0, 0, Infinity, 0];
  for (let i = range.from; i < range.to; i++) {
    const distance = Math.hypot(
      positions[3 * i]! - at[0],
      positions[3 * i + 1]! - at[1],
      positions[3 * i + 2]! - at[2],
    );
    if (distance < NEAR_M) {
      sum += heights[i]!;
      count += 1;
    }
    if (distance < nearest) [nearest, nearestHeight] = [distance, heights[i]!];
  }
  return count > 0 ? sum / count : nearestHeight;
}

/** The scale of the height errors: zero in the middle, `top` µm at both
 * ends; `clipped` when some lie past it. */
export interface HeightScale {
  top: number;
  clipped: "low" | "high" | "both" | undefined;
}

export const HEIGHT_COLORMAP = "blueOrange";

export function heightScale(heights: Float32Array): HeightScale {
  const um = Array.from(heights, (h) => h * 1e6);
  const top = rangeTop(um.map(Math.abs)) ?? 1;
  const high = um.some((h) => h > top);
  const low = um.some((h) => h < -top);
  return { top, clipped: high && low ? "both" : high ? "high" : low ? "low" : undefined };
}

/** One colour per point by its height error, in the renderer's linear
 * values. */
export function heightColors(heights: Float32Array, scale: HeightScale): Float32Array {
  const out = new Float32Array(heights.length * 3);
  const color = new Color();
  heights.forEach((h, i) => {
    const t = (h * 1e6 + scale.top) / (2 * scale.top);
    const [r, g, b] = colormapRgb(HEIGHT_COLORMAP, t);
    color.setRGB(r / 255, g / 255, b / 255, SRGBColorSpace).toArray(out, 3 * i);
  });
  return out;
}

/** One colour per point, its camera's: `cssOf` gives it as three parses it. */
export function cameraColors(
  snap: Pick<Snap, "lines">,
  cssOf: (camera: number) => string,
): Float32Array {
  const ranges = lineRanges(snap);
  const out = new Float32Array(3 * (ranges[ranges.length - 1]?.to ?? 0));
  for (const { camera, from, to } of ranges) {
    const color = new Color(cssOf(camera));
    for (let i = from; i < to; i++) color.toArray(out, 3 * i);
  }
  return out;
}

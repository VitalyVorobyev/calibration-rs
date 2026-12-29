/** Where the view is put to look at a part of a snap. */
import { Vector3 } from "three";
import type { Snap, Vec3 } from "./snapModel";

/** A view of the scene. */
export interface Framing {
  /** What it frames: another key moves the camera there; the same key with
   * another target (the errors drawn larger) moves it along with it. */
  key: string;
  eye: Vec3;
  target: Vec3;
}

/** The vertical field of view of the scene's camera, degrees. */
export const FOV_DEG = 35;

/** The direction to look at a surface from: `elevation` degrees above it, on
 * the side of its normal, turned so that the normal points up on the screen
 * of an orbit camera whose up is `+y`. */
export function obliqueDirection(normal: Vec3, elevation: number): Vec3 {
  const n = new Vector3(...normal).normalize();
  const along = new Vector3(0, -1, 0).projectOnPlane(n);
  if (along.length() < 0.05) along.set(0, 0, 1).projectOnPlane(n);
  along.normalize();
  const angle = (elevation * Math.PI) / 180;
  const d = along.multiplyScalar(Math.cos(angle)).addScaledVector(n, Math.sin(angle));
  return [d.x, d.y, d.z];
}

function lookAt(key: string, target: Vec3, from: Vec3, distance: number): Framing {
  const at = (axis: 0 | 1 | 2) => target[axis] + distance * from[axis];
  return { key, eye: [at(0), at(1), at(2)], target };
}

/** The centre of the points and their largest distance from it, metres. */
export function extent(positions: Float32Array): { center: Vec3; radius: number } {
  const count = positions.length / 3;
  const center = new Vector3();
  const p = new Vector3();
  for (let i = 0; i < count; i++) center.add(p.fromArray(positions, 3 * i));
  center.divideScalar(Math.max(count, 1));
  let radius = 0;
  for (let i = 0; i < count; i++)
    radius = Math.max(radius, p.fromArray(positions, 3 * i).distanceTo(center));
  return { center: [center.x, center.y, center.z], radius };
}

/** The whole snap, seen from the side of `normal`; `null` without points. */
export function framePoints(snap: Snap, key: string, normal: Vec3): Framing | null {
  if (snap.positions.length === 0) return null;
  const { center, radius } = extent(snap.positions);
  const distance = Math.max(radius, 1e-3) / Math.sin((FOV_DEG * Math.PI) / 360);
  return lookAt(key, center, obliqueDirection(normal, 50), distance);
}

/** How much of the lines to each side of a crossing is framed, as a share of
 * the snap's radius; more when the lines are farther apart than that. */
const CROSSING_SHARE = 0.4;

/** A crossing between its drawn `ends`, seen low over the surface so that a
 * gap along its normal shows. */
export function frameCrossing(
  key: string,
  ends: readonly [Vec3, Vec3],
  normal: Vec3,
  radius: number,
): Framing {
  const middle = (axis: 0 | 1 | 2) => (ends[0][axis] + ends[1][axis]) / 2;
  const target: Vec3 = [middle(0), middle(1), middle(2)];
  const gap = new Vector3(...ends[0]).distanceTo(new Vector3(...ends[1]));
  const half = Math.max(radius * CROSSING_SHARE, gap, 1e-3);
  const distance = half / Math.tan((FOV_DEG * Math.PI) / 360);
  return lookAt(key, target, obliqueDirection(normal, 22), distance);
}

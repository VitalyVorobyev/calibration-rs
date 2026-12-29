import { Vector3 } from "three";
import { cameraPositionInRig, iso3FromWire } from "../../lib/se3";
import type { Iso3Wire } from "../../store/types";

/** Frustum depth as a fraction of the scene radius. A stereo rig with a
 * 3.3 m baseline and a board at 13 m (radius ~ 6 m) gets frustums ~2 m
 * deep; a rig of a few centimetres gets the floor below. */
const FRUSTUM_DEPTH_PER_RADIUS = 0.3;
/** Smallest frustum depth (m): keeps a bench-top rig readable. */
const MIN_FRUSTUM_DEPTH_M = 0.02;

export interface SceneExtent {
  center: [number, number, number];
  /** Largest distance from `center` to a camera, the rig origin or a target
   * (m); 0 when the scene is a single point. */
  radius: number;
}

export interface SceneScale {
  /** Apex-to-far-outline distance of every frustum (m). */
  frustumDepth: number;
  /** Length of the rig-origin axes (m). */
  axesSize: number;
  /** Perspective-camera near and far planes (m). */
  near: number;
  far: number;
  /** OrbitControls zoom limits (m). */
  minDistance: number;
  maxDistance: number;
}

/** Bounding sphere of the rig origin, the camera centres and the target
 * origins, all in the rig frame. */
export function sceneExtent(
  camSe3Rig: readonly Iso3Wire[],
  rigSe3Target: readonly Iso3Wire[],
): SceneExtent {
  const points: Vector3[] = [new Vector3(0, 0, 0)];
  for (const c of camSe3Rig) {
    const [x, y, z] = cameraPositionInRig(c);
    points.push(new Vector3(x, y, z));
  }
  for (const t of rigSe3Target) {
    points.push(new Vector3().setFromMatrixPosition(iso3FromWire(t)));
  }
  const center = new Vector3();
  for (const p of points) center.add(p);
  center.divideScalar(points.length);
  let radius = 0;
  for (const p of points) radius = Math.max(radius, p.distanceTo(center));
  return { center: [center.x, center.y, center.z], radius };
}

/** Sizes of everything drawn in the scene, from the scene's extent: the
 * markers stay legible from a few-centimetre rig to a multi-metre one. */
export function sceneScale(radius: number): SceneScale {
  const r = Number.isFinite(radius) && radius > 0 ? radius : 0;
  const frustumDepth = Math.max(MIN_FRUSTUM_DEPTH_M, FRUSTUM_DEPTH_PER_RADIUS * r);
  return {
    frustumDepth,
    axesSize: frustumDepth,
    near: Math.max(0.001, r * 0.002),
    // The orbit camera sits ~3 radii out; leave room to orbit and zoom out.
    far: Math.max(50, r * 40),
    minDistance: Math.min(0.05, frustumDepth * 0.5),
    maxDistance: Math.max(20, r * 20),
  };
}

export interface SceneFit {
  cameraPos: [number, number, number];
  target: [number, number, number];
  scale: SceneScale;
}

/** Compute an OrbitControls target + camera position that frames the
 * rig + target boards, and the marker scale of that extent. Falls back to
 * a sensible default when no rig data is available. */
export function sceneFit(
  camSe3Rig: readonly Iso3Wire[],
  rigSe3Target: readonly Iso3Wire[],
): SceneFit {
  const { center, radius } = sceneExtent(camSe3Rig, rigSe3Target);
  const scale = sceneScale(radius);
  if (camSe3Rig.length + rigSe3Target.length === 0) {
    return { cameraPos: [0.5, 0.4, 0.5], target: [0, 0, 0], scale };
  }
  // Place the camera three radii back along an isometric-ish vector.
  const k = (Math.max(radius, scale.frustumDepth) * 3) / Math.hypot(1, 0.7, 1);
  return {
    cameraPos: [center[0] + k, center[1] + k * 0.7, center[2] + k],
    target: center,
    scale,
  };
}

import type { RootState } from "@react-three/fiber";
import { GIZMO_LAYER } from "@vitavision/three";

/** A canvas's `onCreated`: `@vitavision/three` puts its gizmos and point
 * clouds on GIZMO_LAYER. A canvas other than the package's `SceneCanvas` must
 * enable it on its camera and raycaster, or they are neither drawn nor
 * picked. */
export function showGizmos({
  camera,
  raycaster,
}: Pick<RootState, "camera" | "raycaster">): void {
  camera.layers.enable(GIZMO_LAYER);
  raycaster.layers.enable(GIZMO_LAYER);
}

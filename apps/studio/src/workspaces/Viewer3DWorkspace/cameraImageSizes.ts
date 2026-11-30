/** Each camera's image size for the Scene's frustums, from what the run
 * already carries: never a made-up size. */
import type { RunSummary } from "../../api/generated/types";
import type { FrameKey } from "../../types";

export interface ImageSize {
  width: number;
  height: number;
}

/** Camera `i`'s image size in pixels: the one the run's record states (its
 * region's, for a camera cut from a larger image), else the region of
 * interest its frames carry. A camera with neither is absent: its frustum
 * has no image outline. */
export function cameraImageSizes(
  summary: RunSummary | null,
  frames: readonly FrameKey[],
): Map<number, ImageSize> {
  const sizes = new Map<number, ImageSize>();
  summary?.cameras.forEach((camera, i) => {
    const size = camera.image_size;
    if (size && size[0] > 0 && size[1] > 0) {
      sizes.set(i, { width: size[0], height: size[1] });
    }
  });
  for (const f of frames) {
    if (sizes.has(f.camera) || !f.roi || !(f.roi.w > 0 && f.roi.h > 0)) continue;
    sizes.set(f.camera, { width: f.roi.w, height: f.roi.h });
  }
  return sizes;
}

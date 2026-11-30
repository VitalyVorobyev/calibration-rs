import { api, asStudioError } from "../../api";
import { useStore } from "../../store";
import { imageBorderPixels } from "@vitavision/three";
import { useEffect, useMemo, useState } from "react";
import {
  BORDER_SAMPLES_PER_EDGE,
  pinholeBorderRays,
  raysFromUndistortedPixels,
} from "../../lib/frustumRays";
import type { FxFyCxCy } from "../../api/generated/types";

/** The image border's viewing rays for camera `cameraIndex` (flat
 * `[x, y, 1, …]` on the camera's `z = 1` plane), for `CameraFrustum`.
 *
 * Starts from the distortion-free pinhole rays, then — with a back end —
 * asks it to back-project the border through the full camera model
 * (`undistort_points`) and switches to those. Stays on the pinhole rays
 * without a run, and says why (`error`) when the back end refuses or
 * answers rays that are not finite. See `lib/frustumRays.ts`. */
export function useBorderRays(
  cameraIndex: number,
  k: FxFyCxCy,
  width: number,
  height: number,
): { rays: Float64Array; error: string | null } {
  const pinhole = useMemo(() => pinholeBorderRays(k, width, height), [k, width, height]);
  // Keyed by the pinhole rays it refines, so a stale answer for an
  // earlier camera/size is never shown.
  const [exact, setExact] = useState<{
    for: Float64Array;
    rays: Float64Array | null;
    error: string | null;
  } | null>(null);

  const run = useStore((s) => s.run);
  useEffect(() => {
    if (run === null) return;
    let cancelled = false;
    const px = imageBorderPixels(width, height, BORDER_SAMPLES_PER_EDGE);
    const pointsPx: [number, number][] = [];
    for (let i = 0; i < px.length; i += 2) pointsPx.push([px[i]!, px[i + 1]!]);
    api
      .undistortPoints({ run, camera: cameraIndex, points_px: pointsPx })
      .then((out) => {
        if (cancelled) return;
        const flat: number[] = [];
        for (const pt of out) {
          if (!pt || !Number.isFinite(pt[0]) || !Number.isFinite(pt[1])) break;
          flat.push(pt[0], pt[1]);
        }
        setExact(
          flat.length === 2 * pointsPx.length
            ? { for: pinhole, rays: raysFromUndistortedPixels(k, flat), error: null }
            : {
                for: pinhole,
                rays: null,
                error: "the model maps part of the image border to no ray",
              },
        );
      })
      .catch((e: unknown) => {
        // Keep the pinhole rays (the frustum is a guide, not a measurement),
        // and say that the outline leaves the distortion out.
        if (!cancelled)
          setExact({ for: pinhole, rays: null, error: asStudioError(e).message });
      });
    return () => {
      cancelled = true;
    };
  }, [run, cameraIndex, k, width, height, pinhole]);

  const current = exact?.for === pinhole ? exact : null;
  return { rays: current?.rays ?? pinhole, error: current?.error ?? null };
}

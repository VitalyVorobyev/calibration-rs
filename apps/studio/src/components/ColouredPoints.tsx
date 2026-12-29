import { PointCloud } from "@vitavision/three-react";
import type { ComponentProps } from "react";

/** A point cloud with a colour per point (linear, `[0, 1]`). The package
 * multiplies them with the cloud's own colour, which follows the theme and
 * is near black in the light one; white leaves them as they are. The canvas
 * needs `showGizmos`. */
export function ColouredPoints(
  props: Omit<ComponentProps<typeof PointCloud>, "color" | "colors"> & {
    colors: Float32Array;
  },
) {
  return <PointCloud {...props} color="white" />;
}

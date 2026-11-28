import {
  ImageLayer,
  ImageStage,
  StageReadout,
  StageToolbar,
  type Point,
  type StageView,
} from "@vitavision/stage2d";
import { useState } from "react";

/** One 2D result of the dense match (the rectified pair, the disparity, the
 * overlay or the depth) on a zoomable, pannable stage. The view is the
 * caller's, so the zoom and the pan survive a change of view mode: the
 * disparity, overlay and depth fields are the same pixels, and the same
 * place stays under the pointer when the mode changes. Pixels are shown as
 * blocks from 1:1 up, so a disparity value is read against its own pixel. */
export function DepthStage({
  src,
  label,
  width,
  height,
  view,
  onView,
}: {
  src: string;
  label: string;
  /** The image's size in pixels. */
  width: number;
  height: number;
  view: StageView | null;
  onView: (view: StageView) => void;
}) {
  const [cursor, setCursor] = useState<Point | null>(null);
  return (
    <ImageStage
      image={{ width, height }}
      view={view}
      onView={(next) => onView(next)}
      onHover={setCursor}
      initialView="fit"
      label={label}
      className="absolute inset-0 bg-canvas"
      toolbar={<StageToolbar />}
      readout={<StageReadout cursor={cursor} />}
    >
      <ImageLayer src={src} alt={label} pixelatedAbove={1} />
    </ImageStage>
  );
}

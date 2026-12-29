import { ColormapLegend, Legend, seriesColour } from "@vitavision/charts";
import type { SnapLine } from "../../../api/generated/types";
import { HEIGHT_COLORMAP, type Factor, type HeightScale } from "./snapModel";

/** What the colours of the laser points say, and that their heights are
 * exaggerated when they are; drawn over the scene. */
export function LaserLegend({
  lines,
  scale,
  factor,
}: {
  lines: readonly SnapLine[];
  /** The scale of the height errors; `null` when the colours are the
   * cameras'. */
  scale: HeightScale | null;
  factor: Factor;
}) {
  return (
    <div className="pointer-events-none absolute left-2 top-2 flex max-w-[calc(100%-1rem)] flex-col gap-1 rounded-control border border-line bg-raised/85 px-2 py-1 text-[11px] text-fg backdrop-blur-sm">
      {scale ? (
        <ColormapLegend
          map={HEIGHT_COLORMAP}
          domain={[-scale.top, scale.top]}
          symmetric
          unit="µm"
          label="Height error"
          clipped={scale.clipped}
          className="whitespace-nowrap"
        />
      ) : (
        <Legend
          items={lines.map(({ camera, points }) => ({
            label: `cam ${camera}${points === 0 ? " (no line found)" : ""}`,
            colour: seriesColour(camera),
          }))}
        />
      )}
      {factor !== 1 && (
        <p data-testid="exaggeration">
          Height errors of the laser points drawn {factor}×; all else to scale.
        </p>
      )}
    </div>
  );
}

import { Button, Callout, ErrorBox, Skeleton } from "@vitavision/ui";
import { CrossingsPanel } from "./CrossingsPanel";
import type { LaserLayer } from "./useLaserLayer";

/** The laser points' part of the scene's side panel: the crossings, or why
 * there are none to show. */
export function LaserAside({ layer }: { layer: LaserLayer }) {
  if (layer.error) {
    return (
      <ErrorBox>
        No laser points: {layer.error.message}{" "}
        <Button size="sm" onClick={layer.retry}>
          Retry
        </Button>
      </ErrorBox>
    );
  }
  if (!layer.drawn) return layer.on ? <Skeleton className="h-40 w-full" /> : null;
  const { snap, rows } = layer.drawn;
  return (
    <>
      {layer.object && (
        <Callout tone="info">
          An object, taken as bare: no cover is corrected for. The distances are not
          judged by the calibration&apos;s limits.
        </Callout>
      )}
      <CrossingsPanel
        rows={rows}
        limits={snap.target?.limits ?? null}
        selected={layer.selected}
        onSelect={layer.select}
      />
    </>
  );
}

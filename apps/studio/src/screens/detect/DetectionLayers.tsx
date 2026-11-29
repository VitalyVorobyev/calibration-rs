import { EllipseSet, PointSet, type EllipseSetItem } from "@vitavision/stage2d";
import {
  covarianceEllipse,
  TargetOverlay,
  type TargetHit,
  type TargetId,
} from "@vitavision/overlays";
import { useMemo } from "react";
import type { DetectionDetail } from "../../api/generated/types";
import type { BinHighlight } from "./FeatureScores";
import {
  acceptedDetection,
  featureLabel,
  featureRows,
  rejectedDetection,
  type RejectedItem,
} from "./overlayModel";
import type { LayerState } from "./layers";
import { labelsFit, medianSpacing, RING_MARKER, ringsFit } from "./markModel";

/** The gain of the position-uncertainty ellipses: a detector's σ is a
 * fraction of a pixel, so they are drawn this many times larger and the
 * stage says so. */
export const ELLIPSE_GAIN = 20;

/** What of a detection the stage draws: the accepted features with the
 * target's own marks (lattice, marker quads, edge bits, ring ellipses), the
 * rejected candidates dimmed under them, the excluded features crossed, and
 * the uncertainty ellipses. Picking is the surface's (`PickSurface`); this
 * reports what the pointer is over. */
export function DetectionLayers({
  detail,
  rejected,
  layers,
  hovered,
  picked,
  excluded,
  highlight,
  scale,
  onHover,
}: {
  detail: DetectionDetail;
  rejected: readonly RejectedItem[];
  layers: LayerState;
  hovered: TargetId | null;
  picked: ReadonlySet<number>;
  /** Indices of the features the project excludes. */
  excluded: ReadonlySet<number>;
  /** The features of the histogram bin under the pointer: drawn as picked. */
  highlight: BinHighlight | null;
  /** CSS pixels per image pixel, `null` before the stage reports it. */
  scale: number | null;
  onHover: (hit: TargetHit | null) => void;
}) {
  const accepted = useMemo(
    () => acceptedDetection(detail, { axes: layers.axes, excluded }),
    [detail, layers.axes, excluded],
  );
  const rejectedDet = useMemo(() => rejectedDetection(rejected), [rejected]);
  const ringCov = useMemo<EllipseSetItem[]>(() => {
    if (!layers.uncertainty || detail.target.kind !== "ringgrid") return [];
    return detail.target.rings.flatMap((ring, index) => {
      const f = detail.features[index];
      const e = ring.center_cov_px
        ? covarianceEllipse(ring.center_cov_px, ELLIPSE_GAIN)
        : null;
      return f && e
        ? [
            {
              id: index,
              x: f.image_xy[0],
              y: f.image_xy[1],
              rx: e.rx,
              ry: e.ry,
              angle: e.angle,
              role: "model" as const,
            },
          ]
        : [];
    });
  }, [layers.uncertainty, detail]);

  // A ring around each corner, once the zoom leaves room: the corner glyph
  // alone is too small to find at high zoom.
  const corners = useMemo(
    () =>
      detail.target.kind === "ringgrid"
        ? []
        : detail.features.flatMap((f, index) =>
            excluded.has(index)
              ? []
              : [{ id: index, x: f.image_xy[0], y: f.image_xy[1] }],
          ),
    [detail, excluded],
  );
  const spacing = useMemo(
    () =>
      medianSpacing(detail.features.map((f) => ({ x: f.image_xy[0], y: f.image_xy[1] }))),
    [detail],
  );
  // Labels pile up at fit: every label only where the text fits between
  // neighbours, else just the hovered and picked features'.
  const allLabels = layers.labels && labelsFit(spacing, scale);
  const focus = useMemo(() => {
    if (!layers.labels || allLabels) return [];
    const rows = featureRows(detail);
    const ids = new Set<number>(picked);
    if (typeof hovered === "number") ids.add(hovered);
    return [...ids].flatMap((i) => {
      const row = rows[i];
      return row
        ? [{ id: i, x: row.x, y: row.y, label: featureLabel(detail.target.kind, row) }]
        : [];
    });
  }, [layers.labels, allLabels, detail, picked, hovered]);
  const lit = useMemo(
    () => (highlight ? new Set([...picked, ...highlight.kept]) : picked),
    [picked, highlight],
  );
  const litRejected = useMemo(
    () => new Set((highlight?.rejected ?? []).map((n) => `r${n}`)),
    [highlight],
  );

  const uncertainty =
    layers.uncertainty && detail.target.kind !== "ringgrid"
      ? { scale: ELLIPSE_GAIN }
      : undefined;

  return (
    <>
      {layers.rejected && rejected.length > 0 && (
        <TargetOverlay
          detection={rejectedDet}
          dimmed
          selectedIds={litRejected}
          showEdges={false}
          showLabels={layers.labels}
          layerIdPrefix="rej"
        />
      )}
      {layers.accepted && (
        <TargetOverlay
          detection={accepted}
          showEdges={layers.edges}
          showLabels={allLabels}
          hoveredId={hovered}
          selectedIds={lit}
          onHoverChange={onHover}
          layerIdPrefix="acc"
          {...(uncertainty ? { uncertainty } : {})}
        />
      )}
      {layers.accepted && corners.length > 0 && ringsFit(spacing, scale) && (
        <PointSet
          items={corners}
          kind="ring"
          markers={{ ring: RING_MARKER }}
          pickable={false}
          labels={false}
          halo={false}
          label="Feature rings"
        />
      )}
      {layers.accepted && focus.length > 0 && (
        <PointSet
          items={focus}
          kind="ring"
          markers={{ ring: RING_MARKER }}
          pickable={false}
          halo={false}
          label="Feature labels"
        />
      )}
      {ringCov.length > 0 && <EllipseSet items={ringCov} pickable={false} role="model" />}
    </>
  );
}

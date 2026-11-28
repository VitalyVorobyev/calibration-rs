/** The ring drawn around each kept corner once the zoom leaves room for it.
 * The overlay's own corner glyph is a few screen pixels, which is right at
 * fit and too small to find a corner by at 1000 %; the ring is a larger,
 * decorative mark (not picked) that appears while neighbouring corners are
 * further apart on screen than the ring is wide. Pure. */
import { circlePath, type MarkerShape } from "@vitavision/stage2d";

/** The ring's radius, screen px. */
export const RING_RADIUS = 7;

/** Neighbouring corners must be at least this far apart on screen (CSS px)
 * for the rings to be drawn: two rings and a gap. */
export const RING_MIN_SPACING = 2 * RING_RADIUS + 4;

/** The ring marker of the stage's `PointSet`. */
export const RING_MARKER: MarkerShape = {
  paint: "line",
  size: RING_RADIUS,
  path: (x, y, unit) => circlePath(x, y, RING_RADIUS * unit),
};

/** The distance from a point to its nearest neighbour, median over up to
 * `sample` of the points, in the points' units; `null` with fewer than two. */
export function medianSpacing(
  points: readonly { x: number; y: number }[],
  sample = 48,
): number | null {
  if (points.length < 2) return null;
  const step = Math.max(1, Math.floor(points.length / sample));
  const nearest: number[] = [];
  for (let i = 0; i < points.length; i += step) {
    const p = points[i]!;
    let best = Infinity;
    for (let j = 0; j < points.length; j++) {
      if (j === i) continue;
      const q = points[j]!;
      best = Math.min(best, Math.hypot(p.x - q.x, p.y - q.y));
    }
    nearest.push(best);
  }
  nearest.sort((a, b) => a - b);
  return nearest[Math.floor(nearest.length / 2)] ?? null;
}

/** Whether the rings fit at this zoom (`scale` CSS px per image px). */
export function ringsFit(spacing: number | null, scale: number | null): boolean {
  return spacing !== null && scale !== null && spacing * scale >= RING_MIN_SPACING;
}

/** Neighbouring features must be at least this far apart on screen (CSS px)
 * for every label to be drawn: a board label ("12,9") is about 36 px wide. */
export const LABEL_MIN_SPACING = 46;

/** Whether every label fits at this zoom. */
export function labelsFit(spacing: number | null, scale: number | null): boolean {
  return spacing !== null && scale !== null && spacing * scale >= LABEL_MIN_SPACING;
}

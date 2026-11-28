/** What the Depth workspace asks of the dense matcher, and how it words the
 * resolution the match ran at. The job divides the source by `downscale`
 * (an integer) and runs a window of `block_size` (odd) on the result. */
import type { DisparityParams } from "../../api/generated/types";

/** The integer downscales on offer; 2 is the default, which keeps a
 * 1280×800 pair at 640×400 so the match returns in seconds. */
export const DOWNSCALES = [1, 2, 4] as const;
export type Downscale = (typeof DOWNSCALES)[number];
export const DEFAULT_DOWNSCALE: Downscale = 2;

/** The odd window sides on offer; 11 suits real imagery. */
export const BLOCK_SIZES = [5, 7, 9, 11, 15, 21] as const;
export const DEFAULT_BLOCK_SIZE = 11;

export interface MatchControls {
  blockSize: number;
  semiGlobal: boolean;
  downscale: number;
}

/** The job's parameters from the controls. A window that is even or below 3
 * is not a window the matcher accepts: it is rounded up to the next odd
 * side, and a downscale below 1 is 1. */
export function matchParams({
  blockSize,
  semiGlobal,
  downscale,
}: MatchControls): DisparityParams {
  const side = Math.max(3, Math.round(blockSize));
  return {
    block_size: side % 2 === 0 ? side + 1 : side,
    semi_global: semiGlobal,
    downscale: Math.max(1, Math.round(downscale)),
  };
}

const FRACTION: Record<number, string> = { 1: "full resolution", 2: "½", 4: "¼" };

/** "matched at 320×240 (¼)": the size the match ran at and the share of
 * the source it is. */
export function matchedAtLabel(width: number, height: number, downscale: number): string {
  const share = FRACTION[downscale] ?? `1/${downscale}`;
  return `matched at ${width}×${height} (${share})`;
}

/** The select's text for a downscale. */
export function downscaleLabel(downscale: number): string {
  return downscale === 1
    ? "1 (full)"
    : `${downscale} (${FRACTION[downscale] ?? `1/${downscale}`})`;
}

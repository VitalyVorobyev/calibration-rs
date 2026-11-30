/** The cameras a `CameraPicker` offers, and their compact labels. */

/** Up to this many cameras are one strip of segments, one click each; a
 * larger rig is a select, which keeps the toolbar on one line. */
export const SEGMENTED_MAX = 6;

/** A camera id short enough to be its own segment's label. */
const SHORT_ID = 8;

/** One camera the picker offers: what it reports and what it shows. */
export interface CameraChoice {
  id: string;
  label: string;
}

/** A camera's compact label: its id when that is short, else `cam <index>`. */
export function cameraLabel(id: string, index: number): string {
  return id.length <= SHORT_ID ? id : `cam ${index}`;
}

/** The choices for cameras named by their index: `cam 0`, `cam 1`, … */
export function indexChoices(indices: readonly number[]): CameraChoice[] {
  return indices.map((i) => ({ id: String(i), label: `cam ${i}` }));
}

/** The two cameras of a pair after one side picks `chosen`: picking the
 * camera the other side holds swaps the pair, so a pair is never one camera
 * twice and every segment stays one click. */
export function pairAfterPick(
  chosen: number,
  which: "A" | "B",
  a: number,
  b: number,
): { a: number; b: number } {
  if (which === "A") return chosen === b ? { a: b, b: a } : { a: chosen, b };
  return chosen === a ? { a: b, b: a } : { a, b: chosen };
}

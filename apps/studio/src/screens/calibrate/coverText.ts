import type { TargetCoverSpec } from "../../api/generated/types";

/** "1.55 mm, index 1.5" of a stated thickness, "estimated from 1.5 mm, index
 * 1.5" of one the run fits. */
export function coverText(cover: TargetCoverSpec): string {
  const { thickness, refractive_index: index } = cover;
  const mm = (m: number) => `${Number((m * 1000).toPrecision(4))} mm`;
  const size =
    thickness.kind === "stated"
      ? mm(thickness.thickness_m)
      : `estimated from ${mm(thickness.initial_m)}`;
  return `${size}, index ${index ?? 1.5}`;
}

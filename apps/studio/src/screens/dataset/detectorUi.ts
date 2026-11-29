/** The manifest's detector settings as a form shows them, wherever they are
 * edited (the Dataset screen's Detector tab, the Detect screen's): every
 * option is an override whose absence means the detector's own value, so the
 * form shows those values rather than "none" and writes only what is
 * changed. Paths are under `detector`, the manifest's key. */
import type { FieldUi, UiGroup } from "@vitavision/forms";
import type { DetectorDefaults } from "../../api/generated/types";

/** Whether the target's detector runs the ChESS corner stage, the one the
 * corner options tune (a plain chessboard and ChArUco). */
export function usesCorners(targetKind: string): boolean {
  return targetKind === "chessboard" || targetKind === "charuco";
}

/** The detector's groups: the corner stage (for a chessboard-like target),
 * then the views it keeps. */
export function detectorGroups(targetKind: string): UiGroup[] {
  return [
    ...(usesCorners(targetKind)
      ? [{ id: "detector-corners", title: "Corners", fields: ["detector.chess_corners"] }]
      : []),
    { id: "detector-views", title: "Views", fields: ["detector.min_features_per_view"] },
  ];
}

/** The detector's fields. `strategy` is the corner strategy in force (the
 * thresholds' defaults and scales differ between them); `defaults` are the
 * library's values, `null` while they load. */
export function detectorFields(
  targetKind: string,
  strategy: "chess" | "radon",
  defaults: DetectorDefaults | null,
): Record<string, FieldUi> {
  const corner = defaults?.[strategy];
  return {
    // Optional blocks whose absence means "the detector's defaults": shown as
    // set, created by the first edit, dropped with their last key.
    detector: { presence: "implicit", frame: false },
    "detector.chess_corners": {
      presence: "implicit",
      frame: false,
      hidden: !usesCorners(targetKind),
      // The order a person tunes them in, not the schema's alphabetical one.
      order: ["strategy", "threshold_value", "min_corner_strength", "covariance"],
    },
    "detector.chess_corners.strategy": {
      label: "Strategy",
      hint: "ChESS is fast and the default. Radon is several times slower and less biased on sharp, finely sampled boards (rendered ones).",
      implied: "chess",
      enumLabels: { chess: "ChESS", radon: "Radon" },
    },
    // Two floors on the same response, at two stages: which peaks become
    // corners, and which corners the grid builder trusts.
    "detector.chess_corners.threshold_value": {
      label: "Detection threshold",
      implied: corner?.threshold_value,
    },
    "detector.chess_corners.min_corner_strength": {
      label: "Grid threshold",
      implied: corner?.min_corner_strength,
    },
    "detector.chess_corners.covariance": { label: "Corner covariance" },
    "detector.chess_corners.covariance.image_noise": {
      label: "Image noise",
      enumLabels: { estimate: "Estimate", stated: "Stated σ" },
    },
    "detector.min_features_per_view": {
      label: "Min features",
      implied: defaults?.min_features_per_view,
    },
  };
}

/** The corner strategy a manifest's detector section sets (ChESS when it
 * sets none). */
export function cornerStrategy(detector: unknown): "chess" | "radon" {
  const strategy = (
    detector as { chess_corners?: { strategy?: unknown } } | null | undefined
  )?.chess_corners?.strategy;
  return strategy === "radon" ? "radon" : "chess";
}

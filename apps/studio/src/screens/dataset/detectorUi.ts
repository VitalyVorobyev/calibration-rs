/** The manifest's detector settings as a form shows them (the Detect screen's
 * Detector tab): every option is an override whose absence means the
 * detector's own value, so the form shows those values rather than "none"
 * and writes only what is changed. Each target family has its own groups;
 * another family's are hidden unless the manifest sets them (the library
 * refuses such a setting, and it has to stay where it can be cleared). Paths
 * are under `detector`, the manifest's key. */
import type { FieldUi, UiGroup } from "@vitavision/forms";
import type { DetectorDefaults, DetectorSpec } from "../../api/generated/types";

/** Whether the target's detector runs the ChESS corner stage, the one the
 * corner options tune (a plain chessboard, ChArUco and PuzzleBoard). */
export function usesCorners(targetKind: string): boolean {
  return (
    targetKind === "chessboard" ||
    targetKind === "charuco" ||
    targetKind === "puzzleboard"
  );
}

/** Whether the target's detector can report a corner covariance (a plain
 * chessboard and ChArUco: a PuzzleBoard's corners are found on an upscaled
 * image, and the library refuses the setting for it). */
function reportsCornerCovariance(targetKind: string): boolean {
  return targetKind === "chessboard" || targetKind === "charuco";
}

/** Whether the target's detector can measure the blur at each corner (a
 * plain chessboard and PuzzleBoard). */
export function measuresBlur(targetKind: string): boolean {
  return targetKind === "chessboard" || targetKind === "puzzleboard";
}

/** The families of settings the form shows for a target of `targetKind`
 * whose manifest sets `detector`: the target's own, and any other the
 * manifest sets, so a setting the library refuses for the target can be
 * cleared. */
function shown(targetKind: string, detector: DetectorSpec | null | undefined) {
  const sets = (block: object | null | undefined) =>
    block != null && Object.keys(block).length > 0;
  return {
    corners: usesCorners(targetKind) || sets(detector?.chess_corners),
    blur: measuresBlur(targetKind) || detector?.measure_blur === true,
    rings: targetKind === "ringgrid" || sets(detector?.ringgrid),
  };
}

/** The detector's groups for a target of `targetKind`: its family's stage
 * (the corners of a chessboard-like target, the rings of a ring grid), then
 * the views it keeps. Blur is the chessboard's corner stage, and a group of
 * its own, with no heading, for PuzzleBoard. */
export function detectorGroups(
  targetKind: string,
  detector?: DetectorSpec | null,
): UiGroup[] {
  const show = shown(targetKind, detector);
  const blur = show.blur ? ["detector.measure_blur"] : [];
  return [
    ...(show.corners
      ? [
          {
            id: "detector-corners",
            title: "Corners",
            fields: ["detector.chess_corners", ...blur],
          },
        ]
      : blur.length > 0
        ? [{ id: "detector-blur", fields: blur }]
        : []),
    ...(show.rings
      ? [{ id: "detector-rings", title: "Rings", fields: ["detector.ringgrid"] }]
      : []),
    { id: "detector-views", title: "Views", fields: ["detector.min_features_per_view"] },
  ];
}

/** The detector's fields. `strategy` is the corner strategy in force (the
 * thresholds' defaults and scales differ between them); `defaults` are the
 * library's values, `null` while they load; `detector` the settings shown. */
export function detectorFields(
  targetKind: string,
  strategy: "chess" | "radon",
  defaults: DetectorDefaults | null,
  detector?: DetectorSpec | null,
): Record<string, FieldUi> {
  const corner = defaults?.[strategy];
  const refiner = defaults?.refiner;
  const show = shown(targetKind, detector);
  return {
    // Optional blocks whose absence means "the detector's defaults": shown as
    // set, created by the first edit, dropped with their last key.
    detector: { presence: "implicit", frame: false },
    "detector.chess_corners": {
      presence: "implicit",
      frame: false,
      hidden: !show.corners,
      // The order a person tunes them in, not the schema's alphabetical one.
      order: [
        "strategy",
        "refiner",
        "threshold_value",
        "min_corner_strength",
        "upscale_2x",
        "covariance",
      ],
    },
    "detector.chess_corners.strategy": {
      label: "Strategy",
      hint: "ChESS is fast and the default. Radon is deprecated and goes in the next major release: use ChESS with the saddle point, and for a ChArUco board with squares of about 35 px or smaller also Upscale 2×. On plain ChArUco boards with squares of about 10–16 px in slightly blurred images Radon still finds more corners: take images with more pixels per square or better focus.",
      implied: "chess",
      enumLabels: { chess: "ChESS", radon: "Radon (deprecated)" },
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
    "detector.chess_corners.refiner": {
      label: "Refiner",
      hint: "How each corner is placed. Left out, the saddle point for a chessboard or a PuzzleBoard under ChESS, otherwise the strategy's own fit. The saddle point fits the image around each corner (either strategy) and never removes one. The Radon locator is deprecated, as the Radon strategy is; it moves each corner ChESS finds to the nearest corner of a whole-image Radon detection (ChESS only, several times slower); a corner without one is dropped unless it is kept at its ChESS position. Pixels are the image's.",
      enumLabels: {
        saddle_point: "Saddle point",
        radon_locator: "Radon locator (deprecated)",
      },
    },
    // The implied values are the back end's (`detector_defaults.refiner`).
    "detector.chess_corners.refiner.saddle_point": { frame: false },
    "detector.chess_corners.refiner.radon_locator": { frame: false },
    "detector.chess_corners.refiner.radon_locator.max_distance_px": {
      label: "Max distance",
      unit: "px",
      implied: refiner?.radon_locator.max_distance_px,
    },
    "detector.chess_corners.refiner.radon_locator.threshold_value": {
      label: "Radon threshold",
      implied: refiner?.radon_locator.threshold_value,
    },
    "detector.chess_corners.refiner.radon_locator.on_unmatched": {
      label: "Unmatched corners",
      hint: "A corner without a Radon corner: dropped (the default; every corner then has one localizer's bias) or kept at its ChESS position.",
      implied: refiner?.radon_locator.on_unmatched,
      enumLabels: { drop: "Drop", keep_chess: "Keep at ChESS" },
    },
    "detector.chess_corners.refiner.saddle_point.radius": {
      label: "Radius",
      unit: "px",
      implied: refiner?.saddle_point.radius,
    },
    "detector.chess_corners.refiner.saddle_point.max_offset": {
      label: "Max offset (deprecated)",
      hint: "Deprecated: a constant (1.5 px) from the next major release on. Leave it out.",
      unit: "px",
      implied: refiner?.saddle_point.max_offset,
    },
    "detector.chess_corners.refiner.saddle_point.det_margin": {
      label: "Det margin (deprecated)",
      hint: "Deprecated: a constant (0.001) from the next major release on. Leave it out.",
      implied: refiner?.saddle_point.det_margin,
    },
    "detector.chess_corners.refiner.saddle_point.min_abs_det": {
      label: "Min |det| (deprecated)",
      hint: "Deprecated: a constant (0.0001) from the next major release on. Leave it out.",
      implied: refiner?.saddle_point.min_abs_det,
    },
    // An `Option<bool>`, shown as `measure_blur` is.
    "detector.chess_corners.upscale_2x": {
      label: "Upscale 2×",
      hint: "Finds the corners on a copy of the image upscaled 2×. Turn it on when the board's squares are about 35 px or smaller in the image and views are lost. ChESS only, and not with a corner covariance.",
      enumLabels: { true: "On", false: "Off" },
      implied: false,
      // Refused for the other targets: shown there only while set, to be cleared.
      hidden: targetKind !== "charuco" && detector?.chess_corners?.upscale_2x == null,
    },
    "detector.chess_corners.covariance": {
      label: "Corner covariance (deprecated)",
      hint: "Deprecated, and goes in the next major release: on real images it does not tell accurate corners from inaccurate ones. Leave it off: every corner then counts alike, and the calibration estimates the noise from its residuals.",
      // Refused for a PuzzleBoard: shown there only while set, to be cleared.
      hidden:
        !reportsCornerCovariance(targetKind) &&
        detector?.chess_corners?.covariance == null,
    },
    "detector.chess_corners.covariance.image_noise": {
      label: "Image noise",
      enumLabels: { estimate: "Estimate", stated: "Stated σ" },
    },
    // An `Option<bool>`: the form offers its two values as a strip, the
    // detector's own one chosen while the manifest leaves it out.
    "detector.measure_blur": {
      label: "Measure blur",
      enumLabels: { true: "On", false: "Off" },
      hidden: !show.blur,
      implied: defaults?.measure_blur,
    },
    "detector.ringgrid": {
      presence: "implicit",
      frame: false,
      hidden: !show.rings,
      order: ["center_method", "min_confidence"],
    },
    "detector.ringgrid.center_method": {
      label: "Centre",
      implied: defaults?.ringgrid.center_method,
      enumLabels: { ellipse: "Ellipse", photometric: "Photometric" },
    },
    "detector.ringgrid.min_confidence": {
      label: "Min confidence",
      implied: defaults?.ringgrid.min_confidence,
      min: 0,
      max: 1,
      step: 0.01,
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

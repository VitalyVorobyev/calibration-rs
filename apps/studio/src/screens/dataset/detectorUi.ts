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

/** The detector's fields. `defaults` are the library's values, `null` while
 * they load; `detector` the settings shown. */
export function detectorFields(
  targetKind: string,
  defaults: DetectorDefaults | null,
  detector?: DetectorSpec | null,
): Record<string, FieldUi> {
  const corner = defaults?.chess;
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
      order: ["refiner", "threshold_value", "min_corner_strength", "upscale_2x"],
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
      hint: "How each corner is placed. Left out, the saddle point, which fits the image around each corner and never removes one; with Upscale 2×, the centre of mass. Pixels are the image's.",
      enumLabels: { saddle_point: "Saddle point" },
    },
    // The implied values are the back end's (`detector_defaults.refiner`).
    "detector.chess_corners.refiner.saddle_point": { frame: false },
    "detector.chess_corners.refiner.saddle_point.radius": {
      label: "Radius",
      unit: "px",
      implied: defaults?.refiner.saddle_point.radius,
    },
    // An `Option<bool>`, shown as `measure_blur` is.
    "detector.chess_corners.upscale_2x": {
      label: "Upscale 2×",
      hint: "Finds the corners on the image at twice its size. Turn it on when the board's squares are about 35 px or smaller in the image and views are lost. Left out, the refiner is then the centre of mass.",
      enumLabels: { true: "On", false: "Off" },
      implied: false,
      // Refused for the other targets: shown there only while set, to be cleared.
      hidden: targetKind !== "charuco" && detector?.chess_corners?.upscale_2x == null,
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

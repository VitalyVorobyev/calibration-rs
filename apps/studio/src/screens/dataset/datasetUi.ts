/** The Dataset form's layout: the manifest's fields split over a few tabs
 * (cameras, target, poses, laser), each laid out as dense property rows with
 * side labels and descriptions behind hints. The workflow choice is a header
 * above the tabs, not a tab. The detector settings are not edited here: they
 * are the Detect screen's, where they can be tried on an image. Every group
 * is ordered explicitly: the back end's schema arrives with its properties
 * sorted by name. */
import type { FieldUi, UiSchema } from "@vitavision/forms";
import type { ProblemKind } from "../../api/generated/types";
import { exportKindLabel } from "../../store/exportKind";
import { usesLaser, usesPairing, usesPoses, type DraftMessage } from "./datasetModel";
import { targetFields, targetGroups } from "./targetUi";

export type DatasetTab = "cameras" | "target" | "poses" | "laser";

/** The tabs a workflow uses, in order: poses only for robot workflows, laser
 * only for laser ones. */
export function datasetTabs(topology: ProblemKind): DatasetTab[] {
  return [
    "cameras",
    "target",
    ...(usesPoses(topology) ? (["poses"] as const) : []),
    ...(usesLaser(topology) ? (["laser"] as const) : []),
  ];
}

export const TAB_LABELS: Record<DatasetTab, string> = {
  cameras: "Cameras",
  target: "Target",
  poses: "Poses",
  laser: "Laser",
};

/** The tab each top-level field of the manifest is shown on (`workflow`: the
 * header's choice; `null`: bookkeeping, never shown). `detector` is edited on
 * the Detect screen; the Target tab counts its problems and lists them under
 * the target, with the way there. */
const OWNER: Record<string, DatasetTab | "workflow" | null> = {
  topology: "workflow",
  cameras: "cameras",
  pose_pairing: "cameras",
  description: "cameras",
  target: "target",
  robot_poses: "poses",
  pose_convention: "poses",
  laser: "laser",
  upstream_calibration: "laser",
  detector: "target",
  version: null,
  _unresolved: null,
};

/** The tab that shows the manifest field at form path `path`. */
export function tabOfPath(path: string): DatasetTab | null {
  const owner = OWNER[path.split(".")[0] ?? ""];
  return owner === undefined || owner === "workflow" ? null : owner;
}

/** The number of problems (errors and warnings) each tab holds, from the
 * library's messages placed on the form's fields. */
export function tabProblems(messages: readonly DraftMessage[]): Map<DatasetTab, number> {
  const out = new Map<DatasetTab, number>();
  for (const m of messages) {
    const tab = m.path === null ? null : tabOfPath(m.path);
    if (tab !== null) out.set(tab, (out.get(tab) ?? 0) + 1);
  }
  return out;
}

const hidden = (keys: string[]): Record<string, FieldUi> =>
  Object.fromEntries(keys.map((k) => [k, { hidden: true }]));

/** The top-level fields `topology` leaves out altogether (their values stay
 * in the manifest as they are). */
function unused(topology: ProblemKind, cameras: number): string[] {
  return [
    ...(usesPoses(topology) ? [] : ["robot_poses", "pose_convention"]),
    ...(usesLaser(topology) ? [] : ["laser"]),
    ...(topology === "rig_laserline_device" ? [] : ["upstream_calibration"]),
    ...(usesPairing(topology, cameras) ? [] : ["pose_pairing"]),
  ];
}

/** The header's layout: only the workflow select. */
export function workflowUi(): UiSchema {
  return {
    // The label above: the select takes the panel's width, and the workflow's
    // description is its hint.
    labelPlacement: "top",
    fields: {
      ...hidden(Object.keys(OWNER).filter((k) => OWNER[k] !== "workflow")),
      topology: {
        label: "Calibrates",
        descriptionAs: "none",
        enumLabels: Object.fromEntries(
          [
            "planar_intrinsics",
            "single_cam_handeye",
            "laserline_device",
            "rig_extrinsics",
            "rig_handeye",
            "rig_handeye_laserline",
            "rig_laserline_device",
          ].map((k) => [k, exportKindLabel(k as ProblemKind)]),
        ),
      },
    },
  };
}

/** The form's layout for `tab` of `topology`: the fields of the other tabs
 * are hidden (kept as they are), the rest ordered and laid out for the tab. */
export function datasetUi(
  topology: ProblemKind,
  cameras: number,
  tab: DatasetTab,
  targetKind = "chessboard",
): UiSchema {
  const fields = {
    ...hidden([
      ...Object.keys(OWNER).filter((k) => OWNER[k] !== tab || k === "detector"),
      ...unused(topology, cameras),
    ]),
  };
  const base: UiSchema = { labelPlacement: "side", fields };
  switch (tab) {
    case "cameras":
      return {
        ...base,
        fields: {
          ...fields,
          // Required wherever it is shown, with no default (the library never
          // guesses a pairing): a choice of two, not a switch.
          pose_pairing: {
            ...fields["pose_pairing"],
            label: "Pairing",
            presence: "implicit",
            frame: false,
            widget: "segmented",
            descriptionAs: "none",
            enumLabels: {
              by_index: "By index",
              shared_filename_token: "File-name token",
            },
            seeds: {
              shared_filename_token: {
                kind: "shared_filename_token",
                regex: "(?<view>\\d+)",
                group: "view",
              },
            },
          },
          "pose_pairing.regex": { label: "Pattern" },
          "pose_pairing.group": { label: "Group" },
        },
        // The tab names the cameras: no heading repeats it.
        groups: [
          { id: "cameras", fields: ["cameras"] },
          { id: "pairing", title: "Pairing", fields: ["pose_pairing"] },
          { id: "notes", fields: ["description"] },
        ],
      };
    case "target":
      return {
        ...base,
        groups: targetGroups(targetKind),
        fields: { ...fields, ...targetFields(targetKind) },
      };
    case "poses":
      return {
        ...base,
        order: ["robot_poses", "pose_convention"],
        fields: {
          ...fields,
          robot_poses: { order: ["path", "format", "matrix_field", "columns"] },
          pose_convention: {
            order: ["rotation_format", "translation_units", "transform"],
          },
          // What each enum value means is a paragraph a row has no room for.
          "robot_poses.format": {
            descriptionAs: "none",
            enumLabels: {
              csv: "CSV",
              json: "JSON",
              jsonl: "JSON lines",
              rowmajor4x4: "Row-major 4×4",
              counted4x4: "Counted 4×4",
            },
          },
          "pose_convention.rotation_format": {
            descriptionAs: "none",
            enumLabels: {
              quat_xyzw: "Quaternion xyzw",
              quat_wxyz: "Quaternion wxyz",
              euler_xyz_deg: "Euler XYZ (deg)",
              euler_xyz_rad: "Euler XYZ (rad)",
              euler_zyx_deg: "Euler ZYX (deg)",
              euler_zyx_rad: "Euler ZYX (rad)",
              axis_angle_rad: "Axis-angle (rad)",
              matrix4x4_row_major: "Matrix 4×4, row-major",
            },
          },
          "pose_convention.translation_units": {
            descriptionAs: "none",
            enumLabels: { m: "m", mm: "mm" },
          },
          "pose_convention.transform": {
            descriptionAs: "none",
            enumLabels: {
              t_base_tcp: "Base ← TCP",
              t_tcp_base: "TCP ← base",
              t_world_tcp: "World ← TCP",
              t_tcp_world: "TCP ← world",
            },
          },
        },
      };
    case "laser":
      return {
        ...base,
        order: ["laser", "upstream_calibration"],
        fields: {
          ...fields,
          laser: {
            order: ["scan_axis", "min_points", "target_margin_m", "line_sigma_px"],
          },
          // For an extractor with fixed gray-level thresholds: the app's line
          // finder measures each image's own noise and does not read them.
          ...hidden(["laser.sigma", "laser.pos_thresh", "laser.neg_thresh"]),
          "laser.line_sigma_px": {
            hint: "The laser line's Gaussian σ across the line, in pixels, measured on plain white. With it each laser point is corrected for the pattern under it, from the target image of the same view; absent, nothing is corrected. Open snap… measures an object without this correction.",
          },
          "laser.scan_axis": { enumLabels: { cols: "Columns", rows: "Rows" } },
        },
      };
  }
}

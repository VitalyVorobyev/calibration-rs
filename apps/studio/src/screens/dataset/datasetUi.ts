/** The Dataset form's layout: the manifest's fields split over a few tabs
 * (cameras, target, poses, laser, detector), each laid out as dense property
 * rows with side labels and descriptions behind hints. The workflow choice is
 * a header above the tabs, not a tab. Every group is ordered explicitly: the
 * back end's schema arrives with its properties sorted by name. */
import type { FieldUi, UiGroup, UiSchema } from "@vitavision/forms";
import type { ProblemKind } from "../../api/generated/types";
import { exportKindLabel } from "../../store/exportKind";
import { usesLaser, usesPairing, usesPoses, type DraftMessage } from "./datasetModel";

export type DatasetTab = "cameras" | "target" | "poses" | "laser" | "detector";

/** The tabs a workflow uses, in order: poses only for robot workflows, laser
 * only for laser ones. */
export function datasetTabs(topology: ProblemKind): DatasetTab[] {
  return [
    "cameras",
    "target",
    ...(usesPoses(topology) ? (["poses"] as const) : []),
    ...(usesLaser(topology) ? (["laser"] as const) : []),
    "detector",
  ];
}

export const TAB_LABELS: Record<DatasetTab, string> = {
  cameras: "Cameras",
  target: "Target",
  poses: "Poses",
  laser: "Laser",
  detector: "Detector",
};

/** The tab each top-level field of the manifest is shown on (`workflow`: the
 * header's choice; `null`: bookkeeping, never shown). */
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
  detector: "detector",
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

// The target tab. The union's own control (the kind) comes first; every
// other field of the chosen kind is claimed by a group, so the groups and
// not the schema's sorted order place it: the board's counts and size on one
// row, then the markers, then the options with Measure blur last. (A group
// path is resolved in any kind that has it, so the groups are made for the
// kind in the manifest.)
interface TargetLayout {
  board: string[];
  markers?: string[];
  options?: string[];
}
const TARGETS: Record<string, TargetLayout> = {
  chessboard: {
    board: ["rows", "cols", "square_size_m"],
    options: ["measure_blur"],
  },
  charuco: {
    board: ["rows", "cols", "square_size_m"],
    markers: ["marker_size_m", "dictionary"],
  },
  puzzleboard: {
    board: ["cell_size_m"],
    markers: ["layout"],
    options: ["measure_blur"],
  },
  ringgrid: {
    board: ["rows", "long_row_cols", "pitch_m"],
    markers: ["marker_outer_radius_m", "marker_inner_radius_m", "marker_ring_width_m"],
    options: ["center_method", "coding", "lattice", "min_confidence"],
  },
};
const target = (keys: string[]) => keys.map((k) => `target.${k}`);

/** The target tab's groups for a target of `kind`. */
export function targetGroups(kind: string): UiGroup[] {
  const layout = TARGETS[kind];
  const groups: UiGroup[] = [{ id: "target-kind", title: "Target", fields: ["target"] }];
  if (layout === undefined) return groups;
  groups.push({
    id: "target-board",
    title: "Board",
    fields: target(layout.board),
    inline: true,
  });
  if (layout.markers)
    groups.push({
      id: "target-markers",
      title: "Markers",
      fields: target(layout.markers),
    });
  if (layout.options)
    groups.push({
      id: "target-options",
      title: "Options",
      fields: target(layout.options),
    });
  return groups;
}

const TARGET_FIELDS: Record<string, FieldUi> = {
  // The kind's own description is long prose: the form's hint carries it.
  target: {
    label: "Kind",
    descriptionAs: "none",
    enumLabels: {
      chessboard: "Chessboard",
      charuco: "ChArUco",
      puzzleboard: "PuzzleBoard",
      ringgrid: "Ring grid",
    },
  },
  "target.center_method": {
    enumLabels: { ellipse: "Ellipse", photometric: "Photometric" },
  },
  "target.coding": { enumLabels: { coded: "Coded", plain: "Plain" } },
  "target.lattice": { enumLabels: { hex: "Hexagonal", rect: "Rectangular" } },
  "target.rows": { label: "Rows" },
  "target.cols": { label: "Cols" },
  "target.long_row_cols": { label: "Long-row cols" },
  "target.square_size_m": { label: "Square size (m)" },
  "target.pitch_m": { label: "Pitch (m)" },
  "target.cell_size_m": { label: "Cell size (m)" },
  "target.marker_size_m": { label: "Marker size (m)" },
  "target.marker_outer_radius_m": { label: "Outer radius (m)" },
  "target.marker_inner_radius_m": { label: "Inner radius (m)" },
  "target.marker_ring_width_m": { label: "Ring width (m)" },
  "target.measure_blur": { widget: "switch" },
};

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
      ...Object.keys(OWNER).filter((k) => OWNER[k] !== tab),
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
          pose_pairing: {
            ...fields["pose_pairing"],
            descriptionAs: "none",
            enumLabels: {
              by_index: "By index",
              shared_filename_token: "Shared file-name token",
            },
          },
        },
        groups: [
          { id: "cameras", title: "Cameras", fields: ["cameras"] },
          { id: "pairing", title: "Pairing", fields: ["pose_pairing"] },
          {
            id: "notes",
            title: "Description",
            fields: ["description"],
          },
        ],
      };
    case "target":
      return {
        ...base,
        groups: targetGroups(targetKind),
        fields: { ...fields, ...TARGET_FIELDS },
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
            order: ["scan_axis", "sigma", "min_points", "pos_thresh", "neg_thresh"],
          },
          "laser.scan_axis": { enumLabels: { cols: "Columns", rows: "Rows" } },
        },
      };
    case "detector":
      return {
        ...base,
        fields: {
          ...fields,
          "detector.chess_corners.strategy": {
            enumLabels: { chess: "ChESS", radon: "Radon" },
          },
          "detector.chess_corners.covariance.image_noise": {
            enumLabels: { estimate: "Estimate" },
          },
        },
      };
  }
}

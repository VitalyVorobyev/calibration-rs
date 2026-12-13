/** The calibration target as a form shows it, wherever a target is edited
 * (the Dataset screen's Target tab, the New project's target step): the kind
 * as a strip of four, a real board as each kind's starting value, lengths in
 * millimetres (the manifest stores metres), and the board's numbers on one
 * row. The target is the board's geometry only; how it is detected is the
 * detector's (`detectorUi.ts`). Paths are under `target`, the manifest's
 * key. */
import type { FieldUi, UiGroup } from "@vitavision/forms";
import type { TargetSpec } from "../../api/generated/types";

/** The board each kind starts from when it is chosen: boards people print,
 * not zeros. */
export const TARGET_SEEDS: Record<TargetSpec["kind"], TargetSpec> = {
  // OpenCV's classic board: 7 × 10 squares of 25 mm.
  chessboard: { kind: "chessboard", rows: 6, cols: 9, square_size_m: 0.025 },
  // An A4 ChArUco board; DICT_4X4_50 holds its 44 markers.
  charuco: {
    kind: "charuco",
    rows: 8,
    cols: 11,
    square_size_m: 0.015,
    marker_size_m: 0.011,
    dictionary: "DICT_4X4_50",
  },
  puzzleboard: { kind: "puzzleboard", layout: "puzzle_12x12", cell_size_m: 0.015 },
  // ringgrid's classic board: a 15-row hex lattice of coded rings, 8 mm pitch.
  ringgrid: {
    kind: "ringgrid",
    rows: 15,
    long_row_cols: 14,
    pitch_m: 0.008,
    marker_outer_radius_m: 0.0048,
    marker_inner_radius_m: 0.0032,
    marker_ring_width_m: 0.001152,
  },
};

interface Layout {
  /** The board's size, on one row. */
  board: string[];
  /** The markers' size and code, on one row. */
  markers?: string[];
  /** The rest of the board's description, as property rows. */
  options?: string[];
}

const LAYOUTS: Record<string, Layout> = {
  chessboard: { board: ["rows", "cols", "square_size_m"] },
  charuco: {
    board: ["rows", "cols", "square_size_m"],
    markers: ["marker_size_m", "dictionary"],
  },
  puzzleboard: {
    board: ["layout", "cell_size_m"],
    options: ["origin_row", "origin_col"],
  },
  ringgrid: {
    board: ["rows", "long_row_cols", "pitch_m"],
    markers: ["marker_outer_radius_m", "marker_inner_radius_m", "marker_ring_width_m"],
    options: ["lattice", "coding"],
  },
};

const under = (keys: string[]) => keys.map((k) => `target.${k}`);

/** The target's groups for a target of `kind`: the kind's strip with no
 * heading (the tab or the step already says "target"), then the board, the
 * markers and the options. Every field is claimed by a group, so the groups
 * and not the schema's sorted order place it. */
export function targetGroups(kind: string): UiGroup[] {
  const layout = LAYOUTS[kind];
  const groups: UiGroup[] = [{ id: "target-kind", fields: ["target"] }];
  if (layout === undefined) return groups;
  groups.push({
    id: "target-board",
    title: "Board",
    fields: under(layout.board),
    inline: true,
  });
  if (layout.markers)
    groups.push({
      id: "target-markers",
      title: "Markers",
      fields: under(layout.markers),
      inline: true,
    });
  if (layout.options)
    groups.push({
      id: "target-options",
      title: "Options",
      fields: under(layout.options),
    });
  return groups;
}

const mm = (label: string): FieldUi => ({ label, scale: 1000, unit: "mm" });

/** The target's fields for a target of `kind`: the rows and columns of a
 * chessboard count its inner corners, a ChArUco board's its squares, so the
 * labels say which. */
export function targetFields(kind: string): Record<string, FieldUi> {
  const corners = kind === "chessboard";
  return {
    target: {
      frame: false,
      widget: "segmented",
      // The kind's own description is a paragraph; the form's hint carries none.
      descriptionAs: "none",
      enumLabels: {
        chessboard: "Chessboard",
        charuco: "ChArUco",
        puzzleboard: "PuzzleBoard",
        ringgrid: "Ring grid",
      },
      seeds: TARGET_SEEDS,
    },
    "target.rows": { label: corners ? "Inner rows" : "Rows" },
    "target.cols": { label: corners ? "Inner cols" : "Cols" },
    "target.long_row_cols": { label: "Long-row cols" },
    "target.layout": { label: "Layout" },
    // Where the board is cut from the 501 × 501-square master pattern.
    "target.origin_row": {
      label: "Origin row",
      implied: 0,
      hint: "The master pattern's row the board's top row of squares is cut from; 0 for a board from the master's corner.",
    },
    "target.origin_col": {
      label: "Origin col",
      implied: 0,
      hint: "The master pattern's column the board's left column of squares is cut from.",
    },
    "target.square_size_m": mm("Square"),
    "target.cell_size_m": mm("Cell"),
    "target.pitch_m": mm("Pitch"),
    "target.marker_size_m": mm("Marker"),
    "target.dictionary": { label: "Dictionary" },
    "target.marker_outer_radius_m": mm("Outer radius"),
    "target.marker_inner_radius_m": mm("Inner radius"),
    "target.marker_ring_width_m": mm("Ring width"),
    "target.coding": {
      enumLabels: { coded: "Coded rings", plain: "Plain + origin dots" },
      hint: "Coded rings each carry a code that names their place on the board. A plain board's rings carry none: three filled origin dots near its centre fix its axes, and a view needs all three.",
      seeds: { plain: { plain: { origin_dots: true } } },
    },
    // A plain board without its origin dots is refused before detection:
    // the one supported value stays in the manifest, unshown.
    "target.coding.plain": { frame: false },
    "target.coding.plain.origin_dots": { hidden: true },
    "target.lattice": { enumLabels: { hex: "Hexagonal", rect: "Rectangular" } },
  };
}

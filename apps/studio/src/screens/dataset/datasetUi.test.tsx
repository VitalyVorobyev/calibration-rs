// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { TooltipProvider } from "@vitavision/ui";
import type { JsonSchema } from "@vitavision/forms";
import { afterEach, describe, expect, it } from "vitest";
import type { DatasetSpec } from "../../api/generated/types";
import schema from "../../../../../schemas/dataset_spec.json";
import { DatasetForm } from "./DatasetForm";
import { usesPairing } from "./datasetModel";
import { datasetTabs, datasetUi, tabOfPath, tabProblems } from "./datasetUi";

afterEach(cleanup);

const chessboard = {
  version: 1,
  topology: "planar_intrinsics",
  target: { kind: "chessboard", rows: 6, cols: 8, square_size_m: 0.03 },
  cameras: [{ id: "cam0", images: { kind: "glob", pattern: "img/*.png" } }],
} as unknown as DatasetSpec;

describe("the form's tabs", () => {
  it("offers Poses only to robot workflows and Laser only to laser ones", () => {
    expect(datasetTabs("planar_intrinsics")).toEqual(["cameras", "target", "detector"]);
    expect(datasetTabs("single_cam_handeye")).toEqual([
      "cameras",
      "target",
      "poses",
      "detector",
    ]);
    expect(datasetTabs("rig_handeye_laserline")).toEqual([
      "cameras",
      "target",
      "poses",
      "laser",
      "detector",
    ]);
    expect(datasetTabs("rig_laserline_device")).toContain("laser");
    expect(datasetTabs("rig_laserline_device")).not.toContain("poses");
  });

  it("shows on a tab only the fields it owns, and keeps the others' values", () => {
    const target = datasetUi("planar_intrinsics", 1, "target").fields!;
    expect(target["cameras"]).toEqual({ hidden: true });
    expect(target["topology"]).toEqual({ hidden: true });
    expect(target["target"]?.hidden).toBeUndefined();
    const cameras = datasetUi("rig_extrinsics", 2, "cameras").fields!;
    expect(cameras["target"]).toEqual({ hidden: true });
    expect(cameras["pose_pairing"]?.hidden).toBeUndefined();
    // A single camera with no robot needs no pairing.
    expect(
      datasetUi("planar_intrinsics", 1, "cameras").fields!["pose_pairing"]?.hidden,
    ).toBe(true);
    expect(usesPairing("planar_intrinsics", 2)).toBe(true);
  });

  it("puts the Board row first and Measure blur last, per kind of target", () => {
    const chess = datasetUi("planar_intrinsics", 1, "target", "chessboard").groups!;
    expect(chess.map((g) => g.id)).toEqual([
      "target-kind",
      "target-board",
      "target-options",
    ]);
    expect(chess[1]!.inline).toBe(true);
    expect(chess[1]!.fields).toEqual([
      "target.rows",
      "target.cols",
      "target.square_size_m",
    ]);
    expect(chess[chess.length - 1]!.fields).toEqual(["target.measure_blur"]);
    const charuco = datasetUi("planar_intrinsics", 1, "target", "charuco").groups!;
    expect(charuco.map((g) => g.id)).toEqual([
      "target-kind",
      "target-board",
      "target-markers",
    ]);
    // An unknown kind keeps the form's own layout of it.
    expect(datasetUi("planar_intrinsics", 1, "target", "new_kind").groups).toHaveLength(
      1,
    );
  });

  it("places a path on its tab and counts the problems per tab", () => {
    expect(tabOfPath("cameras.1.images")).toBe("cameras");
    expect(tabOfPath("pose_pairing.regex")).toBe("cameras");
    expect(tabOfPath("target.rows")).toBe("target");
    expect(tabOfPath("laser.sigma")).toBe("laser");
    expect(tabOfPath("topology")).toBeNull();
    const count = tabProblems([
      { path: "target.rows", severity: "error", text: "a", suggestions: [] },
      { path: "target", severity: "warning", text: "b", suggestions: [] },
      { path: null, severity: "error", text: "c", suggestions: [] },
    ]);
    expect(count.get("target")).toBe(2);
    expect(count.size).toBe(1);
  });
});

describe("the ring grid's coding", () => {
  it("says what a plain board is and hides its one-value origin-dot switch", () => {
    const ringgrid = {
      ...chessboard,
      target: {
        kind: "ringgrid",
        rows: 15,
        long_row_cols: 14,
        pitch_m: 0.008,
        marker_outer_radius_m: 0.0048,
        marker_inner_radius_m: 0.0032,
        marker_ring_width_m: 0.001152,
        coding: { plain: { origin_dots: true } },
      },
    } as unknown as DatasetSpec;
    const fields = datasetUi("planar_intrinsics", 1, "target", "ringgrid").fields!;
    expect(fields["target.coding"]?.enumLabels).toEqual({
      coded: "Coded rings",
      plain: "Plain + origin dots",
    });
    render(
      <TooltipProvider>
        <DatasetForm
          schema={schema as unknown as JsonSchema}
          detectorDefaults={null}
          manifest={ringgrid}
          baseline={ringgrid}
          onChange={() => {}}
          messages={[]}
          views={null}
          dataRoot="/d"
          disabled={false}
        />
      </TooltipProvider>,
    );
    fireEvent.click(screen.getByRole("tab", { name: "Target" }));
    const panel = screen.getByRole("tabpanel");
    expect(within(panel).getAllByText("Plain + origin dots").length).toBeGreaterThan(0);
    expect(within(panel).queryByRole("switch", { name: /origin dots/i })).toBeNull();
  });
});

describe("the Target tab as rendered", () => {
  it("reads rows, cols and the square size (in mm) on one row, before Measure blur", () => {
    render(
      <TooltipProvider>
        <DatasetForm
          schema={schema as unknown as JsonSchema}
          detectorDefaults={null}
          manifest={chessboard}
          baseline={chessboard}
          onChange={() => {}}
          messages={[]}
          views={null}
          dataRoot="/d"
          disabled={false}
        />
      </TooltipProvider>,
    );
    fireEvent.click(screen.getByRole("tab", { name: "Target" }));
    const panel = screen.getByRole("tabpanel");
    const rows = screen.getByRole("spinbutton", { name: /^Inner rows/ });
    const cols = screen.getByRole("spinbutton", { name: /^Inner cols/ });
    const square = screen.getByRole<HTMLInputElement>("spinbutton", { name: /^Square/ });
    // The manifest's metres, shown as millimetres; no heading repeats the tab.
    expect(square.value).toBe("30");
    expect(within(panel).queryByRole("heading", { name: "Target" })).toBeNull();
    const blur = within(panel).getByRole("switch", { name: /Measure blur/ });
    const before = (a: Node, b: Node) =>
      Boolean(a.compareDocumentPosition(b) & Node.DOCUMENT_POSITION_FOLLOWING);
    expect(before(rows, cols) && before(cols, square) && before(square, blur)).toBe(true);
    // The three numbers share one row, which holds nothing else.
    let row: HTMLElement = rows;
    while (!row.contains(square) && row.parentElement) row = row.parentElement;
    expect(row.contains(cols)).toBe(true);
    expect(row.contains(blur)).toBe(false);
    expect(within(row).getAllByRole("spinbutton")).toHaveLength(3);
  });
});

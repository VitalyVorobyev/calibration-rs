// @vitest-environment jsdom
/** The Detector tab's sheet on the library's own manifest schema: each target
 * family shows its own settings at the detector's values, an edit writes only
 * what it changes (a ring grid's block is created by its first key and
 * dropped with its last), and a change from the saved settings is marked. */
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { SchemaValueForm, type JsonSchema } from "@vitavision/forms";
import { TooltipProvider } from "@vitavision/ui";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { DetectorSpec } from "../../api/generated/types";
import schema from "../../../../../schemas/dataset_spec.json";
import { DETECTOR_DEFAULTS } from "../../test/projectFixtures";
import { detectorSchema, detectorUi, sameDetector } from "./detectorModel";

afterEach(cleanup);

function sheet(kind: string, value: DetectorSpec, base: DetectorSpec = value) {
  const onChange = vi.fn<(next: DetectorSpec) => void>();
  render(
    <TooltipProvider>
      <SchemaValueForm
        schema={detectorSchema(schema as unknown as JsonSchema)!}
        value={{ detector: value }}
        baseline={{ detector: base }}
        ui={detectorUi(kind, value, DETECTOR_DEFAULTS)}
        columns={1}
        onValueChange={(next) =>
          onChange((next as { detector?: DetectorSpec | null }).detector ?? {})
        }
      />
    </TooltipProvider>,
  );
  return onChange;
}

describe("the detector sheet", () => {
  it("shows a ring grid its centre and confidence floor at the detector's values, and no corner options", () => {
    sheet("ringgrid", {});
    expect(screen.getByRole("heading", { name: "Rings" })).toBeTruthy();
    expect(screen.queryByRole("heading", { name: "Corners" })).toBeNull();
    expect(screen.queryByRole("switch", { name: /Measure blur/ })).toBeNull();
    const centre = screen.getByRole("radiogroup", { name: /Centre/ });
    expect(within(centre).getByRole("radio", { name: "Ellipse" })).toHaveProperty(
      "checked",
      true,
    );
    const floor = screen.getByRole<HTMLInputElement>("spinbutton", {
      name: /^Min confidence/,
    });
    expect(floor.value).toBe("");
    expect(floor.placeholder).toBe("0.03");
  });

  it("writes the confidence floor into a ring-grid block of its own, and marks it changed", () => {
    const onChange = sheet("ringgrid", { min_features_per_view: 8 });
    const floor = screen.getByRole("spinbutton", { name: /^Min confidence/ });
    fireEvent.change(floor, { target: { value: "0.17" } });
    fireEvent.blur(floor);
    const next = onChange.mock.lastCall![0];
    expect(next).toEqual({
      min_features_per_view: 8,
      ringgrid: { min_confidence: 0.17 },
    });
    cleanup();
    sheet("ringgrid", next, { min_features_per_view: 8 });
    expect(
      screen.getAllByRole("button", { name: /^Reset .* to baseline$/ }).length,
    ).toBeGreaterThan(0);
  });

  it("drops the ring-grid block with its last key", () => {
    const onChange = sheet("ringgrid", { ringgrid: { center_method: "photometric" } });
    const centre = screen.getByRole("radiogroup", { name: /Centre/ });
    fireEvent.click(within(centre).getByRole("radio", { name: "Ellipse" }));
    expect(onChange.mock.lastCall![0]).toEqual({});
  });

  it("offers Measure blur to a chessboard, under its corners, and to a PuzzleBoard", () => {
    const onChange = sheet("chessboard", {});
    expect(screen.queryByRole("heading", { name: "Rings" })).toBeNull();
    const blur = screen.getByRole("radiogroup", { name: /Measure blur/ });
    // Off, the detector's own value, while the manifest leaves it out.
    expect(within(blur).getByRole("radio", { name: "Off" })).toHaveProperty(
      "checked",
      true,
    );
    const corners = screen.getByRole("heading", { name: "Corners" });
    expect(
      corners.compareDocumentPosition(blur) & Node.DOCUMENT_POSITION_FOLLOWING,
    ).toBeTruthy();
    fireEvent.click(within(blur).getByRole("radio", { name: "On" }));
    expect(onChange.mock.lastCall![0]).toEqual({ measure_blur: true });
    cleanup();
    // Back to Off leaves the key out: the detector's own value.
    const off = sheet("puzzleboard", { measure_blur: true });
    const puzzle = screen.getByRole("radiogroup", { name: /Measure blur/ });
    expect(screen.getByRole("heading", { name: "Corners" })).toBeTruthy();
    fireEvent.click(within(puzzle).getByRole("radio", { name: "Off" }));
    expect(off.mock.lastCall![0]).toEqual({});
    cleanup();
    sheet("charuco", {});
    expect(screen.queryByRole("radiogroup", { name: /Measure blur/ })).toBeNull();
  });

  it("offers the corner refiner to every chessboard-like target, and the covariance to the ones that report it", () => {
    for (const kind of ["chessboard", "charuco", "puzzleboard"]) {
      sheet(kind, {});
      expect(screen.getByRole("heading", { name: "Corners" })).toBeTruthy();
      expect(screen.getByRole("switch", { name: /Refiner/ })).toBeTruthy();
      const covariance = screen.queryByRole("switch", { name: /Corner covariance/ });
      expect(covariance === null).toBe(kind === "puzzleboard");
      cleanup();
    }
    // A covariance a PuzzleBoard refuses stays where it can be cleared.
    sheet("puzzleboard", { chess_corners: { covariance: {} } });
    expect(screen.getByRole("switch", { name: /Corner covariance/ })).toBeTruthy();
    cleanup();
    // A refiner's parameters show the back end's defaults and write only what is changed.
    const onChange = sheet("chessboard", {
      chess_corners: { refiner: { radon_locator: {} } },
    });
    const distance = screen.getByRole<HTMLInputElement>("spinbutton", {
      name: /^Max distance/,
    });
    expect(distance.placeholder).toBe("1");
    expect(
      screen.getByRole<HTMLInputElement>("spinbutton", { name: /^Radon threshold/ })
        .placeholder,
    ).toBe("0.05");
    fireEvent.change(distance, { target: { value: "1.5" } });
    fireEvent.blur(distance);
    expect(onChange.mock.lastCall![0]).toEqual({
      chess_corners: { refiner: { radon_locator: { max_distance_px: 1.5 } } },
    });
    cleanup();
    sheet("chessboard", { chess_corners: { refiner: { saddle_point: {} } } });
    expect(
      screen.getByRole<HTMLInputElement>("spinbutton", { name: /^Radius/ }).placeholder,
    ).toBe("2");
    expect(
      screen.getByRole<HTMLInputElement>("spinbutton", { name: /^Max offset/ })
        .placeholder,
    ).toBe("1.5");
  });

  it("shows a manifest's Radon strategy, marked as deprecated", () => {
    const onChange = sheet("charuco", { chess_corners: { strategy: "radon" } });
    const strategy = screen.getByRole("radiogroup", { name: /^Strategy/ });
    expect(
      within(strategy).getByRole("radio", { name: "Radon (deprecated)" }),
    ).toHaveProperty("checked", true);
    fireEvent.click(within(strategy).getByRole("radio", { name: "ChESS" }));
    expect(onChange.mock.lastCall![0]).toEqual({});
  });

  it("marks the corner settings that go as deprecated", () => {
    sheet("charuco", { chess_corners: { refiner: { saddle_point: {} } } });
    for (const name of [
      /^Max offset \(deprecated\)/,
      /^Det margin \(deprecated\)/,
      /^Min \|det\| \(deprecated\)/,
    ]) {
      expect(screen.getByRole("spinbutton", { name })).toBeTruthy();
    }
    expect(screen.queryByRole("spinbutton", { name: /^Radius.*deprecated/ })).toBeNull();
    expect(
      screen.getByRole("switch", { name: /Corner covariance \(deprecated\)/ }),
    ).toBeTruthy();
  });

  it("offers the upscaled corner search to ChArUco only", () => {
    const onChange = sheet("charuco", {});
    const upscale = screen.getByRole("radiogroup", { name: /Upscale/ });
    fireEvent.click(within(upscale).getByRole("radio", { name: "On" }));
    expect(onChange.mock.lastCall![0]).toEqual({ chess_corners: { upscale_2x: true } });
    cleanup();
    for (const kind of ["chessboard", "puzzleboard"]) {
      sheet(kind, {});
      expect(screen.queryByRole("radiogroup", { name: /Upscale/ })).toBeNull();
      cleanup();
    }
    // Refused by the library there, so it stays where it can be cleared.
    sheet("puzzleboard", { chess_corners: { upscale_2x: false } });
    expect(screen.getByRole("radiogroup", { name: /Upscale/ })).toBeTruthy();
  });

  it("shows another family's settings while the manifest sets them, so they can be cleared", () => {
    // Blur measurement on a ring grid: refused by the library, offered here to turn off.
    const onChange = sheet("ringgrid", { measure_blur: true });
    const blur = screen.getByRole("radiogroup", { name: /Measure blur/ });
    fireEvent.click(within(blur).getByRole("radio", { name: "Off" }));
    expect(onChange.mock.lastCall![0]).toEqual({});
    cleanup();
    // A ring floor on a chessboard; an all-default block shows nothing.
    sheet("chessboard", { ringgrid: { min_confidence: 0.2 } });
    expect(screen.getByRole("heading", { name: "Rings" })).toBeTruthy();
    cleanup();
    sheet("chessboard", { ringgrid: {}, measure_blur: false });
    expect(screen.queryByRole("heading", { name: "Rings" })).toBeNull();
    cleanup();
    sheet("puzzleboard", { chess_corners: { min_corner_strength: 50 } });
    expect(screen.getByRole("heading", { name: "Corners" })).toBeTruthy();
  });

  it("tells settings apart by value, not by the order of their keys", () => {
    expect(
      sameDetector(
        { ringgrid: { min_confidence: 0.2, center_method: "photometric" } },
        { ringgrid: { center_method: "photometric", min_confidence: 0.2 } },
      ),
    ).toBe(true);
    expect(sameDetector({ measure_blur: true }, {})).toBe(false);
  });
});

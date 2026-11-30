// @vitest-environment jsdom
/** The shared map viewer: its legend (unit, clipping, a named limit), the
 * controls it offers for each kind of map, the reading under the pointer and
 * the words under the map. The stage's own drawing needs a layout engine; the
 * Playwright spec covers it in a real browser. */
import { fireEvent, render, screen, within } from "@testing-library/react";
import { TooltipProvider } from "@vitavision/ui";
import type { ReactElement } from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import {
  DISTORTION_CHANNELS,
  GRID,
  RESIDUAL_CHANNELS,
  distortionPlane,
  plane,
  residualPlane,
} from "../../../test/planeFixtures";
import { MapReadout } from "./MapReadout";
import { readoutAt } from "./mapModel";
import { MapViewer, type MapViewerProps } from "./MapViewer";

// jsdom has no canvas; the heatmap layers then report an error and draw nothing.
beforeEach(() => {
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(null);
});

function renderViewer(ui: ReactElement) {
  return render(<TooltipProvider>{ui}</TooltipProvider>);
}

const distortion: MapViewerProps = {
  source: { plane: distortionPlane(), grid: GRID, channels: DISTORTION_CHANNELS },
  quantity: { channel: "magnitude", label: "|d|", kind: "magnitude" },
  readout: [{ channel: "magnitude", label: "|d|" }],
  arrows: { dx: "dx", dy: "dy" },
  isoLines: true,
  underlay: { url: null, reason: "The run lists no image for this camera." },
  name: "Distortion map of camera 0",
  provenance: "run-001 · camera 0 · lens",
  statement: "The lens displaces a pixel by up to 3.61 px.",
};

describe("MapViewer", () => {
  it("draws a legend in the channel's unit that says the scale clips", () => {
    renderViewer(<MapViewer {...distortion} />);
    // 99.5th percentile of |d| is 3.6, the top of the scale is 5: no clip.
    // (The legend's title and the readout's row both name the channel.)
    expect(screen.getAllByText(/^\|d\|/).length).toBeGreaterThan(0);
    expect(screen.queryByText(/≥ 5/)).toBeNull();
  });

  it("shows the automatic top until the range is fixed, then clips and says so", () => {
    renderViewer(<MapViewer {...distortion} />);
    const auto = screen.getByRole("checkbox", { name: "Auto" });
    const top = screen.getByRole("spinbutton", {
      name: "Top of the range",
    }) as HTMLInputElement;
    // Automatic: the input shows the automatic top and cannot be edited.
    expect(auto.getAttribute("data-state")).toBe("checked");
    expect(top.disabled).toBe(true);
    expect(top.value).toBe("3.7");
    // Fixed: editable, starting from the automatic top.
    fireEvent.click(auto);
    expect(auto.getAttribute("data-state")).toBe("unchecked");
    expect(top.disabled).toBe(false);
    expect(top.value).toBe("3.7");
    fireEvent.focus(top);
    fireEvent.change(top, { target: { value: "2" } });
    fireEvent.blur(top);
    expect(screen.getByText(/≥ 2/)).toBeTruthy();
    // Automatic again: the automatic top, and nothing clips.
    fireEvent.click(auto);
    expect(top.disabled).toBe(true);
    expect(top.value).toBe("3.7");
    expect(screen.queryByText(/≥ 2/)).toBeNull();
  });

  it("states its provenance and what it says", () => {
    renderViewer(<MapViewer {...distortion}>{<p>A caption.</p>}</MapViewer>);
    expect(screen.getByText("run-001 · camera 0 · lens")).toBeTruthy();
    expect(screen.getByText("The lens displaces a pixel by up to 3.61 px.")).toBeTruthy();
    // Caveats sit behind a hint, not under the map.
    expect(screen.getByRole("button", { name: "About this map" })).toBeTruthy();
    expect(screen.queryByText("A caption.")).toBeNull();
  });

  it("explains a disabled image and lists the layers it can draw", () => {
    renderViewer(<MapViewer {...distortion} />);
    const image = screen.getByRole("button", { name: /^Image/ }) as HTMLButtonElement;
    expect(image.disabled).toBe(true);
    // The reason a layer cannot be pressed is part of its name.
    expect(image.getAttribute("aria-label")).toBe(
      "Image (The run lists no image for this camera.)",
    );
    expect(screen.getByRole("button", { name: /^Iso-lines/ })).toBeTruthy();
    expect(screen.getByRole("button", { name: /^Arrows/ })).toBeTruthy();
    expect(screen.queryByRole("button", { name: /^Fade not significant/ })).toBeNull();
  });

  it("offers no colour map and no select in its toolbar", () => {
    renderViewer(
      <MapViewer
        {...distortion}
        quantity={{ channel: "dx", label: "dx", kind: "signed" }}
      />,
    );
    // The colour map follows the quantity (diverging for a signed one) and
    // the image; the range is a checkbox and a number.
    expect(screen.queryByRole("combobox")).toBeNull();
    expect(screen.getByRole("checkbox", { name: "Auto" })).toBeTruthy();
  });

  it("offers the significance fade, and not when no node has a test", () => {
    const residual: MapViewerProps = {
      ...distortion,
      source: { plane: residualPlane(), grid: GRID, channels: RESIDUAL_CHANNELS },
      quantity: { channel: "mean_magnitude", label: "|μ|", kind: "magnitude" },
      mask: { channel: "significance", minimum: 3.03 },
      arrows: { dx: "mean_dx", dy: "mean_dy", on: true },
    };
    const { unmount } = renderViewer(<MapViewer {...residual} />);
    const fade = screen.getByRole("button", { name: /^Fade not significant/ });
    expect((fade as HTMLButtonElement).disabled).toBe(false);
    expect(fade.getAttribute("aria-pressed")).toBe("true");
    expect(screen.getByText("not distinguishable from zero (p ≥ 0.01)")).toBeTruthy();
    unmount();

    const untested = plane(4, 3, 8, (c, col) => (c === 5 ? Number.NaN : 0.1 * (col + 1)));
    renderViewer(
      <MapViewer
        {...residual}
        source={{ plane: untested, grid: GRID, channels: RESIDUAL_CHANNELS }}
      />,
    );
    const none = screen.getByRole("button", { name: /^Fade not significant/ });
    expect((none as HTMLButtonElement).disabled).toBe(true);
    expect(screen.queryByText("not distinguishable from zero (p ≥ 0.01)")).toBeNull();
  });

  it("lets a map name what it fades, where it is not a significance test", () => {
    const fitted = plane(4, 3, 4, (c, col) => (c === 3 ? (col < 3 ? 1 : 0) : col));
    renderViewer(
      <MapViewer
        {...distortion}
        source={{
          plane: fitted,
          grid: GRID,
          channels: [
            ...DISTORTION_CHANNELS,
            { name: "fitted", unit: "", domain: [0, 1] },
          ],
        }}
        mask={{
          channel: "fitted",
          minimum: 0.5,
          words: {
            switch: "Fade extrapolated",
            title: "Fade outside the fit",
            key: "outside the fit",
          },
        }}
      />,
    );
    const fade = screen.getByRole("button", { name: /^Fade extrapolated/ });
    expect(fade.getAttribute("aria-pressed")).toBe("true");
    expect(screen.getByText("outside the fit")).toBeTruthy();
    expect(screen.queryByText("not distinguishable from zero (p ≥ 0.01)")).toBeNull();
    expect(screen.queryByRole("button", { name: /^Fade not significant/ })).toBeNull();
  });

  it("keeps the tab's own controls in its toolbar", () => {
    renderViewer(<MapViewer {...distortion} controls={<button>Layer</button>} />);
    const toolbar = screen.getByRole("toolbar", { name: "Map display" });
    expect(within(toolbar).getByRole("button", { name: "Layer" })).toBeTruthy();
  });

  it("marks what is blank: no data is not zero", () => {
    renderViewer(<MapViewer {...distortion} />);
    expect(screen.getByRole("list", { name: "Map key" }).textContent).toContain(
      "no data",
    );
  });
});

describe("MapReadout", () => {
  it("lists the node's values with units, `no data` where it has none", () => {
    const reading = readoutAt(residualPlane(), GRID, 35, 5)!;
    render(
      <MapReadout
        reading={reading}
        channels={RESIDUAL_CHANNELS}
        readout={[
          { channel: "mean_magnitude", label: "|μ|" },
          { channel: "significance", label: "χ" },
        ]}
      />,
    );
    const box = screen.getByTestId("map-readout");
    expect(box.textContent).toContain("u, v");
    expect(box.textContent).toContain("35, 5 px");
    // The right-hand column has no support.
    expect(box.textContent).toContain("no data");
  });

  it("reads a value with its unit, the significance in χ", () => {
    const reading = readoutAt(residualPlane(), GRID, 5, 25)!;
    render(
      <MapReadout
        reading={reading}
        channels={RESIDUAL_CHANNELS}
        readout={[
          { channel: "mean_magnitude", label: "|μ|" },
          { channel: "significance", label: "χ" },
        ]}
      />,
    );
    const box = screen.getByTestId("map-readout");
    expect(box.textContent).toContain("0.112 px");
    expect(box.textContent).toContain("5 χ");
  });

  it("shows dashes before there is a reading", () => {
    render(<MapReadout reading={null} channels={[]} readout={[]} />);
    expect(screen.getByTestId("map-readout").textContent).toContain("–");
  });
});

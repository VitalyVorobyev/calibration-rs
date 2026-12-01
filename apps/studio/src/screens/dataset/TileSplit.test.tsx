// @vitest-environment jsdom
/** The tile row: it waits for the image's size, splits the camera into
 * tiles side by side or stacked, and one tile undoes the split. */
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { TooltipProvider } from "@vitavision/ui";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { CameraSource, ProjectViews } from "../../api/generated/types";
import { backend } from "../../test/shellKit";
import { TileSplit } from "./TileSplit";

const RealImage = globalThis.Image;

/** An `Image` that "loads" at once with a size of 96 × 72 px (jsdom loads
 * nothing). */
class SizedImage {
  naturalWidth = 96;
  naturalHeight = 72;
  onload: (() => void) | null = null;
  onerror: (() => void) | null = null;
  set src(_url: string) {
    queueMicrotask(() => this.onload?.());
  }
}

beforeEach(() => {
  backend();
  globalThis.Image = SizedImage as unknown as typeof Image;
});
afterEach(() => {
  cleanup();
  globalThis.Image = RealImage;
});

const strip: CameraSource = { id: "cam0", images: { kind: "glob", pattern: "*.png" } };
const views: ProjectViews = {
  cameras: ["cam0"],
  messages: [],
  views: [{ token: "0", images: ["frame_0001.png"] }],
};

function renderRow(cameras: CameraSource[], index = 0, v: ProjectViews | null = views) {
  const onChange = vi.fn<(next: CameraSource[]) => void>();
  render(
    <TooltipProvider>
      <TileSplit
        cameras={cameras}
        index={index}
        views={v}
        dataRoot="/data"
        disabled={false}
        onChange={onChange}
      />
    </TooltipProvider>,
  );
  return onChange;
}

describe("TileSplit", () => {
  it("waits for an image, then shows its size", async () => {
    renderRow([strip], 0, null);
    expect(screen.getByText("no image yet")).toBeTruthy();
    const count = screen.getByRole("spinbutton", { name: "Number of tiles of cam0" });
    expect(count.hasAttribute("disabled")).toBe(true);
    cleanup();
    renderRow([strip]);
    expect(await screen.findByText("96 × 72 px")).toBeTruthy();
  });

  it("splits side by side, or stacked when chosen first", async () => {
    const onChange = renderRow([strip]);
    await screen.findByText("96 × 72 px");
    const count = screen.getByRole("spinbutton", { name: "Number of tiles of cam0" });
    fireEvent.focus(count);
    fireEvent.change(count, { target: { value: "2" } });
    expect(onChange).toHaveBeenLastCalledWith([
      { ...strip, id: "cam0_0", roi_xywh: [0, 0, 48, 72] },
      { ...strip, id: "cam0_1", roi_xywh: [48, 0, 48, 72] },
    ]);

    fireEvent.click(screen.getByRole("button", { name: "Stacked" }));
    fireEvent.change(count, { target: { value: "3" } });
    expect(onChange).toHaveBeenLastCalledWith([
      { ...strip, id: "cam0_0", roi_xywh: [0, 0, 96, 24] },
      { ...strip, id: "cam0_1", roi_xywh: [0, 24, 96, 24] },
      { ...strip, id: "cam0_2", roi_xywh: [0, 48, 96, 24] },
    ]);
  });

  it("shows a split's count and layout, turns it, and undoes it with one tile", async () => {
    const tiles: CameraSource[] = [
      { ...strip, id: "cam0_0", roi_xywh: [0, 0, 48, 72] },
      { ...strip, id: "cam0_1", roi_xywh: [48, 0, 48, 72] },
    ];
    const onChange = renderRow(tiles, 0, { ...views, cameras: ["cam0_0", "cam0_1"] });
    await screen.findByText("96 × 72 px");
    const count = screen.getByRole("spinbutton", {
      name: "Number of tiles of cam0",
    }) as HTMLInputElement;
    expect(count.value).toBe("2");
    expect(
      screen.getByRole("button", { name: "Side by side" }).getAttribute("aria-pressed"),
    ).toBe("true");

    fireEvent.click(screen.getByRole("button", { name: "Stacked" }));
    expect(onChange).toHaveBeenLastCalledWith([
      { ...strip, id: "cam0_0", roi_xywh: [0, 0, 96, 36] },
      { ...strip, id: "cam0_1", roi_xywh: [0, 36, 96, 36] },
    ]);
    fireEvent.focus(count);
    fireEvent.change(count, { target: { value: "1" } });
    expect(onChange).toHaveBeenLastCalledWith([strip]);
  });
});

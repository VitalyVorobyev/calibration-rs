// @vitest-environment jsdom
/** The crossings' table and "Open snap…" over a mock back end. */
import {
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import { TooltipProvider } from "@vitavision/ui";
import type { ReactElement } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { setTransport, StudioError } from "../../../api";
import type { LaserCrossing } from "../../../api/generated/types";
import { createMockTransport, type CommandHandlers } from "../../../api/transport/mock";
import { crossingRows } from "./crossingModel";
import { CrossingsPanel } from "./CrossingsPanel";
import type { SnapCamera } from "./matchImages";
import { SnapDialog } from "./SnapDialog";

const mount = (ui: ReactElement) => render(<TooltipProvider>{ui}</TooltipProvider>);

afterEach(() => {
  cleanup();
  setTransport(null);
  vi.unstubAllGlobals();
});

const crossing = (
  cameras: [number, number],
  distance_m: number,
  mirror_angle_deg?: number,
): LaserCrossing => ({
  cameras,
  point: [0, 0, 0.2],
  normal: [0, 0, -1],
  distance_m,
  sigma_m: 8e-6,
  angle_deg: 60,
  ...(mirror_angle_deg === undefined ? {} : { mirror_angle_deg }),
});

const LIMITS = { warn_m: 1e-4, fail_m: 2e-4, min_mirror_angle_deg: 20 };

describe("the table of crossings", () => {
  it("says each verdict in words, and a row selects its crossing", () => {
    const onSelect = vi.fn();
    const crossings = [
      crossing([0, 1], -3e-4, 40),
      crossing([1, 2], 5e-5, 40),
      crossing([2, 3], 9e-4, 5),
    ];
    mount(
      <CrossingsPanel
        rows={crossingRows(crossings, LIMITS)}
        limits={LIMITS}
        selected="1-2"
        onSelect={onSelect}
      />,
    );
    const table = screen.getByRole("table", { name: "Laser crossings" });
    const rows = within(table).getAllByRole("row").slice(1);
    expect(rows.map((r) => r.textContent)).toEqual([
      "0–1−300.0 ± 8.060°40°failure",
      "1–2+50.0 ± 8.060°40°within",
      "2–3+900.0 ± 8.060°5°not judged",
    ]);
    expect(rows.map((r) => r.getAttribute("aria-current"))).toEqual([null, "true", null]);
    fireEvent.click(rows[0]!);
    expect(onSelect).toHaveBeenCalledWith("0-1");
  });

  it("gives an object's distances without a verdict", () => {
    mount(
      <CrossingsPanel
        rows={crossingRows([crossing([0, 1], -3e-4)], null)}
        limits={null}
        selected={null}
        onSelect={() => {}}
      />,
    );
    expect(screen.queryByText("Verdict")).toBeNull();
    expect(screen.queryByText("failure")).toBeNull();
    expect(screen.getByText("−300.0 ± 8.0")).toBeTruthy();
  });
});

const RUN = { dir: "/work/ring", id: "run-001" };
const CAMERAS: SnapCamera[] = [0, 1].map((i) => ({
  id: `cam${i}`,
  laser_images: { kind: "glob", pattern: `laser/cam${i}_*.png` },
}));

function snapBackend(names: string[], commands: CommandHandlers = {}) {
  const mock = createMockTransport({
    commands: {
      list_dir: ({ path }) => ({
        path: path ?? null,
        truncated: false,
        entries: names.map((name) => ({
          name,
          path: `${path}/${name}`,
          kind: "file",
          is_project: false,
        })),
      }),
      object_snap: () => ({
        lines: [{ camera: 0, points: 1 }],
        crossings: [],
        positions: { id: "xyz", len: 12, media_type: "application/x-f32" },
      }),
      ...commands,
    },
    resources: { blob: ({ id }) => `mock://${id}` },
  });
  setTransport(mock);
  return mock;
}

const image = (camera: string) =>
  screen.getByRole<HTMLInputElement>("textbox", { name: `Laser image of ${camera}` });
const measure = () => screen.getByRole<HTMLButtonElement>("button", { name: "Measure" });
async function type(folder: string) {
  const field = screen.getByRole("textbox", { name: "Snap folder" });
  fireEvent.change(field, { target: { value: folder } });
  fireEvent.keyDown(field, { key: "Enter" });
  await waitFor(() => expect(screen.queryByText("Measuring…")).toBeNull());
}

describe("Open snap", () => {
  beforeEach(() => {
    vi.stubGlobal("fetch", () =>
      Promise.resolve(new Response(Float32Array.from([1, 2, 3]).buffer)),
    );
  });

  const dialog = (onSnap = vi.fn()) => {
    mount(<SnapDialog run={RUN} cameras={CAMERAS} onSnap={onSnap} onClose={() => {}} />);
    return onSnap;
  };

  it("fills the cameras in from a folder and measures its images", async () => {
    const mock = snapBackend(["cam0_1.png", "cam1_1.png", "cam0_2.png"]);
    const onSnap = dialog();
    expect(measure().disabled).toBe(true);
    await type("/work/part");
    await waitFor(() => expect(image("cam1").value).toBe("cam1_1.png"));
    fireEvent.click(measure());
    await waitFor(() => expect(onSnap).toHaveBeenCalledTimes(1));
    expect(mock.calls).toContainEqual({
      command: "object_snap",
      args: {
        run: RUN,
        images: [
          { camera: 0, path: "/work/part/cam0_1.png" },
          { camera: 1, path: "/work/part/cam1_1.png" },
        ],
      },
    });
    const [snap] = onSnap.mock.calls[0] as [{ positions: Float32Array; target: null }];
    expect(Array.from(snap.positions)).toEqual([1, 2, 3]);
    expect(snap.target).toBeNull();
  });

  it("leaves names that say nothing to the user, by an absolute path too", async () => {
    const mock = snapBackend(["a.png", "b.png"]);
    dialog();
    await type("/work/part");
    await screen.findByText(/The names of its 2 images do not say which camera/);
    expect(measure().disabled).toBe(true);
    fireEvent.change(image("cam1"), { target: { value: "/other/b.png" } });
    fireEvent.click(measure());
    await waitFor(() =>
      expect(mock.calls).toContainEqual({
        command: "object_snap",
        args: { run: RUN, images: [{ camera: 1, path: "/other/b.png" }] },
      }),
    );
  });

  it("stays open with the back end's reason when the images are refused", async () => {
    snapBackend(["cam0_1.png"], {
      object_snap: () => {
        throw new StudioError({ kind: "invalid", message: "the image is 10×10" });
      },
    });
    const onSnap = dialog();
    await type("/work/part");
    await waitFor(() => expect(image("cam0").value).toBe("cam0_1.png"));
    fireEvent.click(measure());
    expect(await screen.findByText("the image is 10×10")).toBeTruthy();
    expect(onSnap).not.toHaveBeenCalled();
    expect(measure().disabled).toBe(false);
  });
});

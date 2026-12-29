// @vitest-environment jsdom
/** The scene's view and laser layer in the address, both ways. */
import { act, cleanup, render, screen } from "@testing-library/react";
import { MemoryRouter, useLocation } from "react-router";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { PLANAR_EXPORT_FIXTURE } from "../../../test/exportFixtures";
import { useStore } from "../../../store";
import { laserPointsPath, useSceneAddress, viewParam } from "./useSceneAddress";

const PLACE = "?project=%2Fd&run=run-001";

function Probe({ views }: { views: number }) {
  const { laser, setLaser } = useSceneAddress(views);
  const { search } = useLocation();
  return (
    <>
      <p data-testid="state">{`${laser} ${useStore((s) => s.selectedPose)}`}</p>
      <p data-testid="search">{search}</p>
      <button onClick={() => setLaser(!laser)}>toggle</button>
    </>
  );
}

const open = (search: string, views = 5) =>
  render(
    <MemoryRouter initialEntries={[`/inspect/scene${search}`]}>
      <Probe views={views} />
    </MemoryRouter>,
  );
const text = (id: string) => screen.getByTestId(id).textContent;

beforeEach(() => {
  useStore
    .getState()
    .showRun(
      { dir: "/d", id: "run-001" },
      { export: PLANAR_EXPORT_FIXTURE, image_root: null },
    );
  useStore.getState().setSelectedPose(0, "A");
});
afterEach(cleanup);

describe("the scene's address", () => {
  it("opens the view and layer it names", () => {
    open(`${PLACE}&laser=1&view=3`);
    expect(text("state")).toBe("true 3");
    expect(text("search")).toBe(`${PLACE}&laser=1&view=3`);
  });

  it("follows the selected view while the layer is on", () => {
    open(`${PLACE}&laser=1&view=3`);
    act(() => useStore.getState().setSelectedPose(1, "A"));
    expect(text("search")).toBe(`${PLACE}&laser=1&view=1`);
    act(() => screen.getByText("toggle").click());
    expect(text("search")).toBe(PLACE);
    act(() => useStore.getState().setSelectedPose(2, "A"));
    expect(text("search")).toBe(PLACE);
  });

  it("corrects a view the run does not have", () => {
    open(`${PLACE}&laser=1&view=9`);
    expect(text("state")).toBe("true 0");
    expect(text("search")).toBe(`${PLACE}&laser=1&view=0`);
  });

  it("waits for the run it names", () => {
    open("?project=%2Fd&run=run-002&laser=1&view=3");
    expect(text("state")).toBe("true 0");
    expect(text("search")).toContain("view=3");
    act(() =>
      useStore
        .getState()
        .showRun(
          { dir: "/d", id: "run-002" },
          { export: PLANAR_EXPORT_FIXTURE, image_root: null },
        ),
    );
    expect(text("state")).toBe("true 3");
  });

  it("is made for a link from another tab", () => {
    expect(laserPointsPath("/inspect/quality", PLACE, 2)).toBe(
      `/inspect/scene${PLACE}&laser=1&view=2`,
    );
    expect(viewParam("?view=2")).toBe(2);
    expect(viewParam("?view=-2")).toBeNull();
    expect(viewParam("")).toBeNull();
  });
});

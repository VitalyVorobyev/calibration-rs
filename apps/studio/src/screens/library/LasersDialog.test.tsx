// @vitest-environment jsdom
/** "Calibrate lasers…" over a mock back end: from a run's menu to the
 * created project, and what stops it. */
import { cleanup, fireEvent, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { StudioError } from "../../api/transport";
import type { LaserProjectDraft, ProjectSpec, RunInfo } from "../../api/generated/types";
import type { CommandHandlers } from "../../api/transport/mock";
import { useProjectDialog } from "../../project/dialogs";
import { useProject } from "../../project/projectStore";
import { calibratedRun, projectView } from "../../test/projectFixtures";
import { backend, renderShell, resetShellStores } from "../../test/shellKit";
import { LASERS_DRAFT, laserViews } from "./__fixtures__/lasersFixtures";

afterEach(() => {
  cleanup();
  useProjectDialog.setState({ open: null });
  resetShellStores();
});

const DIR = "/data/rig";

function rigRun(id: string): RunInfo {
  const run = calibratedRun(DIR, id);
  if (run.state.kind !== "recorded") throw new Error("fixture");
  const summary = { ...run.state.summary, kind: "rig_handeye" as const };
  return { ...run, state: { ...run.state, summary } };
}

/** The laser images of camera `i` in a spec the page sent. */
const images = (spec: ProjectSpec | null | undefined, i: number) =>
  typeof spec?.dataset.manifest === "object"
    ? spec.dataset.manifest.cameras[i]?.laser_images
    : undefined;

/** A back end that drafts `draft` and pairs each camera that names laser
 * images in full. */
function drafting(draft: LaserProjectDraft, commands: CommandHandlers = {}) {
  return backend(undefined, {
    commands: {
      draft_laser_project: () => draft,
      project_views: ({ spec }) =>
        laserViews([0, 1].map((i) => (images(spec, i) ? 20 : 0))),
      create_project: ({ dir }) => projectView(dir),
      ...commands,
    },
  });
}

async function openDialog() {
  useProjectDialog.getState().show({ kind: "lasers", dir: DIR, run: "run-001" });
  renderShell();
  await screen.findByRole("dialog", { name: "Calibrate lasers" });
}

const field = (name: string) => screen.findByRole<HTMLInputElement>("textbox", { name });
const createButton = () =>
  screen.getByRole<HTMLButtonElement>("button", { name: "Create project" });
const pasteApexes = async (text: string) =>
  fireEvent.paste(await field("Laser apex x of cam0, mm"), {
    clipboardData: { getData: () => text },
  });

describe("Calibrate lasers", () => {
  it("is offered in the menu of a rig hand-eye run and of no other", async () => {
    const mock = drafting(LASERS_DRAFT);
    useProject.setState({
      project: projectView(DIR, [rigRun("run-001"), calibratedRun(DIR, "run-002")]),
    });
    renderShell("/calibrate");
    const menu = async (id: string) =>
      fireEvent.keyDown(
        await screen.findByRole("button", { name: `Actions for ${id}` }),
        {
          key: "Enter",
        },
      );
    await menu("run-002");
    await screen.findByRole("menuitem", { name: "Copy run id" });
    expect(screen.queryByRole("menuitem", { name: "Calibrate lasers…" })).toBeNull();
    fireEvent.keyDown(screen.getByRole("menu"), { key: "Escape" });
    await menu("run-001");
    fireEvent.click(await screen.findByRole("menuitem", { name: "Calibrate lasers…" }));
    await screen.findByRole("dialog", { name: "Calibrate lasers" });
    await waitFor(() =>
      expect(mock.calls).toContainEqual({
        command: "draft_laser_project",
        args: { dir: DIR, run: "run-001" },
      }),
    );
  });

  it("says what is missing, takes it, and creates the project", async () => {
    const mock = drafting(LASERS_DRAFT);
    await openDialog();
    await screen.findByText(
      "Missing: laser images of cam1; x, y, z of the laser apex of cam0, cam1.",
    );
    expect(createButton().disabled).toBe(true);
    expect(screen.getByTestId("found-cam0").textContent).toBe("20 of 20");
    expect(screen.getByTestId("found-cam1").textContent).toBe("none found");

    fireEvent.change(await field("Laser images of cam1"), {
      target: { value: "cam1/line_*.png" },
    });
    await waitFor(() =>
      expect(screen.getByTestId("found-cam1").textContent).toBe("20 of 20"),
    );
    await pasteApexes("0\t60\t0\n1\t61\t2");
    expect((await field("Laser apex y of cam1, mm")).value).toBe("61");
    await waitFor(() => expect(createButton().disabled).toBe(false));
    fireEvent.click(createButton());

    await waitFor(() =>
      expect(screen.getByTestId("where").textContent).toMatch(
        /^\/calibrate\?.*rig-lasers/,
      ),
    );
    expect(screen.queryByRole("dialog")).toBeNull();
    const sent = mock.calls.find((c) => c.command === "create_project")?.args as {
      dir: string;
      spec: ProjectSpec;
    };
    expect(sent.dir).toBe("/data/rig-lasers");
    expect(images(sent.spec, 1)).toEqual({ kind: "glob", pattern: "cam1/line_*.png" });
    expect(sent.spec.config).toEqual({
      ...LASERS_DRAFT.spec.config,
      laser_apexes_cam: [
        [0, 0.06, 0],
        [0.001, 0.061, 0.002],
      ],
    });
  });

  it("needs no apexes once the lines are straight", async () => {
    drafting(LASERS_DRAFT);
    await openDialog();
    fireEvent.click(await screen.findByRole("checkbox", { name: /Lines may be arcs/ }));
    await screen.findByText("Missing: laser images of cam1.");
  });

  it("says what is wrong with a pasted table and keeps the fields", async () => {
    drafting(LASERS_DRAFT);
    await openDialog();
    await pasteApexes("0 60 0");
    expect((await screen.findByRole("alert")).textContent).toBe(
      "The pasted table has 1 row for 2 cameras.",
    );
    expect((await field("Laser apex x of cam0, mm")).value).toBe("");
  });

  it("shows the library's refusal of the run instead of the form", async () => {
    const refused = "upstream.laser_scatter: a laser line on a covered target needs it";
    drafting({ ...LASERS_DRAFT, refused });
    await openDialog();
    await screen.findByText(new RegExp(refused));
    expect(screen.queryByRole("textbox")).toBeNull();
    expect(createButton().disabled).toBe(true);
  });

  it("says why a run has no draft, and why a project was not created", async () => {
    const refuse = (message: string) => () => {
      throw new StudioError({ kind: "invalid", message });
    };
    drafting(LASERS_DRAFT, { draft_laser_project: refuse("run-001 is not a rig run") });
    await openDialog();
    await screen.findByText("run-001 is not a rig run");
    expect(createButton().disabled).toBe(true);
    cleanup();

    drafting(LASERS_DRAFT, {
      project_views: () => laserViews([20, 20]),
      create_project: refuse("the folder is taken"),
    });
    await openDialog();
    fireEvent.change(await field("Laser images of cam1"), {
      target: { value: "b/*.png" },
    });
    await pasteApexes("0 60 0\n1 61 2");
    await waitFor(() => expect(createButton().disabled).toBe(false));
    fireEvent.click(createButton());
    await screen.findByText("the folder is taken");
    expect(screen.getByRole("dialog", { name: "Calibrate lasers" })).toBeTruthy();
  });
});

// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { getAtPath, type JsonSchema } from "@vitavision/forms";
import { TooltipProvider } from "@vitavision/ui";
import { afterEach, describe, expect, it } from "vitest";
import type { DatasetSpec } from "../../../api/generated/types";
import datasetSchema from "../../../../../../schemas/dataset_spec.json";
import { fieldsComplete, fieldsUi, fieldsValue } from "./fieldsModel";
import { FieldsQuestion } from "./FieldsQuestion";
import { answer, layoutQuestions, openFields, questionFor } from "./newProjectModel";

afterEach(cleanup);

const schema = datasetSchema as unknown as JsonSchema;

/** A sniffed rig hand-eye draft whose pose file's header did not map. */
const unmapped = {
  version: 1,
  topology: "rig_handeye",
  cameras: [
    { id: "Cam1", images: { kind: "glob", pattern: "Cam1_*.png" } },
    { id: "Cam2", images: { kind: "glob", pattern: "Cam2_*.png" } },
  ],
  target: { kind: "chessboard", rows: 0, cols: 0, square_size_m: 0 },
  robot_poses: { path: "poses.csv", format: "csv" },
  _unresolved: ["pose_pairing", "robot_poses.columns", "pose_convention", "target"],
} as unknown as DatasetSpec;

/** The same draft with the header read: the convention pre-filled, open. */
const mapped = {
  ...unmapped,
  robot_poses: {
    path: "poses.csv",
    format: "csv",
    columns: { pose_id: "id", tx: "x", ty: "y", tz: "z", rotation: ["a", "b", "c"] },
  },
  pose_pairing: { kind: "by_index" },
  pose_convention: {
    transform: "t_base_tcp",
    rotation_format: "euler_zyx_deg",
    translation_units: "mm",
  },
  _unresolved: [
    "pose_convention.transform",
    "pose_convention.rotation_format",
    "pose_convention.translation_units",
    "target",
  ],
} as unknown as DatasetSpec;

describe("the open fields of a sniffed draft", () => {
  it("are each answerable in the dialog: none is sent to another form", () => {
    // Every field the sniffer leaves open, but the target (the next step's).
    const every = {
      ...unmapped,
      _unresolved: [
        "cameras",
        "topology",
        "pose_pairing",
        "robot_poses.columns",
        "pose_convention",
        "pose_convention.transform",
        "pose_convention.rotation_format",
        "pose_convention.translation_units",
        "target",
      ],
    } as unknown as DatasetSpec;
    const readings = [{ summary: "2 cameras", spec: every }];
    const questions = layoutQuestions(every, readings, schema);
    expect(questions.map((q) => q.path)).toEqual(
      openFields(every).filter((p) => p !== "target"),
    );
    for (const q of questions) expect(q.control.kind, q.path).not.toBe("form");
    // The pre-filled convention is three choices, each with its meaning.
    const rotation = questionFor("pose_convention.rotation_format", mapped, schema);
    expect(rotation.control.kind).toBe("choice");
    if (rotation.control.kind === "choice") {
      expect(
        rotation.control.options.find((o) => o.value === "euler_zyx_deg")?.note,
      ).toBe("Z-Y-X Euler angles in degrees (KUKA A, B, C)");
      expect(
        rotation.control.options.find((o) => o.value === "axis_angle_rad")?.note,
      ).toBe("rotation vector in radians (UR)");
    }
    for (const path of ["pose_convention.transform", "pose_convention.translation_units"])
      expect(questionFor(path, mapped, schema).control.kind).toBe("choice");
  });

  it("asks the pose columns from an empty map, complete once every name is given", () => {
    const shown = fieldsValue(unmapped, "robot_poses.columns", schema);
    expect(getAtPath(shown, "robot_poses.columns")).toEqual({
      tx: "",
      ty: "",
      tz: "",
      rotation: [],
    });
    expect(fieldsComplete(shown, "robot_poses.columns", schema)).toBe(false);
    const filled = answer(shown, "robot_poses.columns", {
      tx: "x",
      ty: "y",
      tz: "z",
      rotation: ["a", "b", "c"],
    });
    expect(fieldsComplete(filled, "robot_poses.columns", schema)).toBe(true);
    expect(openFields(filled)).not.toContain("robot_poses.columns");
    // An empty name is not an answer.
    const blank = answer(shown, "robot_poses.columns", {
      tx: "x",
      ty: "",
      tz: "z",
      rotation: ["a"],
    });
    expect(fieldsComplete(blank, "robot_poses.columns", schema)).toBe(false);
  });

  it("seeds a whole convention and a pairing complete, for a person to confirm", () => {
    for (const path of ["pose_convention", "pose_pairing"]) {
      const shown = fieldsValue(unmapped, path, schema);
      expect(getAtPath(shown, path), path).toBeTruthy();
      expect(fieldsComplete(shown, path, schema), path).toBe(true);
      // Shown, not taken: the field is still open.
      expect(openFields(shown)).toContain(path);
    }
    expect(fieldsComplete(unmapped, "pose_convention", schema)).toBe(false);
    const regex = {
      ...unmapped,
      pose_pairing: { kind: "shared_filename_token", regex: "", group: "view" },
    } as unknown as DatasetSpec;
    expect(fieldsComplete(regex, "pose_pairing", schema)).toBe(false);
  });

  it("lays out only the field asked, with the Dataset form's labels", () => {
    const ui = fieldsUi(unmapped, "robot_poses.columns", schema).fields!;
    expect(ui["cameras"]).toEqual({ hidden: true });
    expect(ui["robot_poses.path"]).toEqual({ hidden: true });
    expect(ui["robot_poses.format"]).toEqual({ hidden: true });
    expect(ui["robot_poses"]).toMatchObject({ presence: "implicit", frame: false });
    expect(ui["robot_poses.columns"]).toMatchObject({ hidden: false });
    const conv = fieldsUi(unmapped, "pose_convention", schema).fields!;
    expect(conv["pose_convention.rotation_format"]?.enumLabels?.["euler_zyx_deg"]).toBe(
      "Euler ZYX (deg)",
    );
  });
});

describe("a structure question as rendered", () => {
  it("confirms the pose columns only once they are filled in", () => {
    let draft = unmapped;
    const question = questionFor("robot_poses.columns", draft, schema);
    const view = () => (
      <TooltipProvider>
        <FieldsQuestion
          question={question}
          manifest={draft}
          schema={schema}
          disabled={false}
          onEdit={(next) => (draft = next)}
          onAnswer={(v) => (draft = answer(draft, question.path, v))}
        />
      </TooltipProvider>
    );
    const { rerender } = render(view());
    const confirm = screen.getByRole("button", {
      name: "Confirm: Which columns of the pose file hold the pose?",
    });
    expect((confirm as HTMLButtonElement).disabled).toBe(true);
    // The other fields of the pose source are not asked.
    expect(screen.queryByRole("textbox", { name: /^Path/ })).toBeNull();

    draft = answer(draft, "robot_poses.columns", {
      tx: "x",
      ty: "y",
      tz: "z",
      rotation: ["a", "b", "c"],
    });
    draft = { ...draft, _unresolved: [...openFields(draft), "robot_poses.columns"] };
    rerender(view());
    const ready = screen.getByRole("button", {
      name: "Confirm: Which columns of the pose file hold the pose?",
    });
    expect((ready as HTMLButtonElement).disabled).toBe(false);
    fireEvent.click(ready);
    expect(openFields(draft)).not.toContain("robot_poses.columns");
    expect(draft.robot_poses?.columns?.rotation).toEqual(["a", "b", "c"]);
  });
});

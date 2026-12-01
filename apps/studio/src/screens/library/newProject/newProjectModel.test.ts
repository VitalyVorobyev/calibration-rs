import type { JsonSchema } from "@vitavision/forms";
import { describe, expect, it } from "vitest";
import type { DatasetSpec } from "../../../api/generated/types";
import {
  answer,
  blockedAt,
  chooseReading,
  close,
  createSpec,
  dataFolder,
  defaultName,
  defaultProjectDir,
  isEditable,
  openFields,
  previewSpec,
  questionFor,
  readingQuestion,
  reopen,
  slug,
  sniffReadings,
  withCameras,
  type CreateDraft,
} from "./newProjectModel";
import { splitCameras } from "../../dataset/tilesModel";

const SCHEMA = {
  type: "object",
  properties: {
    pose_convention: { $ref: "#/$defs/PoseConvention" },
    robot_poses: { type: "object", properties: { path: { type: "string" } } },
    target: { type: "object", properties: { cols: { type: "integer" } } },
  },
  $defs: {
    PoseConvention: {
      type: "object",
      properties: {
        transform: { $ref: "#/$defs/Transform" },
        translation_units: { $ref: "#/$defs/Units" },
      },
    },
    Transform: { enum: ["t_base_tcp", "t_tcp_base"], type: "string" },
    Units: {
      oneOf: [
        { const: "m", type: "string" },
        { const: "mm", type: "string" },
      ],
    },
  },
} as unknown as JsonSchema;

const sniffed = {
  version: 1,
  topology: "single_cam_handeye",
  cameras: [{ id: "cam0", images: { kind: "glob", pattern: "*.png" } }],
  target: { kind: "chessboard", rows: 0, cols: 0, square_size_m: 0 },
  pose_convention: {
    transform: "t_base_tcp",
    translation_units: "m",
    rotation_format: "matrix4x4_row_major",
  },
  _unresolved: ["pose_convention.transform", "target"],
} as unknown as DatasetSpec;

describe("questions", () => {
  it("asks an enum field as a choice of its values, with what each means", () => {
    const q = questionFor("pose_convention.transform", sniffed, SCHEMA);
    expect(q.text).toBe("What does each robot pose row hold?");
    expect(q.control).toEqual({
      kind: "choice",
      options: [
        {
          value: "t_base_tcp",
          label: "t_base_tcp",
          note: "the tool's pose in the robot base frame",
        },
        {
          value: "t_tcp_base",
          label: "t_tcp_base",
          note: "the base's pose in the tool frame",
        },
      ],
    });
  });

  it("reads a oneOf of constants as choices too, and a string as text", () => {
    const units = questionFor("pose_convention.translation_units", sniffed, SCHEMA);
    expect(units.control).toMatchObject({ kind: "choice" });
    expect(
      units.control.kind === "choice" && units.control.options.map((o) => o.value),
    ).toEqual(["m", "mm"]);
    expect(questionFor("robot_poses.path", sniffed, SCHEMA).control).toEqual({
      kind: "text",
    });
  });

  it("sends the target to its own step and asks a structure as fields of its own", () => {
    expect(questionFor("target", sniffed, SCHEMA).control).toEqual({
      kind: "form",
      where: "the Target step",
    });
    expect(questionFor("pose_convention", sniffed, SCHEMA).control).toEqual({
      kind: "fields",
    });
    const odd = questionFor("something.else", sniffed, SCHEMA);
    expect(odd.text).toBe("Set something.else");
    expect(odd.control.kind).toBe("fields");
  });
});

describe("answering", () => {
  it("sets the value and closes the field, keeping the others open", () => {
    const next = answer(sniffed, "pose_convention.transform", "t_tcp_base");
    expect(next.pose_convention?.transform).toBe("t_tcp_base");
    expect(openFields(next)).toEqual(["target"]);
    expect(openFields(sniffed)).toEqual(["pose_convention.transform", "target"]);
  });

  it("drops _unresolved once nothing is open", () => {
    const next = close(
      answer(sniffed, "pose_convention.transform", "t_base_tcp"),
      "target",
    );
    expect("_unresolved" in next).toBe(false);
  });
});

describe("a camera split into tiles", () => {
  const size = { width: 96, height: 72 };
  const planar = {
    ...close(sniffed, "pose_convention.transform"),
    topology: "planar_intrinsics",
  } as DatasetSpec;

  it("asks the topology again and pairs the tiles by order", () => {
    const tiled = withCameras(
      planar,
      splitCameras(planar.cameras, 0, size, 2, "horizontal"),
    );
    expect(tiled.cameras.map((c) => [c.id, c.roi_xywh])).toEqual([
      ["cam0_0", [0, 0, 48, 72]],
      ["cam0_1", [48, 0, 48, 72]],
    ]);
    // The workflow is not guessed: it stays as it was, asked again.
    expect(tiled.topology).toBe("planar_intrinsics");
    expect(openFields(tiled)).toEqual(["target", "topology"]);
    expect(tiled.pose_pairing).toEqual({ kind: "by_index" });
  });

  it("keeps a pairing already given, and asks nothing for a split of a split", () => {
    const token = {
      kind: "shared_filename_token",
      regex: "(?<v>\\d+)",
      group: "v",
    } as const;
    const rig = { ...answer(planar, "topology", "rig_extrinsics"), pose_pairing: token };
    const two = withCameras(rig, splitCameras(rig.cameras, 0, size, 2, "vertical"));
    expect(two.pose_pairing).toEqual(token);
    expect(openFields(two)).toEqual(["target", "topology"]);
    const confirmed = answer(two, "topology", "rig_extrinsics");
    const three = withCameras(
      confirmed,
      splitCameras(two.cameras, 0, size, 3, "vertical"),
    );
    expect(openFields(three)).toEqual(["target"]);
  });

  it("restores the single camera when undone, asking the topology again", () => {
    const tiled = answer(
      withCameras(planar, splitCameras(planar.cameras, 0, size, 3, "horizontal")),
      "topology",
      "rig_extrinsics",
    );
    const undone = withCameras(
      tiled,
      splitCameras(tiled.cameras, 1, size, 1, "horizontal"),
    );
    expect(undone.cameras).toEqual(planar.cameras);
    expect(openFields(undone)).toEqual(["target", "topology"]);
    expect(reopen(undone, "topology")).toBe(undone);
  });
});

describe("blockedAt", () => {
  const none = { product: "", id: "", label: "" };
  const folder = { kind: "folder" as const, folder: "/lib/set1" };

  it("holds each step until what it asks is answered", () => {
    expect(blockedAt("data", { source: null, manifest: null, device: none })).toMatch(
      /Pick a folder/,
    );
    expect(
      blockedAt("data", { source: folder, manifest: sniffed, device: none }),
    ).toBeNull();
    // The target is the next step's to settle, not the layout's.
    expect(
      blockedAt("layout", { source: folder, manifest: sniffed, device: none }),
    ).toMatch(/1 field is still open/);
    const decided = answer(sniffed, "pose_convention.transform", "t_base_tcp");
    expect(
      blockedAt("layout", { source: folder, manifest: decided, device: none }),
    ).toBeNull();
    expect(
      blockedAt("target", { source: folder, manifest: decided, device: none }),
    ).toMatch(/Describe the target/);
    expect(
      blockedAt("target", {
        source: folder,
        manifest: close(decided, "target"),
        device: none,
      }),
    ).toBeNull();
  });

  it("does not hold a referenced manifest it cannot edit, nor an empty device", () => {
    const referenced = { kind: "manifest" as const, path: "/lib/d.toml", embed: false };
    expect(
      blockedAt("layout", { source: referenced, manifest: sniffed, device: none }),
    ).toBeNull();
    expect(
      blockedAt("target", { source: referenced, manifest: sniffed, device: none }),
    ).toBeNull();
    expect(
      blockedAt("device", {
        source: referenced,
        manifest: sniffed,
        device: { ...none, product: "P" },
      }),
    ).toMatch(/needs an id/);
    expect(
      blockedAt("device", { source: referenced, manifest: sniffed, device: none }),
    ).toBeNull();
  });
});

describe("the project to create", () => {
  const draft = (over: Partial<CreateDraft>): CreateDraft => ({
    source: { kind: "folder", folder: "/lib/captures/set1" },
    manifest: sniffed,
    name: " Bench ",
    device: { product: "Stereo-X1", id: "SN1", label: "" },
    projectDir: "/lib/Stereo-X1/Bench",
    ...over,
  });

  it("writes the manifest inline with its data folder relative to the project", () => {
    const spec = createSpec(draft({}));
    expect(spec).toMatchObject({
      version: 2,
      name: "Bench",
      device: { id: "SN1", product: "Stereo-X1" },
      dataset: { root: "../../captures/set1" },
    });
    expect(spec.device).not.toHaveProperty("label");
  });

  it("references a manifest file, or embeds it with the folder it lies in", () => {
    const source = {
      kind: "manifest" as const,
      path: "/lib/captures/dataset.toml",
      embed: false,
    };
    const referenced = createSpec(
      draft({ source, device: { product: "", id: "", label: "" } }),
    );
    expect(referenced.dataset).toEqual({ manifest: "../../captures/dataset.toml" });
    expect(referenced.device).toBeUndefined();
    const embedded = createSpec(draft({ source: { ...source, embed: true } }));
    expect(embedded.dataset).toMatchObject({ root: "../../captures" });
  });

  it("previews against the data folder itself", () => {
    expect(previewSpec(sniffed).dataset).toMatchObject({ root: "." });
    expect(
      dataFolder({ kind: "manifest", path: "/a/b/dataset.toml", embed: false }),
    ).toBe("/a/b");
    expect(isEditable({ kind: "manifest", path: "/a/b.toml", embed: false })).toBe(false);
    expect(isEditable({ kind: "folder", folder: "/a" })).toBe(true);
  });
});

describe("readings of a folder", () => {
  const two = {
    ...sniffed,
    cameras: [
      { id: "cam0", images: { kind: "glob", pattern: "a_*.png" } },
      { id: "cam1", images: { kind: "glob", pattern: "b_*.png" } },
    ],
    _unresolved: ["cameras", "target"],
  } as unknown as DatasetSpec;
  const one = {
    ...sniffed,
    cameras: [
      {
        id: "cam0",
        images: { kind: "glob", pattern: "a_*.png" },
        laser_images: { kind: "glob", pattern: "b_*.png" },
      },
    ],
    _unresolved: ["cameras", "target"],
  } as unknown as DatasetSpec;

  it("lists the draft first, and nothing for a folder that reads one way", () => {
    expect(sniffReadings({ spec: sniffed, alternatives: [] })).toEqual([]);
    const readings = sniffReadings({
      spec: two,
      alternatives: [{ summary: "1 camera (cam0) with laser frames", spec: one }],
    });
    expect(readings.map((r) => r.summary)).toEqual([
      "2 cameras (cam0, cam1), as drafted",
      "1 camera (cam0) with laser frames",
    ]);
    const q = readingQuestion(readings);
    expect(q.path).toBe("cameras");
    expect(q.control).toEqual({
      kind: "choice",
      options: [
        { value: "0", label: "2 cameras (cam0, cam1), as drafted" },
        { value: "1", label: "1 camera (cam0) with laser frames" },
      ],
    });
  });

  it("takes the chosen reading's manifest and settles cameras", () => {
    const readings = sniffReadings({
      spec: two,
      alternatives: [{ summary: "laser", spec: one }],
    });
    const chosen = chooseReading(readings, 1);
    expect(chosen.cameras).toHaveLength(1);
    expect(openFields(chosen)).toEqual(["target"]);
    const source = { kind: "folder" as const, folder: "/lib/set1" };
    const device = { product: "", id: "", label: "" };
    expect(blockedAt("layout", { source, manifest: two, device })).not.toBeNull();
    expect(blockedAt("layout", { source, manifest: chosen, device })).toBeNull();
  });
});

describe("names and device", () => {
  it("makes folder names and the default project folder", () => {
    expect(slug(" Line scanner / v2 ")).toBe("Line-scanner-v2");
    expect(defaultProjectDir("/lib", "Line scanner", "Bench 1")).toBe(
      "/lib/Line-scanner/Bench-1",
    );
    expect(defaultProjectDir("/lib", "", "Bench")).toBe("/lib/Bench");
    expect(defaultProjectDir("/lib", "", "///")).toBe("/lib/project");
    expect(defaultName({ kind: "folder", folder: "/lib/captures/set1/" })).toBe("set1");
  });
});

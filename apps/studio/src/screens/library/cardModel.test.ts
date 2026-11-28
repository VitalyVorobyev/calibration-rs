import { describe, expect, it } from "vitest";
import type { ProjectEntry, RootFolder, SampleInfo } from "../../api/generated/types";
import {
  downloadedSampleDir,
  licenceLabel,
  projectFacts,
  projectSubtitle,
  rmsText,
  sampleFacts,
} from "./cardModel";
import { projectRow } from "./libraryModel";

const ROOTS: RootFolder[] = [
  { path: "/data", samples: false },
  { path: "/cache/samples/", samples: true },
];

const entry = (dir: string, device: ProjectEntry["device"] = null): ProjectEntry => ({
  name: dir.split("/").pop() ?? dir,
  dir,
  device,
  runs: [],
  topology: "planar_intrinsics",
});

const SAMPLE: SampleInfo = {
  id: "kuka_1",
  title: "KUKA arm · eye-in-hand",
  description: "",
  topology: "single_cam_handeye",
  target: { kind: "chessboard", rows: 17, cols: 28, square_size_m: 0.02 },
  cameras: 1,
  robot: true,
  laser: false,
  licence: "NOASSERTION",
};

describe("downloadedSampleDir", () => {
  it("finds the project of the sample in the samples' folder only", () => {
    const projects = [entry("/data/kuka_1"), entry("/cache/samples/kuka_1")];
    expect(downloadedSampleDir("kuka_1", projects, ROOTS)).toBe("/cache/samples/kuka_1");
    expect(downloadedSampleDir("ds8", projects, ROOTS)).toBeNull();
    expect(downloadedSampleDir("kuka_1", projects, [ROOTS[0]!])).toBeNull();
  });
});

describe("the facts on a card", () => {
  it("names a sample's workflow, cameras and extras", () => {
    expect(sampleFacts(SAMPLE)).toEqual([
      "Single-camera hand-eye",
      "1 camera",
      "robot poses",
    ]);
    expect(sampleFacts({ ...SAMPLE, cameras: 3, laser: true }).slice(1)).toEqual([
      "3 cameras",
      "robot poses",
      "laser",
    ]);
    expect(licenceLabel("NOASSERTION")).toBe("no licence stated");
    expect(licenceLabel("Apache-2.0")).toBe("Apache-2.0");
  });

  it("writes a project's device, runs and RMS", () => {
    const row = projectRow(entry("/data/a", { id: "SN1", product: "Stereo-X1" }));
    expect(projectSubtitle(row, "a")).toBe("Stereo-X1 · SN1");
    expect(projectSubtitle(projectRow(entry("/data/b")), "b")).toBe("b");
    // Outside the roots: the folder's name, not a long absolute path.
    expect(projectSubtitle(projectRow(entry("/c/s/x")), "/c/s/x")).toBe("x");
    expect(projectFacts(row)).toEqual(["Planar intrinsics", "no run"]);
    expect(rmsText(0.2314)).toBe("0.231 px");
    expect(rmsText(null)).toBeNull();
  });
});

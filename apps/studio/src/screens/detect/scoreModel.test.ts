import { describe, expect, it } from "vitest";
import { DETECTOR_DEFAULTS } from "../../test/projectFixtures";
import {
  charucoDetail,
  chessboardDetail,
  puzzleboardDetail,
  ringgridDetail,
} from "./__fixtures__/details";
import {
  binCentre,
  binCounts,
  binOf,
  DEFAULT_MIN_STRENGTH,
  ruleOf,
  samplesInBin,
  scoreData,
  scoreDomain,
  withFloor,
} from "./scoreModel";

describe("scoreData", () => {
  it("takes a chessboard's corner scores and the strengths of the unlabelled candidates", () => {
    const data = scoreData(chessboardDetail())!;
    expect(data.kind).toBe("score");
    expect(data.kept.map((s) => s.value)).toEqual([0.9, 0.9, 0.9, 0.9]);
    expect(data.rejected).toEqual([{ value: 0.31, index: 0 }]);
  });

  it("takes a ring grid's confidences, kept and rejected", () => {
    const data = scoreData(ringgridDetail())!;
    expect(data.kind).toBe("confidence");
    expect(data.kept.map((s) => s.value)).toEqual([0.93, 0.4]);
    // The candidate outside the board has no confidence.
    expect(data.rejected).toEqual([{ value: 0.6, index: 0 }]);
  });

  it("is null when no feature carries a score", () => {
    const detail = chessboardDetail();
    detail.rejected = [];
    if (detail.target.kind === "chessboard")
      detail.target.corners = detail.target.corners.map((c) => ({
        ...c,
        score: Number.NaN,
      }));
    expect(scoreData(detail)).toBeNull();
  });
});

describe("ruleOf", () => {
  const defaults = DETECTOR_DEFAULTS;

  it("is the detector's default floor until the project sets one", () => {
    expect(ruleOf("chessboard", {}, defaults)).toEqual({
      kind: "editable",
      value: DEFAULT_MIN_STRENGTH,
    });
    expect(
      ruleOf("charuco", { chess_corners: { min_corner_strength: 60 } }, defaults),
    ).toEqual({
      kind: "editable",
      value: 60,
    });
  });

  it("is a ring grid's confidence floor, the detector's until the project sets one", () => {
    expect(ruleOf("ringgrid", {}, defaults)).toEqual({ kind: "editable", value: 0.03 });
    expect(ruleOf("ringgrid", { ringgrid: { min_confidence: 0.17 } }, defaults)).toEqual({
      kind: "editable",
      value: 0.17,
    });
    // The corner floor is not the rings'.
    expect(
      ruleOf("ringgrid", { chess_corners: { min_corner_strength: 60 } }, defaults),
    ).toEqual({ kind: "editable", value: 0.03 });
    // No default to draw while the detector's values load.
    expect(ruleOf("ringgrid", {}, null)).toEqual({ kind: "none" });
  });

  it("has none for the targets no floor gates", () => {
    expect(ruleOf("puzzleboard", {}, defaults)).toEqual({ kind: "none" });
  });

  it("is frozen, with the reason, under the Radon detector", () => {
    const rule = ruleOf("chessboard", { chess_corners: { strategy: "radon" } }, defaults);
    expect(rule).toMatchObject({ kind: "locked", value: DEFAULT_MIN_STRENGTH });
    expect("reason" in rule && rule.reason).toMatch(/Radon/);
  });
});

describe("withFloor", () => {
  it("writes the strength floor into the draft and keeps the other settings", () => {
    const spec = withFloor(
      "chessboard",
      { min_features_per_view: 8, chess_corners: { strategy: "chess" } },
      47.456,
    );
    expect(spec).toEqual({
      min_features_per_view: 8,
      chess_corners: { strategy: "chess", min_corner_strength: 47.46 },
    });
  });

  it("writes a ring grid's confidence floor beside its centre method", () => {
    const spec = withFloor(
      "ringgrid",
      { min_features_per_view: 8, ringgrid: { center_method: "photometric" } },
      0.1749,
    );
    expect(spec).toEqual({
      min_features_per_view: 8,
      ringgrid: { center_method: "photometric", min_confidence: 0.17 },
    });
  });

  it("round-trips through ruleOf", () => {
    const rule = ruleOf("chessboard", withFloor("chessboard", {}, 12.5), null);
    expect(rule).toEqual({ kind: "editable", value: 12.5 });
    const ring = ruleOf("ringgrid", withFloor("ringgrid", {}, 0.25), null);
    expect(ring).toEqual({ kind: "editable", value: 0.25 });
  });
});

describe("bins", () => {
  const data = scoreData(chessboardDetail())!;

  it("spans zero to a little past the highest score", () => {
    const [lo, hi] = scoreDomain(data, null);
    expect(lo).toBe(0);
    expect(hi).toBeCloseTo(0.99);
  });

  it("covers a ring grid's confidence on [0, 1]", () => {
    expect(scoreDomain(scoreData(ringgridDetail())!, null)).toEqual([0, 1]);
  });

  it("counts every sample once, the top edge in the last bin", () => {
    const counts = binCounts(
      [
        { value: 0, index: 0 },
        { value: 0.5, index: 1 },
        { value: 1, index: 2 },
      ],
      [0, 1],
      4,
    );
    expect(counts).toEqual([1, 0, 1, 1]);
    expect(binOf(1.5, [0, 1], 4)).toBeNull();
  });

  it("finds the samples that share a bin with x", () => {
    const samples = [
      { value: 0.1, index: 7 },
      { value: 0.2, index: 8 },
      { value: 0.9, index: 9 },
    ];
    expect(samplesInBin(samples, 0.15, [0, 1], 4)).toEqual([7, 8]);
    expect(samplesInBin(samples, 0.55, [0, 1], 4)).toEqual([]);
    expect(binCentre(0.3, [0, 1], 4)).toBeCloseTo(0.375);
  });

  it("reads other kinds the same way", () => {
    expect(scoreData(charucoDetail())!.kind).toBe("score");
    expect(scoreData(puzzleboardDetail())!.rejected).toEqual([]);
  });
});

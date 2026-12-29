import { describe, expect, it } from "vitest";
import type { CrossingLimits, LaserCrossing } from "../../../api/generated/types";
import {
  crossingRows,
  crossingVerdict,
  distanceText,
  limitsText,
  tallyText,
} from "./crossingModel";

const LIMITS: CrossingLimits = {
  warn_m: 1e-4,
  fail_m: 2e-4,
  min_mirror_angle_deg: 20,
};

function crossing(over: Partial<LaserCrossing> = {}): LaserCrossing {
  return {
    cameras: [0, 1],
    point: [0, 0, 0.2],
    normal: [0, 0, -1],
    distance_m: 5e-5,
    sigma_m: 8e-6,
    angle_deg: 60,
    mirror_angle_deg: 40,
    ...over,
  };
}

describe("the verdict of a crossing", () => {
  it("holds the distance to the limits, whichever line is nearer", () => {
    const verdict = (distance_m: number) =>
      crossingVerdict(crossing({ distance_m }), LIMITS);
    expect([5e-5, -5e-5, 1e-4].map(verdict)).toEqual(["within", "within", "within"]);
    expect([1.5e-4, -1.5e-4, 2e-4].map(verdict)).toEqual([
      "warning",
      "warning",
      "warning",
    ]);
    expect([3e-4, -3e-4].map(verdict)).toEqual(["failure", "failure"]);
  });

  it("does not judge near the mirror reflection, however far apart", () => {
    const near = (mirror_angle_deg: number) =>
      crossingVerdict(crossing({ distance_m: 1e-3, mirror_angle_deg }), LIMITS);
    expect(near(19.9)).toBe("not_judged");
    expect(near(20)).toBe("failure");
  });

  it("needs a limit, and judges by the one there is", () => {
    const none = { min_mirror_angle_deg: 20 };
    expect(crossingVerdict(crossing(), none)).toBe("no_limit");
    expect(
      crossingVerdict(crossing({ distance_m: 3e-4 }), { ...none, warn_m: 1e-4 }),
    ).toBe("warning");
    expect(crossingVerdict(crossing(), { ...none, fail_m: 1e-4 })).toBe("within");
  });
});

describe("the table of crossings", () => {
  const rows = crossingRows(
    [
      crossing({ cameras: [0, 1], distance_m: 1e-5 }),
      crossing({ cameras: [2, 3], distance_m: 9e-4, mirror_angle_deg: 5 }),
      crossing({ cameras: [1, 2], distance_m: -3e-4 }),
    ],
    LIMITS,
  );

  it("lists the largest distance first and what is not judged last", () => {
    expect(rows.map((r) => r.key)).toEqual(["1-2", "0-1", "2-3"]);
    expect(tallyText(rows)).toBe("1 failure, 1 within, 1 not judged");
  });

  it("has no verdict for an object", () => {
    expect(crossingRows([crossing()], null)[0]?.verdict).toBeNull();
  });

  it("writes the signed distance in micrometres with its σ", () => {
    expect(distanceText(crossing())).toBe("+50.0 ± 8.0");
    expect(distanceText(crossing({ distance_m: -1.234e-4, sigma_m: 2.1e-5 }))).toBe(
      "−123 ± 21",
    );
    expect(distanceText(crossing({ distance_m: 1e-9, sigma_m: 1e-7 }))).toBe("0.0 ± 0.1");
  });

  it("says the limits", () => {
    expect(limitsText(LIMITS)).toBe("Warning above 100 µm, failure above 200 µm");
    expect(limitsText({ min_mirror_angle_deg: 20 })).toBe("The run states no limit");
  });
});

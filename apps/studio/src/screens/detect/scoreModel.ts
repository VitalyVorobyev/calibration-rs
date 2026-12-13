/** The score distribution the Features tab draws: the scores of the kept
 * features and of the candidates the detector left out, binned over one
 * stable domain, and the detector's floor on them as the rule: a corner's
 * strength, or a ring centre's confidence. Pure. */
import type {
  DetectionDetail,
  DetectorDefaults,
  DetectorSpec,
} from "../../api/generated/types";

/** The detector's default `min_corner_strength` (the manifest's own
 * documentation: `None` keeps 33.0). The rule starts here when the project
 * sets none. */
export const DEFAULT_MIN_STRENGTH = 33;

/** Bins of the histogram. */
export const SCORE_BINS = 32;

/** One value of a distribution and the item it belongs to. */
export interface ScoreSample {
  value: number;
  /** The feature's index (kept) or the rejected point's index (left out). */
  index: number;
}

/** What the two distributions measure: a corner's response, or a ring
 * centre's confidence. */
export interface ScoreData {
  kind: "score" | "confidence";
  /** The x axis. */
  label: string;
  kept: ScoreSample[];
  rejected: ScoreSample[];
}

/** The scores of `detail`; `null` when its features carry none. */
export function scoreData(detail: DetectionDetail): ScoreData | null {
  const target = detail.target;
  const kept: ScoreSample[] = [];
  const rejected: ScoreSample[] = [];
  if (target.kind === "ringgrid") {
    target.rings.forEach((ring, index) => {
      if (Number.isFinite(ring.confidence)) kept.push({ value: ring.confidence, index });
    });
    (detail.rejected ?? []).forEach((point, index) => {
      const r = point.reason;
      if (r.kind === "unanchored" || r.kind === "uncorrected_center")
        rejected.push({ value: r.confidence, index });
    });
    return kept.length + rejected.length === 0
      ? null
      : { kind: "confidence", label: "Centre confidence", kept, rejected };
  }
  target.corners.forEach((corner, index) => {
    if (typeof corner.score === "number" && Number.isFinite(corner.score))
      kept.push({ value: corner.score, index });
  });
  (detail.rejected ?? []).forEach((point, index) => {
    if (point.reason.kind === "unlabelled" || point.reason.kind === "unlocated")
      rejected.push({ value: point.reason.strength, index });
  });
  return kept.length + rejected.length === 0
    ? null
    : { kind: "score", label: "Corner score", kept, rejected };
}

/** What the rule on the histogram is: none (the target has no floor on the
 * score), a floor the user drags, or a floor that cannot bind. */
export type Rule =
  | { kind: "none" }
  | { kind: "editable"; value: number }
  | { kind: "locked"; value: number; reason: string };

type TargetKind = DetectionDetail["target"]["kind"];

/** The rule of a detection of `kind` under the detector settings `spec`.
 * The strength floor gates the grid builder of the chessboard and ChArUco
 * detectors only, on the strategy's own response scale; under Radon it
 * never binds. A ring grid's floor is on the centre's confidence, its
 * default the detector's (`defaults`, none while they load). */
export function ruleOf(
  kind: TargetKind,
  spec: DetectorSpec,
  defaults: DetectorDefaults | null,
): Rule {
  if (kind === "ringgrid") {
    const value =
      spec.ringgrid?.min_confidence ?? defaults?.ringgrid.min_confidence ?? null;
    return value === null ? { kind: "none" } : { kind: "editable", value };
  }
  if (kind !== "chessboard" && kind !== "charuco") return { kind: "none" };
  const chess = spec.chess_corners ?? null;
  const value = chess?.min_corner_strength ?? DEFAULT_MIN_STRENGTH;
  if (chess?.strategy === "radon")
    return {
      kind: "locked",
      value,
      reason: "The Radon corner detector has no strength floor that binds",
    };
  return { kind: "editable", value };
}

/** `spec` with the floor of a detection of `kind` at `x` (two decimals):
 * a ring grid's confidence floor, else the corner strength floor; every
 * other setting kept. */
export function withFloor(kind: TargetKind, spec: DetectorSpec, x: number): DetectorSpec {
  const value = Math.round(x * 100) / 100;
  if (kind === "ringgrid")
    return { ...spec, ringgrid: { ...(spec.ringgrid ?? {}), min_confidence: value } };
  return {
    ...spec,
    chess_corners: { ...(spec.chess_corners ?? {}), min_corner_strength: value },
  };
}

/** The x range of the bins: from zero (or the lowest score) to a little
 * past the highest score or rule, so the rule can be dragged past every
 * candidate. Computed from one detection and kept while another is
 * previewed, so the bins do not move under the pointer. */
export function scoreDomain(data: ScoreData, rule: number | null): [number, number] {
  const all = [...data.kept, ...data.rejected].map((s) => s.value);
  const lo = Math.min(0, ...all);
  let hi = Math.max(...all, rule ?? -Infinity);
  if (data.kind === "confidence") hi = Math.max(hi, 1);
  else hi *= 1.1;
  if (!(hi > lo)) hi = lo + 1;
  return [lo, hi];
}

/** The bin holding `x`; `null` outside the domain. The top edge is in the last bin. */
export function binOf(
  x: number,
  domain: readonly [number, number],
  bins = SCORE_BINS,
): number | null {
  const [lo, hi] = domain;
  if (!Number.isFinite(x) || x < lo || x > hi) return null;
  return Math.min(bins - 1, Math.floor(((x - lo) / (hi - lo)) * bins));
}

/** Counts of `samples` in `bins` equal bins over `domain`. */
export function binCounts(
  samples: readonly ScoreSample[],
  domain: readonly [number, number],
  bins = SCORE_BINS,
): number[] {
  const counts = new Array<number>(bins).fill(0);
  for (const s of samples) {
    const b = binOf(s.value, domain, bins);
    if (b !== null) counts[b]! += 1;
  }
  return counts;
}

/** The indices of the `samples` in the bin holding `x`. */
export function samplesInBin(
  samples: readonly ScoreSample[],
  x: number,
  domain: readonly [number, number],
  bins = SCORE_BINS,
): number[] {
  const bin = binOf(x, domain, bins);
  if (bin === null) return [];
  return samples.filter((s) => binOf(s.value, domain, bins) === bin).map((s) => s.index);
}

/** The centre of the bin holding `x`, for the chart's cursor; `null` outside the domain. */
export function binCentre(
  x: number,
  domain: readonly [number, number],
  bins = SCORE_BINS,
): number | null {
  const bin = binOf(x, domain, bins);
  if (bin === null) return null;
  const width = (domain[1] - domain[0]) / bins;
  return domain[0] + (bin + 0.5) * width;
}

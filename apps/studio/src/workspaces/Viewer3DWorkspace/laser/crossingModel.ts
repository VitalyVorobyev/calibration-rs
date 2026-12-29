/** The crossings of a snap as the table lists them: the distance in words
 * and numbers, and its verdict against the run's limits. */
import type { CrossingLimits, LaserCrossing } from "../../../api/generated/types";
import { fixed, sigmaDecimals } from "../../../lib/format";

/** What a crossing's distance says of the calibration. */
export type CrossingVerdict =
  /** Seen too near the laser's mirror reflection. */
  | "not_judged"
  /** The run states no limit. */
  | "no_limit"
  | "within"
  | "warning"
  | "failure";

export const VERDICT_WORDS: Record<CrossingVerdict, string> = {
  not_judged: "not judged",
  no_limit: "no limit",
  within: "within",
  warning: "warning",
  failure: "failure",
};

/** The verdict of one crossing, by the rules of the quality check: a
 * distance equal to a limit is within it. */
export function crossingVerdict(
  crossing: Pick<LaserCrossing, "distance_m" | "mirror_angle_deg">,
  limits: CrossingLimits,
): CrossingVerdict {
  const mirror = crossing.mirror_angle_deg;
  if (mirror != null && mirror < limits.min_mirror_angle_deg) return "not_judged";
  const distance = Math.abs(crossing.distance_m);
  if (limits.fail_m != null && distance > limits.fail_m) return "failure";
  if (limits.warn_m != null && distance > limits.warn_m) return "warning";
  return limits.fail_m == null && limits.warn_m == null ? "no_limit" : "within";
}

/** One row of the table. */
export interface CrossingRow {
  /** Names the pair, in every view and snap alike (`0-1`). */
  key: string;
  crossing: LaserCrossing;
  /** `null` for an object, which the calibration's limits do not judge. */
  verdict: CrossingVerdict | null;
}

export function crossingKey(crossing: Pick<LaserCrossing, "cameras">): string {
  return crossing.cameras.join("-");
}

/** The rows, the largest distance first and what is not judged last;
 * `limits` is `null` for an object. */
export function crossingRows(
  crossings: readonly LaserCrossing[],
  limits: CrossingLimits | null,
): CrossingRow[] {
  const rows = crossings.map((crossing) => ({
    key: crossingKey(crossing),
    crossing,
    verdict: limits && crossingVerdict(crossing, limits),
  }));
  const last = (row: CrossingRow) => (row.verdict === "not_judged" ? 1 : 0);
  return rows.sort(
    (a, b) =>
      last(a) - last(b) ||
      Math.abs(b.crossing.distance_m) - Math.abs(a.crossing.distance_m),
  );
}

/** `+52 ± 8`: the signed distance in µm with its σ, to a tenth at most. */
export function distanceText(
  crossing: Pick<LaserCrossing, "distance_m" | "sigma_m">,
): string {
  const sigma = crossing.sigma_m * 1e6;
  const decimals = Math.min(sigmaDecimals(sigma), 1);
  const value = fixed(crossing.distance_m * 1e6, decimals);
  const signed = value.startsWith("−") || Number(value) === 0 ? value : `+${value}`;
  return `${signed} ± ${fixed(sigma, decimals)}`;
}

/** The limits in one line, for the table's note. */
export function limitsText(limits: CrossingLimits): string {
  const micrometres = (m: number) => `${fixed(m * 1e6, 0)} µm`;
  const parts = [
    limits.warn_m != null && `warning above ${micrometres(limits.warn_m)}`,
    limits.fail_m != null && `failure above ${micrometres(limits.fail_m)}`,
  ].filter((part): part is string => part !== false);
  const text = parts.join(", ") || "the run states no limit";
  return text[0]!.toUpperCase() + text.slice(1);
}

/** How many crossings have each verdict, in words (`1 failure, 2 within`),
 * the worst first. */
export function tallyText(rows: readonly CrossingRow[]): string {
  const order: CrossingVerdict[] = [
    "failure",
    "warning",
    "within",
    "no_limit",
    "not_judged",
  ];
  return order
    .map((verdict) => ({
      verdict,
      count: rows.filter((row) => row.verdict === verdict).length,
    }))
    .filter(({ count }) => count > 0)
    .map(({ verdict, count }) => `${count} ${VERDICT_WORDS[verdict]}`)
    .join(", ");
}

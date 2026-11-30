import { Histogram } from "@vitavision/charts";
import { InfoHint } from "@vitavision/ui";
import { useEffect, useMemo } from "react";
import {
  binCentre,
  binCounts,
  samplesInBin,
  SCORE_BINS,
  type Rule,
  type ScoreData,
} from "./scoreModel";

/** The features a bin of the histogram holds: kept ones by index, rejected
 * ones by their index in the detection's rejected list. */
export interface BinHighlight {
  kept: number[];
  rejected: number[];
}

/** The score distribution of an image: the kept features, and under them the
 * candidates the detector left out, on one set of bins, with the detector's
 * floor (a corner's strength, a ring centre's confidence) as a rule to drag
 * (or step with the arrow keys). A bin lights its features on the image;
 * pressing it picks them. */
export function FeatureScores({
  data,
  domain,
  rule,
  disabled,
  cursor,
  onRule,
  onHighlight,
  onPickBin,
}: {
  data: ScoreData;
  /** The bins' x range, fixed while the rule moves. */
  domain: [number, number];
  rule: Rule;
  /** Why the rule cannot move now (read-only), else `false`. */
  disabled: string | false;
  /** The score of the feature the pointer is over, to mark its bin. */
  cursor: number | null;
  onRule: (x: number) => void;
  onHighlight: (highlight: BinHighlight | null) => void;
  /** A bin was pressed: pick its kept features. */
  onPickBin: (indices: number[]) => void;
}) {
  // Leaving the chart (a tab, the table) must not leave bins lit on the image.
  useEffect(() => () => onHighlight(null), [onHighlight]);
  const kept = useMemo(() => binCounts(data.kept, domain), [data.kept, domain]);
  const left = useMemo(() => binCounts(data.rejected, domain), [data.rejected, domain]);
  const mark = cursor === null ? null : binCentre(cursor, domain);
  // The rule is a slider on the kept features' chart; under it, on the
  // rejected candidates', it is only drawn.
  const ruleProps =
    rule.kind === "none"
      ? {}
      : {
          threshold: rule.value,
          thresholdLabel: data.kind === "score" ? "Strength floor" : "Confidence floor",
          onThresholdChange: rule.kind === "editable" ? onRule : () => {},
          thresholdDisabled: rule.kind === "locked" ? rule.reason : disabled,
        };
  const drawn = rule.kind === "none" ? {} : { threshold: rule.value };
  const shared = {
    domain,
    variant: "fluid" as const,
    cursor: mark,
    onHover: (x: number | null) =>
      onHighlight(
        x === null
          ? null
          : {
              kept: samplesInBin(data.kept, x, domain, SCORE_BINS),
              rejected: samplesInBin(data.rejected, x, domain, SCORE_BINS),
            },
      ),
    onPick: (x: number) => onPickBin(samplesInBin(data.kept, x, domain, SCORE_BINS)),
  };

  return (
    <figure className="m-0 flex flex-col gap-1">
      <figcaption className="flex items-center gap-1.5 text-[10px] tracking-wider text-fg-subtle uppercase">
        <span>{data.label}</span>
        <InfoHint label="About the score histogram">
          {data.kind === "score"
            ? "Corner response of each kept feature (above) and of the candidates the detector left out (below). The dashed rule is the detector's minimum corner strength: drag it, or step it with the arrow keys, to preview another floor on this image. Scores are not comparable across detectors."
            : "The detector's confidence in each ring centre: kept rings above, rejected ones below. The dashed rule is the detector's confidence floor: drag it, or step it with the arrow keys, to preview another floor on this image. A ring under the floor is not reported, so what a lower floor brings back shows only in the preview."}
          {" Hover a bin to light its features on the image, press it to pick them."}
        </InfoHint>
      </figcaption>
      <Histogram
        label={`${data.label} of the kept features`}
        counts={kept}
        height={120}
        {...shared}
        {...ruleProps}
      />
      {data.rejected.length > 0 && (
        <Histogram
          label={`${data.label} of the rejected candidates`}
          counts={left}
          height={72}
          yLabel="rejected"
          {...shared}
          {...drawn}
        />
      )}
    </figure>
  );
}

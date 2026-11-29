import { featureLabel, type FeatureRow, type TargetKindName } from "./overlayModel";

const CENTER = {
  outer_ellipse: "outer ellipse",
  projective: "projective",
  photometric: "photometric",
} as const;

type Fact = [key: string, value: string];

/** One feature as a small key-value block: the one the pointer is over, else
 * the last one picked. It keeps its height when there is none, so the
 * histogram above does not move. */
export function FeatureFacts({
  kind,
  row,
  excluded,
}: {
  kind: TargetKindName;
  row: FeatureRow | null;
  excluded: boolean;
}) {
  const facts: Fact[] =
    row === null
      ? []
      : [
          [kind === "puzzleboard" ? "id" : "feature", featureLabel(kind, row)],
          ["x", row.x.toFixed(2)],
          ["y", row.y.toFixed(2)],
          ...(row.score !== null ? [["score", row.score.toFixed(2)] as Fact] : []),
          ...(row.confidence !== null
            ? [["confidence", row.confidence.toFixed(2)] as Fact]
            : []),
          ...(row.center ? [["centre", CENTER[row.center]] as Fact] : []),
          ...(row.sigmaPx !== null
            ? [["σ", `${row.sigmaPx.toFixed(3)} px`] as Fact]
            : []),
          [
            "status",
            excluded ? "excluded" : row.masterMismatch ? "master mismatch" : "kept",
          ],
        ];
  return (
    <dl
      aria-label="Feature"
      className="grid min-h-[3.25rem] grid-cols-[repeat(auto-fill,minmax(5.5rem,1fr))] content-start gap-x-3 gap-y-1"
    >
      {facts.map(([key, value]) => (
        <div key={key} className="flex min-w-0 flex-col">
          <dt className="text-[10px] tracking-wider text-fg-subtle uppercase">{key}</dt>
          <dd className="truncate font-mono text-[11px] text-fg">{value}</dd>
        </div>
      ))}
    </dl>
  );
}

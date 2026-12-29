import { InfoHint, Panel, Table } from "@vitavision/ui";
import {
  CircleCheck,
  CircleDashed,
  CircleSlash,
  CircleX,
  TriangleAlert,
  type LucideIcon,
} from "lucide-react";
import type { CrossingLimits } from "../../../api/generated/types";
import { fixed } from "../../../lib/format";
import {
  distanceText,
  limitsText,
  tallyText,
  VERDICT_WORDS,
  type CrossingRow,
  type CrossingVerdict,
} from "./crossingModel";

const VERDICT_ICONS: Record<CrossingVerdict, { icon: LucideIcon; tone: string }> = {
  not_judged: { icon: CircleSlash, tone: "text-fg-muted" },
  no_limit: { icon: CircleDashed, tone: "text-fg-muted" },
  within: { icon: CircleCheck, tone: "text-normal" },
  warning: { icon: TriangleAlert, tone: "text-warn" },
  failure: { icon: CircleX, tone: "text-defect" },
};

function Verdict({ verdict }: { verdict: CrossingVerdict }) {
  const { icon: Icon, tone } = VERDICT_ICONS[verdict];
  return (
    <span className="inline-flex items-center gap-1 whitespace-nowrap">
      <Icon aria-hidden className={`size-3.5 shrink-0 ${tone}`} />
      {VERDICT_WORDS[verdict]}
    </span>
  );
}

const PAIR = {
  key: "pair",
  header: "Cams",
  cell: ({ crossing }: CrossingRow) => (
    <span className="whitespace-nowrap font-mono">{crossing.cameras.join("–")}</span>
  ),
  sortValue: (row: CrossingRow) => row.key,
};
const DISTANCE = {
  key: "distance",
  header: "Apart, µm",
  numeric: true,
  cell: ({ crossing }: CrossingRow) => (
    <span className="whitespace-nowrap">{distanceText(crossing)}</span>
  ),
  sortValue: ({ crossing }: CrossingRow) => Math.abs(crossing.distance_m),
  firstSort: "descending" as const,
};
const ANGLE = {
  key: "angle",
  header: "Angle",
  numeric: true,
  cell: ({ crossing }: CrossingRow) => `${fixed(crossing.angle_deg, 0)}°`,
  sortValue: ({ crossing }: CrossingRow) => crossing.angle_deg,
};
const MIRROR = {
  key: "mirror",
  header: "Mirror",
  numeric: true,
  cell: ({ crossing }: CrossingRow) =>
    crossing.mirror_angle_deg == null ? "·" : `${fixed(crossing.mirror_angle_deg, 0)}°`,
  sortValue: ({ crossing }: CrossingRow) => crossing.mirror_angle_deg,
};
const VERDICT = {
  key: "verdict",
  header: "Verdict",
  cell: ({ verdict }: CrossingRow) => verdict && <Verdict verdict={verdict} />,
};

/** The crossings of a snap: how far apart every two lines are where they
 * cross. A row shows its crossing in the scene. `limits` is `null` for an
 * object, whose distances are not judged. */
export function CrossingsPanel({
  rows,
  limits,
  selected,
  onSelect,
}: {
  rows: CrossingRow[];
  limits: CrossingLimits | null;
  selected: string | null;
  onSelect: (key: string) => void;
}) {
  return (
    <Panel
      title="Laser crossings"
      actions={
        <InfoHint label="About the laser crossings">
          Two cameras measure the same point where their laser lines cross. The distance
          between the two lines there, along the surface&apos;s normal, is the error of
          the rig at that point; it is positive where the first camera&apos;s line is
          nearer to the rig&apos;s origin. ± is its σ from the noise of the points alone.{" "}
          {limits
            ? `Mirror is how near the crossing is seen to a laser's mirror reflection, where a line is not reliable: under ${fixed(limits.min_mirror_angle_deg, 0)}° it is not judged. The Quality tab judges each pair by its median over the views; here each crossing stands alone.`
            : "The lasers' reflections off an object are not known, so a crossing on a shiny part may be off."}
        </InfoHint>
      }
      bodyClassName="flex flex-col gap-1.5"
    >
      <Table
        caption="Laser crossings"
        columns={
          limits ? [PAIR, DISTANCE, ANGLE, MIRROR, VERDICT] : [PAIR, DISTANCE, ANGLE]
        }
        rows={rows}
        rowKey={(row) => row.key}
        isRowActive={(row) => row.key === selected}
        onRowClick={(row) => onSelect(row.key)}
        empty="No two lines cross here."
      />
      {limits && rows.length > 0 && (
        <p className="text-fg-muted">
          {tallyText(rows)}. {limitsText(limits)}.
        </p>
      )}
    </Panel>
  );
}

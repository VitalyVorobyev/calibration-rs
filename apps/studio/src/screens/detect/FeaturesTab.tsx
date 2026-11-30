import { Callout, Empty, IconButton, ReadoutStrip, Table, Tooltip } from "@vitavision/ui";
import { Ban, Check, RotateCcw, Table2 } from "lucide-react";
import { useMemo } from "react";
import type { DetectionDetail } from "../../api/generated/types";
import { formatCount } from "../../lib/format";
import { FeatureFacts } from "./FeatureFacts";
import { featureColumns } from "./featureColumns";
import { FeatureScores, type BinHighlight } from "./FeatureScores";
import { featureRows } from "./overlayModel";
import { scoreData, scoreDomain, type Rule } from "./scoreModel";
import { useFeatureTable } from "./tableStore";

/** A PuzzleBoard whose read bits lose their vote this often is likely
 * labelled wrongly. */
const HIGH_DISSENT = 0.2;

/** Tables longer than this render only the rows in view. */
const WINDOW_ABOVE = 150;

/** The detector's draft floor (corner strength or ring confidence), as the
 * histogram's rule edits it. */
export interface FloorDraft {
  /** The rule: where it is now, and whether it can move. */
  rule: Rule;
  /** The saved floor (`null` for a target without one): the bins span it. */
  baseValue: number | null;
  /** The saved floor, when the draft differs from it. */
  savedValue: number | null;
  /** Why the draft cannot be applied now, else `null`. */
  applyBlocked: string | null;
  onRule: (x: number) => void;
  onApply: () => void;
  onDiscard: () => void;
}

/** What the detector found in the image: a strip of facts, the distribution
 * of the features' scores with the detector's floor as a rule to drag, and
 * the feature the pointer is over. The feature table is one toggle away;
 * hover and press are mirrored with the overlay, the check column feeds the
 * picked set that "Exclude" acts on. */
export function FeaturesTab({
  detail,
  saved,
  expected,
  excluded,
  picked,
  hovered,
  factIndex,
  onPick,
  onHover,
  onPickBin,
  onHighlight,
  onExclude,
  readOnly,
  unmatched,
  floor,
}: {
  detail: DetectionDetail;
  /** The cached detection, whose scores fix the histogram's bins. */
  saved: DetectionDetail | undefined;
  expected: number | null;
  excluded: ReadonlySet<number>;
  picked: ReadonlySet<number>;
  hovered: number | null;
  /** The feature the facts block reads: the hovered one, else the last picked. */
  factIndex: number | null;
  onPick: (index: number, additive: boolean) => void;
  onHover: (index: number | null) => void;
  /** A bin of the histogram was pressed. */
  onPickBin: (indices: number[]) => void;
  onHighlight: (highlight: BinHighlight | null) => void;
  /** Exclude (or restore) the picked features. */
  onExclude: () => void;
  readOnly: boolean;
  /** How many excluded points of this image match no feature of it. */
  unmatched: number;
  floor: FloorDraft;
}) {
  const showTable = useFeatureTable((s) => s.table);
  const setTable = useFeatureTable((s) => s.setTable);
  const kind = detail.target.kind;
  const rows = useMemo(() => featureRows(detail), [detail]);
  const target = detail.target;
  const quality = target.kind === "ringgrid" ? null : target.quality;
  const pickedExcluded = [...picked].every((i) => excluded.has(i));

  const scores = useMemo(() => scoreData(detail), [detail]);
  // The bins follow the saved detection, not the rule being dragged, so they
  // stay put under the pointer while the preview changes the features.
  const domain = useMemo(() => {
    const basis = (saved ? scoreData(saved) : null) ?? scores;
    return basis ? scoreDomain(basis, floor.baseValue) : null;
  }, [saved, scores, floor.baseValue]);
  const row = factIndex === null ? null : (rows[factIndex] ?? null);
  const cursor = row === null ? null : (row.score ?? row.confidence);

  const columns = useMemo(
    () => featureColumns(kind, picked, excluded, onPick),
    [kind, picked, excluded, onPick],
  );

  const exclusionLabel =
    picked.size === 0
      ? "Exclude features"
      : pickedExcluded
        ? `Restore ${picked.size} ${picked.size === 1 ? "feature" : "features"}`
        : `Exclude ${picked.size} ${picked.size === 1 ? "feature" : "features"}`;

  return (
    <div className="flex min-h-0 flex-1 flex-col gap-2.5">
      <div className="flex items-start gap-1.5">
        <ReadoutStrip
          className="min-w-0 flex-1"
          items={[
            {
              label: "found",
              value: (
                <span className="font-mono">
                  {formatCount(detail.features.length)}
                  {expected ? ` of ${formatCount(expected)}` : ""}
                </span>
              ),
            },
            { label: "rejected", value: formatCount(detail.rejected?.length ?? 0) },
            target.kind === "chessboard" && target.cell_size_px != null
              ? { label: "cell", value: `${target.cell_size_px.toFixed(1)} px` }
              : { value: null },
            quality?.noise_sigma != null
              ? { label: "noise σ", value: quality.noise_sigma.toFixed(2) }
              : { value: null },
            quality?.local_residual_rms_px != null
              ? {
                  label: "leave-one-out",
                  value: `${quality.local_residual_rms_px.toFixed(3)} px`,
                }
              : { value: null },
          ]}
        />
        <IconButton
          label="Feature table"
          hint="List every feature with its position, score, σ and status."
          icon={<Table2 />}
          pressed={showTable}
          onClick={() => setTable(!showTable)}
        />
        <IconButton
          label={exclusionLabel}
          hint="Click a feature on the image to pick it, ⇧-click to add, ⇧-drag to box."
          shortcut="X"
          variant="secondary"
          icon={pickedExcluded && picked.size > 0 ? <RotateCcw /> : <Ban />}
          disabled={readOnly || picked.size === 0}
          onClick={onExclude}
        />
      </div>

      {target.kind === "puzzleboard" &&
        target.decode &&
        target.decode.dot_dissent_rate > HIGH_DISSENT && (
          <Callout tone="warning" title="The labelling is likely wrong">
            {(target.decode.dot_dissent_rate * 100).toFixed(0)}% of the read confidence
            lost its vote and {(target.decode.bit_error_rate * 100).toFixed(0)}% of the
            bits disagree with the master pattern.
          </Callout>
        )}
      {target.kind === "puzzleboard" &&
        target.decode &&
        target.decode.dot_dissent_rate <= HIGH_DISSENT && (
          <p className="text-[11px] text-fg-muted">
            Decode: bit error {(target.decode.bit_error_rate * 100).toFixed(1)}%, dot
            dissent {(target.decode.dot_dissent_rate * 100).toFixed(1)}%,{" "}
            {target.decode.edges_matched} of {target.decode.edges_observed} edges match
            the master.
          </p>
        )}
      {target.kind === "ringgrid" && !target.anchored && (
        <Callout tone="warning" title="Labels are relative">
          The view is not anchored on the board: the ring labels are relative to each
          other, not board positions.
        </Callout>
      )}
      {unmatched > 0 && (
        <Callout tone="warning">
          {unmatched} excluded {unmatched === 1 ? "point matches" : "points match"} no
          feature of this detection, so {unmatched === 1 ? "it leaves" : "they leave"}{" "}
          nothing out.
        </Callout>
      )}

      {showTable ? (
        <div
          className={
            rows.length > WINDOW_ABOVE
              ? "min-h-0 flex-1"
              : "min-h-0 flex-1 overflow-y-auto"
          }
        >
          <Table
            caption="Features of this image"
            columns={columns}
            rows={rows}
            rowKey={(r) => r.index}
            {...(rows.length > WINDOW_ABOVE ? { windowed: { rowHeight: 24 } } : {})}
            isRowActive={(r) => hovered === r.index || picked.has(r.index)}
            onRowClick={(r, _i, e) =>
              onPick(r.index, e.shiftKey || e.metaKey || e.ctrlKey)
            }
            onRowHover={(r) => onHover(r ? r.index : null)}
            empty={<Empty>No feature was kept in this image.</Empty>}
          />
        </div>
      ) : (
        <div className="flex flex-col gap-2">
          {scores && domain ? (
            <FeatureScores
              data={scores}
              domain={domain}
              rule={floor.rule}
              disabled={readOnly ? "Connection lost" : false}
              cursor={cursor}
              onRule={floor.onRule}
              onHighlight={onHighlight}
              onPickBin={onPickBin}
            />
          ) : (
            <Empty>No feature was kept in this image.</Empty>
          )}
          {floor.rule.kind === "editable" && (
            <div className="flex items-center gap-1.5 font-mono text-[11px] text-fg-muted">
              <span>
                floor {floor.rule.value.toFixed(2)}
                {floor.savedValue !== null && ` (saved ${floor.savedValue.toFixed(2)})`}
              </span>
              {floor.savedValue !== null && (
                <span className="ml-auto flex items-center gap-1">
                  <Tooltip
                    content={
                      floor.applyBlocked ?? "Save the detector settings into the project."
                    }
                  >
                    {/* A disabled button gets no pointer events, so no tooltip: the span does. */}
                    <span tabIndex={0} className="inline-flex">
                      <IconButton
                        label="Apply floor to project"
                        icon={<Check />}
                        variant="secondary"
                        disabled={readOnly || floor.applyBlocked !== null}
                        onClick={floor.onApply}
                      />
                    </span>
                  </Tooltip>
                  <IconButton
                    label="Discard floor"
                    icon={<RotateCcw />}
                    onClick={floor.onDiscard}
                  />
                </span>
              )}
            </div>
          )}
        </div>
      )}

      <FeatureFacts
        kind={kind}
        row={row}
        excluded={row !== null && excluded.has(row.index)}
      />
    </div>
  );
}

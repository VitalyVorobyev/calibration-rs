import { getAtPath, type RenderField } from "@vitavision/forms";
import type { TargetCoverSpec } from "../../api/generated/types";
import { pathLabel } from "../../project/configEdit";
import { fixSlots, type ModelKinds } from "./cameraParams";
import { CameraOverrides } from "./CameraOverrides";
import { DatasetCover } from "./DatasetCover";
import { FixMask } from "./FixChips";
import { isPoseListPath } from "./poseList";
import { LossRow } from "./LossRow";
import { PoseListField } from "./PoseListField";

const LOSS_PATH = /(^|\.)[^.]*_loss$/;
const COVER_PATH = /(^|\.)target\.cover$/;
const FIX_PATH = /^(.*)\.fix$/;
const OVERRIDES_PATH = /^(.*?)camera_overrides$/;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function asTable(value: unknown): Record<string, unknown> {
  return isRecord(value) ? value : {};
}

/** The form's `renderField` for the controls the schema's own cannot do
 * well: a camera's fix mask (a `fix` object beside a `model`) as chips, a
 * rig's `camera_overrides` as a row per camera and `fix_poses` as a short
 * list of view numbers, a robust loss as one row, and the cover a dataset
 * states (`datasetCover`) where the configuration has none. Anywhere this table does not know the model, the
 * form's own controls stay. `config` is the value the form edits, to read a
 * camera's model from; `baseline` the value compared with; `cameras` the
 * rig's camera ids; `viewCount` the dataset's views, when known. */
export const cameraRenderer =
  (
    config: unknown,
    baseline: unknown,
    cameras: string[],
    viewCount: number | null = null,
    datasetCover: TargetCoverSpec | null = null,
  ): RenderField =>
  ({ path, value, onChange, disabled }) => {
    if (isPoseListPath(path)) {
      return (
        <PoseListField
          label={pathLabel(path).replace(/^./, (c) => c.toUpperCase())}
          value={value}
          baseline={getAtPath(baseline, path)}
          viewCount={viewCount}
          disabled={disabled}
          onChange={onChange}
        />
      );
    }
    if (datasetCover && value == null && COVER_PATH.test(path)) {
      return <DatasetCover cover={datasetCover} />;
    }
    if (LOSS_PATH.test(path) && isRecord(value) && typeof value.kind === "string") {
      return (
        <LossRow
          label={pathLabel(path).replace(/^./, (c) => c.toUpperCase())}
          value={value}
          baseline={getAtPath(baseline, path)}
          disabled={disabled}
          onChange={onChange}
        />
      );
    }
    const overrides = OVERRIDES_PATH.exec(path);
    if (overrides) {
      const base = getAtPath(config, `${overrides[1]}camera.model`);
      if (typeof base !== "object" || base === null) return undefined;
      return (
        <CameraOverrides
          value={value}
          baseModel={base}
          cameras={cameras}
          baseline={getAtPath(baseline, path)}
          disabled={disabled}
          onChange={onChange}
        />
      );
    }
    const match = FIX_PATH.exec(path);
    if (!match) return undefined;
    const model = getAtPath(config, `${match[1]}.model`);
    if (typeof model !== "object" || model === null) return undefined;
    const kinds = model as ModelKinds;
    const slots = fixSlots(kinds);
    if (slots === null) return undefined;
    return (
      <FixMask
        model={kinds}
        slots={slots}
        value={asTable(value)}
        baseline={asTable(getAtPath(baseline, path))}
        disabled={disabled}
        onChange={onChange}
      />
    );
  };

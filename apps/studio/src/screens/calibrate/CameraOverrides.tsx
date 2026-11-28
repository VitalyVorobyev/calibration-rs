import { Field, IconButton, InfoHint, Select, ToggleChip } from "@vitavision/ui";
import { Trash2 } from "lucide-react";
import {
  DISTORTION_KINDS,
  fixSlots,
  KIND_LABELS,
  PROJECTION_KINDS,
  SENSOR_KINDS,
  type ModelKinds,
} from "./cameraParams";
import { FixMask } from "./FixChips";

/** One camera whose model is not the rig's (`CameraOverride`). */
export interface Override {
  camera: number;
  model: ModelKinds;
  fix?: Record<string, unknown>;
}

function asOverrides(value: unknown): Override[] {
  return Array.isArray(value) ? (value as Override[]) : [];
}

const SLOT_LABEL = {
  projection: "Projection",
  distortion: "Distortion",
  sensor: "Sensor",
} as const;

const options = (kinds: readonly string[]) =>
  kinds.map((k) => ({ value: k, label: KIND_LABELS[k] ?? k }));

/** The rig's per-camera model overrides: a chip per camera of the rig
 * (pressed = it has its own model; a press adds or removes the override),
 * and under the chips a compact card per override: its distortion,
 * projection and sensor as rows and its fix mask. At most one override per
 * camera, as the library asks. */
export function CameraOverrides({
  value,
  baseModel,
  cameras,
  baseline,
  disabled,
  onChange,
}: {
  value: unknown;
  /** The rig's own model, which a new override starts from. */
  baseModel: ModelKinds;
  /** The cameras' ids, in rig order. */
  cameras: string[];
  baseline: unknown;
  disabled: boolean;
  onChange: (next: Override[]) => void;
}) {
  const rows = asOverrides(value);
  const was = asOverrides(baseline);
  const name = (index: number) => cameras[index] ?? `camera ${index}`;
  // The rig's cameras, and any override that names one the dataset lacks.
  const indices = [
    ...cameras.map((_, index) => index),
    ...rows.map((r) => r.camera).filter((c) => c >= cameras.length),
  ];
  const has = (index: number) => rows.some((r) => r.camera === index);

  const update = (at: number, patch: Partial<Override>) =>
    onChange(rows.map((row, i) => (i === at ? { ...row, ...patch } : row)));
  const toggle = (index: number, on: boolean) =>
    onChange(
      on
        ? [...rows, { camera: index, model: { ...baseModel }, fix: {} }].sort(
            (a, b) => a.camera - b.camera,
          )
        : rows.filter((r) => r.camera !== index),
    );

  return (
    <div role="group" aria-label="Per-camera overrides" className="flex flex-col gap-2">
      <div className="flex flex-wrap items-center gap-x-2 gap-y-1.5">
        <span className="inline-flex items-center gap-1 text-xs font-semibold text-fg">
          Per-camera overrides
          <InfoHint label="About per-camera overrides">
            Cameras whose model differs from the one above, such as a tilted laser camera
            beside a frontal one or a fisheye beside a narrow lens. Press a camera to give
            it its own model; every other camera has the rig's.
          </InfoHint>
        </span>
        {indices.map((index) => (
          <ToggleChip
            key={index}
            checked={has(index)}
            disabled={disabled}
            title={
              has(index)
                ? `${name(index)} has its own model`
                : `Give ${name(index)} its own model`
            }
            onCheckedChange={(on) => toggle(index, on)}
          >
            {name(index)}
          </ToggleChip>
        ))}
        {JSON.stringify(rows) !== JSON.stringify(was) && (
          <span className="inline-flex items-center gap-1 text-[11px] font-medium text-signal">
            <span aria-hidden className="size-1.5 rounded-full bg-signal" />
            changed
          </span>
        )}
        {cameras.length === 0 && rows.length === 0 && (
          <span className="text-xs text-fg-subtle">
            The dataset's cameras are not known yet.
          </span>
        )}
      </div>
      {rows.map((row, at) => {
        const slots = fixSlots(row.model);
        const pick = (
          slot: "projection" | "distortion" | "sensor",
          kinds: readonly string[],
        ) => (
          <Field layout="side" label={SLOT_LABEL[slot]}>
            <Select
              aria-label={`${SLOT_LABEL[slot]} of ${name(row.camera)}`}
              value={row.model[slot] ?? ""}
              disabled={disabled}
              options={options(kinds)}
              onValueChange={(kind) =>
                update(at, { model: { ...row.model, [slot]: kind } })
              }
            />
          </Field>
        );
        return (
          <fieldset
            key={row.camera}
            className="flex flex-col gap-1.5 rounded-panel border border-line p-2"
          >
            <legend className="px-1 text-xs font-semibold text-fg">
              {name(row.camera)}{" "}
              <span className="font-mono font-normal text-fg-subtle">#{row.camera}</span>
            </legend>
            {pick("distortion", DISTORTION_KINDS)}
            {pick("projection", PROJECTION_KINDS)}
            {pick("sensor", SENSOR_KINDS)}
            {slots !== null && (
              <FixMask
                model={row.model}
                slots={slots}
                value={row.fix ?? {}}
                baseline={was.find((w) => w.camera === row.camera)?.fix ?? {}}
                disabled={disabled}
                onChange={(fix) => update(at, { fix })}
              />
            )}
            <div className="flex justify-end">
              <IconButton
                label={`Remove the override of ${name(row.camera)}`}
                icon={<Trash2 />}
                size="sm"
                disabled={disabled}
                onClick={() => toggle(row.camera, false)}
              />
            </div>
          </fieldset>
        );
      })}
    </div>
  );
}

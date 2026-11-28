import { Field, IconButton, InfoHint, ToggleChip, cn } from "@vitavision/ui";
import { RotateCcw } from "lucide-react";
import {
  defaultFixed,
  fixedNames,
  toggledFix,
  type FixSlot,
  type FixSlotChoices,
  type ModelKinds,
} from "./cameraParams";

const SLOT_LABEL: Record<FixSlot, string> = {
  intrinsics: "Intrinsics",
  projection: "Projection parameters",
  distortion: "Distortion terms",
  sensor: "Sensor tilt",
};

/** The names a fix list holds fixed in effect: its own, or the model's
 * default when it is left out. */
function effective(value: unknown, slot: FixSlot, model: ModelKinds): string[] {
  return Array.isArray(value) ? fixedNames(value) : (defaultFixed(slot, model) ?? []);
}

function sameNames(a: readonly string[], b: readonly string[]): boolean {
  return a.length === b.length && a.every((n) => b.includes(n));
}

/** A camera's whole fix mask as one row per slot that has parameters, the
 * slot's name on the left and its chips beside it: pressed is held fixed,
 * released is estimated. A list left out means "the model's default",
 * which the chips show as it applies and the first press makes explicit.
 * What a row's state means is in the hint beside its name. */
export function FixMask({
  model,
  slots,
  value,
  baseline,
  disabled,
  onChange,
}: {
  model: ModelKinds;
  slots: FixSlotChoices[];
  value: Record<string, unknown>;
  baseline: Record<string, unknown>;
  disabled: boolean;
  onChange: (next: Record<string, unknown>) => void;
}) {
  const set = (slot: FixSlot, next: string[] | undefined) => {
    const copy = { ...value };
    if (next === undefined) delete copy[slot];
    else copy[slot] = next;
    onChange(copy);
  };
  return (
    <div role="group" aria-label="Fixed parameters" className="flex flex-col gap-1.5">
      {slots.map(({ slot, choices }) => {
        const fixed = effective(value[slot], slot, model);
        const was = effective(baseline[slot], slot, model);
        const changed = !sameNames(fixed, was);
        const isDefault = !Array.isArray(value[slot]);
        return (
          <div
            key={slot}
            className={cn(
              changed &&
                "relative before:absolute before:top-0.5 before:bottom-0.5 before:-left-2.5 before:w-0.5 before:rounded-full before:bg-signal",
            )}
          >
            <Field
              as="group"
              layout="side"
              label={SLOT_LABEL[slot]}
              annotation={
                <span className="inline-flex items-center gap-1">
                  {changed && (
                    <span
                      role="img"
                      aria-label="changed"
                      className="size-1.5 rounded-full bg-signal"
                    />
                  )}
                  <InfoHint label={`About ${SLOT_LABEL[slot]}`}>
                    Pressed parameters are held fixed in the solve, released ones are
                    estimated.{" "}
                    {isDefault
                      ? "Left to the model's default; the first press makes the list explicit."
                      : "Set explicitly."}
                    {changed && ` Was: ${was.length > 0 ? was.join(" ") : "none"}.`}
                  </InfoHint>
                </span>
              }
            >
              <div className="flex flex-wrap items-center gap-1.5">
                {choices.map((name) => (
                  <ToggleChip
                    key={name}
                    checked={fixed.includes(name)}
                    disabled={disabled}
                    title={
                      fixed.includes(name)
                        ? `${name} is held fixed`
                        : `${name} is estimated`
                    }
                    onCheckedChange={(next) =>
                      set(slot, toggledFix(slot, model, fixed, name, next))
                    }
                  >
                    <span className="font-mono">{name}</span>
                  </ToggleChip>
                ))}
                {!isDefault && (
                  <IconButton
                    label="Use model default"
                    icon={<RotateCcw />}
                    size="sm"
                    disabled={disabled}
                    onClick={() => set(slot, undefined)}
                  />
                )}
              </div>
            </Field>
          </div>
        );
      })}
    </div>
  );
}

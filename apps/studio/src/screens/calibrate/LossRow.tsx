import { Field, InfoHint, NumberInput, Select, cn } from "@vitavision/ui";
import { LOSS_LABELS } from "./cameraParams";
import { DEFAULT_LOSS_SCALE } from "./curate";

interface Loss {
  kind?: string;
  scale?: number;
}

const asLoss = (value: unknown): Loss =>
  typeof value === "object" && value !== null ? value : {};

/** A robust loss as one row: its kind and, for a kind that has one, its
 * scale beside it. Marks itself when it differs from the baseline, as the
 * form's own fields do. */
export function LossRow({
  label,
  value,
  baseline,
  disabled,
  onChange,
}: {
  label: string;
  value: unknown;
  baseline: unknown;
  disabled: boolean;
  onChange: (next: Loss) => void;
}) {
  const loss = asLoss(value);
  const kind = loss.kind ?? "none";
  const changed = JSON.stringify(value) !== JSON.stringify(baseline);
  return (
    <div
      className={cn(
        changed &&
          "relative before:absolute before:top-0.5 before:bottom-0.5 before:-left-2.5 before:w-0.5 before:rounded-full before:bg-signal",
      )}
    >
      <Field
        as="group"
        layout="side"
        label={label}
        annotation={
          <span className="inline-flex items-center gap-1">
            {changed && (
              <span
                role="img"
                aria-label="changed"
                className="size-1.5 rounded-full bg-signal"
              />
            )}
            <InfoHint label={`About ${label}`}>
              Down-weights residuals larger than the scale, so a few bad detections do not
              pull the solution. None is plain least squares.
            </InfoHint>
          </span>
        }
      >
        <div className="flex items-center gap-2">
          <Select
            aria-label={label}
            className="w-36"
            value={kind}
            disabled={disabled}
            options={Object.entries(LOSS_LABELS).map(([k, text]) => ({
              value: k,
              label: k === "none" ? "None" : text,
            }))}
            onValueChange={(next) =>
              onChange(
                next === "none"
                  ? { kind: next }
                  : {
                      kind: next,
                      scale:
                        typeof loss.scale === "number" && loss.scale > 0
                          ? loss.scale
                          : DEFAULT_LOSS_SCALE,
                    },
              )
            }
          />
          {kind !== "none" && (
            <NumberInput
              aria-label={`${label} scale`}
              className="w-24"
              min={0}
              value={loss.scale ?? null}
              disabled={disabled}
              onValueChange={(scale) => onChange({ kind, scale })}
            />
          )}
        </div>
      </Field>
    </div>
  );
}

import { getAtPath, SchemaValueForm, type JsonSchema } from "@vitavision/forms";
import { Button, Field } from "@vitavision/ui";
import { Check } from "lucide-react";
import { useMemo } from "react";
import type { DatasetSpec } from "../../../api/generated/types";
import { fieldsComplete, fieldsUi, fieldsValue } from "./fieldsModel";
import type { Question } from "./newProjectModel";

/** An open field that is a structure (the pose columns, a whole pose
 * convention, the pairing), answered here by the Dataset form's fields for
 * it. Edits go into the draft at once; the field stays open until it is
 * complete and confirmed, so a seed shown is never taken silently. */
export function FieldsQuestion({
  question,
  manifest,
  schema,
  disabled,
  onEdit,
  onAnswer,
}: {
  question: Question;
  manifest: DatasetSpec;
  schema: JsonSchema;
  disabled: boolean;
  /** The draft with the field edited, still open. */
  onEdit: (next: DatasetSpec) => void;
  /** Confirm the field's value: it leaves `_unresolved`. */
  onAnswer: (value: unknown) => void;
}) {
  const { path } = question;
  const shown = useMemo(
    () => fieldsValue(manifest, path, schema),
    [manifest, path, schema],
  );
  const ui = useMemo(() => fieldsUi(shown, path, schema), [shown, path, schema]);
  const ready = fieldsComplete(shown, path, schema);
  return (
    <Field
      as="group"
      label={question.text}
      description={<span className="font-mono text-[11px]">{path}</span>}
    >
      <div className="flex flex-col gap-2">
        <SchemaValueForm
          schema={schema}
          value={shown}
          ui={ui}
          columns={1}
          disabled={disabled}
          onValueChange={(next) => onEdit(next as DatasetSpec)}
        />
        <Button
          size="sm"
          variant="secondary"
          className="self-start"
          disabled={disabled || !ready}
          aria-label={`Confirm: ${question.text}`}
          title={ready ? undefined : "Fill in every field first."}
          onClick={() => onAnswer(getAtPath(shown, path))}
        >
          <Check aria-hidden className="size-3.5" />
          Confirm
        </Button>
      </div>
    </Field>
  );
}

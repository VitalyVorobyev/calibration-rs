import { Field, InfoHint } from "@vitavision/ui";
import type { TargetCoverSpec } from "../../api/generated/types";
import { coverText } from "./coverText";

/** The target's cover where the dataset states it and the configuration does
 * not: a run uses the dataset's, and refuses a second, different one. */
export function DatasetCover({ cover }: { cover: TargetCoverSpec }) {
  return (
    <Field
      as="group"
      layout="side"
      label="Cover"
      annotation={
        <InfoHint label="About Cover">
          The transparent layer over the target. The dataset states it, so a run uses it;
          change it on the Dataset screen.
        </InfoHint>
      }
    >
      <span className="text-xs text-fg">
        {coverText(cover)}
        <span className="text-fg-muted"> · from the dataset</span>
      </span>
    </Field>
  );
}

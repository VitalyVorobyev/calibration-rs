/** Saving the detector settings being tried into the project: whether they
 * differ from the saved ones, whether the project can take them, and the
 * save. Shared by the Detector tab and the histogram's floor. */
import type { DetectorSpec, ProjectView } from "../../api/generated/types";
import { useDraft } from "../../project/draftStore";
import { useProject } from "../../project/projectStore";
import { canApply, sameDetector, savedDetector, specWithDetector } from "./detectorModel";

export function useApplyDetector({
  project,
  working,
  onWorking,
  onApplied,
}: {
  project: ProjectView;
  /** The settings being edited, or `null` when untouched. */
  working: DetectorSpec | null;
  onWorking: (next: DetectorSpec | null) => void;
  onApplied: (applied: boolean) => void;
}) {
  const draftDirty = useDraft((s) => s.manifestDirty);
  const base = savedDetector(project);
  const value = working ?? base;
  const changed = working !== null && !sameDetector(working, base);
  const writable = canApply(project);

  const apply = async () => {
    const spec = specWithDetector(project, value);
    if (spec === null) return;
    if (await useProject.getState().save(spec)) {
      onWorking(null);
      onApplied(true);
    }
  };

  /** Why Apply is not possible now, else `null`. */
  const blocked = !writable
    ? "The manifest is a file of its own: copy it into the project file on the Dataset screen to save settings"
    : draftDirty
      ? "Save or revert the unsaved edits on the Dataset screen first"
      : !changed
        ? "No change to apply"
        : null;

  return { value, base, changed, writable, draftDirty, blocked, apply };
}

/** The run's cameras as "Open snap…" names them. */
import type { ProjectView, RunInfo } from "../../../api/generated/types";
import { inlineManifest } from "../../../project/projectModel";
import type { SnapCamera } from "./matchImages";

/** The run's `count` cameras with the names their laser images had: those of
 * the dataset the run was calibrated from, or of the project for a run
 * without a record; by their index when neither describes them. */
export function snapCameras(
  run: RunInfo | null,
  project: Pick<ProjectView, "spec"> | null,
  count: number,
): SnapCamera[] {
  const state = run?.state;
  const dataset =
    state?.kind === "recorded" && state.source.kind === "calibrated"
      ? state.source.inputs.dataset
      : project && inlineManifest(project.spec);
  return dataset?.cameras.length === count
    ? dataset.cameras
    : Array.from({ length: count }, (_, i) => ({ id: `cam${i}` }));
}

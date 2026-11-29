import type { JsonSchema } from "@vitavision/forms";
import { DensityProvider, ErrorBox, SkeletonRows } from "@vitavision/ui";
import { useEffect, useMemo } from "react";
import { api } from "../../api";
import type { ProjectView } from "../../api/generated/types";
import { useDragResize } from "../../hooks/useDragResize";
import { useDraft } from "../../project/draftStore";
import { useDatasetProblems } from "../../project/problems";
import { withManifest } from "../../project/projectModel";
import { useProject } from "../../project/projectStore";
import { useProjectViews } from "../../project/useProjectViews";
import { useQuery } from "../../session/query";
import { useSelection } from "../../session/selection";
import { useStore } from "../../store";
import { countProblems, derivedWarnings, placeMessages } from "./datasetModel";
import { DatasetForm } from "./DatasetForm";
import { ManifestSource } from "./ManifestSource";
import { MatrixPane } from "./MatrixPane";
import { SaveBar } from "./SaveBar";
import { useViewKeys } from "./useViewKeys";
import { MAX_PANEL, MIN_PANEL, useDatasetLayout } from "./viewLayout";
import { ViewDetail } from "./ViewDetail";

/** The Dataset screen: how the data is laid out, as a tabbed form on the
 * left (its width draggable), the images of what that description finds in
 * the middle (a grid for one camera, the camera × view matrix for several),
 * and the selected image on the right. The description is an explicit draft:
 * every edit asks the library again what the layout and its problems are
 * (400 ms after the last), Save writes the manifest into the project file. A
 * manifest that is a file of its own is shown, and one click makes an
 * editable copy of it in the project file. */
export function DatasetScreen() {
  const project = useProject((s) => s.project);
  return project === null ? null : <DatasetBody project={project} />;
}

function DatasetBody({ project }: { project: ProjectView }) {
  const manifest = useDraft((s) => s.manifest);
  const baseline = useDraft((s) => s.baseManifest);
  const dirty = useDraft((s) => s.manifestDirty);
  const editable = useDraft((s) => s.editable);
  const setManifest = useDraft((s) => s.setManifest);
  const selection = useSelection((s) => s.selection);
  const setSelection = useSelection((s) => s.setSelection);
  const noRun = useStore((s) => s.data === null);
  const projectError = useProject((s) => s.error);
  const form = useQuery("dataset_form", {}, () => api.datasetForm());
  const schema = form.data?.schema as JsonSchema | undefined;

  // The draft judged by the library, in place of the saved project when the
  // manifest is the project's own.
  const spec = useMemo(
    () => (editable && manifest ? withManifest(project.spec, manifest) : null),
    [editable, manifest, project.spec],
  );
  const views = useProjectViews(
    project.dir,
    spec,
    true,
    // A referenced manifest changes with its file, not the project's.
    project.input_digest?.dataset ?? 0,
  );
  const reply = views.data;

  const messages = useMemo(
    () => [
      ...placeMessages(reply?.messages ?? [], manifest),
      ...derivedWarnings(reply, manifest),
    ],
    [reply, manifest],
  );
  const { errors, warnings } = countProblems(messages);
  const loose = messages.filter((m) => m.path === null);

  // The rail's badge counts what is wrong.
  useEffect(() => {
    useDatasetProblems.getState().set(project.dir, errors);
  }, [project.dir, errors]);

  // A save over a newer file is this screen's to explain (the draft keeps
  // the edits), not the shell's strip: take the project's error and read
  // the file again, which the draft answers with its own banner.
  useEffect(() => {
    if (projectError?.kind === "changed_on_disk") {
      useProject.getState().clearError();
      void useProject.getState().reload();
    }
  }, [projectError]);

  // Open on an image: the first view of the first camera, when nothing is
  // selected yet (the detail has nothing to say before).
  const viewCount = reply?.views.length ?? 0;
  useEffect(() => {
    const { selection: now, setSelection: select } = useSelection.getState();
    if (viewCount > 0 && now.view === null)
      select({ camera: now.camera ?? 0, view: 0, feature: null });
  }, [viewCount]);

  useViewKeys(noRun, reply?.views.length ?? 0, reply?.cameras.length ?? 0);

  const panel = useDatasetLayout((s) => s.panel);
  const setPanel = useDatasetLayout((s) => s.setPanel);
  const cell = useDatasetLayout((s) => s.cell);
  const setCell = useDatasetLayout((s) => s.setCell);
  useEffect(() => useDatasetLayout.getState().open(project.dir), [project.dir]);
  const resize = useDragResize({ value: panel, onChange: setPanel });

  const view = selection.view !== null ? (reply?.views[selection.view] ?? null) : null;
  const unreadable = project.dataset.kind === "unreadable" ? project.dataset.error : null;

  return (
    <DensityProvider value="compact">
      <div
        style={{
          gridTemplateColumns: `minmax(${MIN_PANEL}px,${panel}px) minmax(14rem,1fr) minmax(14rem,22rem)`,
        }}
        className="grid h-full min-h-0 gap-3"
      >
        <div className="relative min-h-0">
          <section
            aria-label="Description of the dataset"
            className="flex h-full min-h-0 flex-col overflow-hidden rounded-panel border border-line bg-surface"
          >
            {!editable && manifest && <ManifestSource project={project} />}
            {(unreadable || loose.length > 0) && (
              <div className="flex flex-col gap-2 p-3 pb-0">
                {unreadable && (
                  <ErrorBox>The manifest cannot be read: {unreadable.message}</ErrorBox>
                )}
                {loose.length > 0 && (
                  <ul
                    aria-label="Problems with the dataset"
                    className="flex flex-col gap-1.5 rounded-control border border-defect/30 bg-defect/8 p-2.5 text-xs"
                  >
                    {loose.map((m) => (
                      <li key={m.text} className="flex gap-2 text-fg">
                        <span
                          aria-hidden
                          className="mt-1.5 size-1.5 shrink-0 rounded-full bg-defect"
                        />
                        <span className="min-w-0 break-words">{m.text}</span>
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            )}
            {manifest && schema ? (
              <DatasetForm
                schema={schema}
                detectorDefaults={form.data?.detector_defaults ?? null}
                manifest={manifest}
                baseline={baseline}
                onChange={setManifest}
                messages={messages}
                views={reply}
                dataRoot={project.data_root}
                disabled={!editable}
              />
            ) : unreadable ? null : (
              <div
                role="status"
                aria-busy
                aria-label="Loading the description"
                className="p-3"
              >
                <SkeletonRows rows={6} />
              </div>
            )}
            <SaveBar
              dirty={dirty}
              errors={errors}
              warnings={warnings}
              editable={editable}
            />
          </section>
          <span
            role="separator"
            aria-orientation="vertical"
            aria-label="Width of the settings panel"
            aria-valuenow={panel}
            aria-valuemin={MIN_PANEL}
            aria-valuemax={MAX_PANEL}
            tabIndex={0}
            {...resize}
            className="absolute inset-y-0 -right-2 z-10 w-2 cursor-col-resize touch-none rounded-full outline-none hover:bg-signal/40 focus-visible:bg-signal/60"
          />
        </div>

        <section aria-label="Views" className="flex min-h-0 min-w-0 flex-col">
          <MatrixPane
            reply={reply}
            loading={views.loading}
            manifest={manifest}
            dataRoot={project.data_root}
            selection={selection}
            cell={cell}
            onCell={setCell}
            onSelect={(camera, v) => setSelection({ camera, view: v, feature: null })}
          />
        </section>

        <aside
          aria-label="Selected image"
          className="min-h-0 overflow-y-auto rounded-panel border border-line bg-surface p-3"
        >
          <ViewDetail
            view={view}
            cameraIndex={selection.camera}
            cameras={reply?.cameras ?? []}
            dataRoot={project.data_root}
            manifest={manifest}
            pairsPoses={reply?.poses != null}
            pairsLaser={reply?.laser_frames != null}
            onCamera={(camera) =>
              setSelection({ camera, view: selection.view, feature: null })
            }
          />
        </aside>
      </div>
    </DensityProvider>
  );
}

import { SchemaValueForm } from "@vitavision/forms";
import {
  Badge,
  Callout,
  Disclosure,
  IconButton,
  InfoHint,
  Select,
  Skeleton,
  Tabs,
  cn,
} from "@vitavision/ui";
import { RotateCcw } from "lucide-react";
import { useMemo, useState } from "react";
import { api } from "../../api";
import type { ProjectView } from "../../api/generated/types";
import { changedPaths } from "../../project/configEdit";
import {
  baselineValue,
  projectTopology,
  useRunEditor,
  workingConfig,
  type Baseline,
} from "../../project/runEditor";
import { useReadOnly } from "../../session/jobs";
import { useQuery } from "../../session/query";
import { exportKindLabel } from "../../store/exportKind";
import { curateConfig, seedLossScales } from "./curate";
import { cameraRenderer } from "./cameraRenderer";
import { useElementWidth } from "../../hooks/useElementWidth";
import { PatchView } from "./PatchView";
import { RerunNotice } from "./RerunNotice";
import { TAB_LAYOUT, changedCounts, sheetTabs, tabUi, type SheetTabId } from "./sheet";
import type { EditorCheck } from "./useEditorCheck";

/** The parameter editor: the configuration the next run takes, curated
 * groups first and every other field behind them, each field marked when
 * it differs from the baseline, with the library's own words when a value
 * does not check. */
export function ParameterEditor({
  project,
  check,
}: {
  project: ProjectView;
  check: EditorCheck;
}) {
  const editor = useRunEditor();
  const [active, setActive] = useState<SheetTabId>("camera");
  const [widthRef, width] = useElementWidth<HTMLElement>();
  const readOnly = useReadOnly();
  const { form } = editor;
  const working = workingConfig(editor, project);
  const base = baselineValue(editor.baseline, project, form);
  const topology = projectTopology(project);

  // The layout reads the schema and the defaults, never the edits, so it
  // is built once per workflow.
  const ui = useMemo(
    () => (form ? curateConfig(form.schema, form.default) : null),
    [form],
  );
  const tabs = useMemo(() => (ui ? sheetTabs(ui) : []), [ui]);
  const lossPaths = useMemo(
    () => ui?.groups?.find((g) => g.id === "loss")?.fields ?? [],
    [ui],
  );
  const views = useQuery("project_views", { dir: project.dir }, () =>
    api.projectViews({ dir: project.dir }),
  );
  const cameras = views.data?.cameras;
  const viewCount = views.data?.views.length ?? null;
  const datasetCover =
    project.dataset.kind === "ok" ? (project.dataset.spec.target_cover ?? null) : null;
  const renderField = useMemo(
    () => cameraRenderer(working, base, cameras ?? [], viewCount, datasetCover),
    [working, base, cameras, viewCount, datasetCover],
  );
  // Two columns once the sheet has room for a side label and a control twice.
  const wide = width !== null && width >= 560;
  const changes = useMemo(() => changedPaths(working, base), [working, base]);
  const runs = project.runs.filter(
    (r) => r.state.kind === "recorded" && r.state.source.kind === "calibrated",
  );

  if (editor.formError) {
    return (
      <Callout tone="error" title="The configuration form did not load">
        {editor.formError}
      </Callout>
    );
  }
  if (!form || !ui || topology === null) {
    return (
      <div role="status" aria-busy className="flex flex-col gap-3">
        <Skeleton className="h-8 w-64" />
        <Skeleton className="h-40 w-full" />
        <Skeleton className="h-40 w-full" />
      </div>
    );
  }

  const tab = tabs.find((t) => t.id === active) ?? tabs[0];
  const layout = TAB_LAYOUT[tab?.id ?? "camera"];
  const counts = changedCounts(tabs, changes);

  return (
    <section ref={widthRef} aria-label="Parameters" className="flex flex-col gap-3">
      <h2 className="sr-only">Parameters</h2>
      <header className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2">
        <Tabs
          label="Parameter groups"
          idPrefix="params"
          items={tabs.map((t) => ({
            id: t.id,
            label: t.label,
            ...(counts.has(t.id) ? { count: counts.get(t.id)! } : {}),
          }))}
          active={tab?.id ?? "camera"}
          onSelect={setActive}
        />
        <div className="flex items-center gap-2">
          <Select
            aria-label="Compare with"
            className="h-7 w-44 text-xs"
            value={baselineKey(editor.baseline)}
            disabled={readOnly}
            onValueChange={(value) => {
              if (value === "default" || value === "project") {
                void editor.setBaseline(value);
              } else if (value.startsWith("run:")) {
                void editor.setBaseline("run", value.slice(4));
              }
            }}
            options={[
              { value: "default", label: "Library default" },
              { value: "project", label: "Project configuration" },
              ...runs.map((r) => ({
                value: `run:${r.id}`,
                label: r.id,
                note: r.notes.label ?? "",
              })),
            ]}
          />
          <InfoHint label="About the parameters">
            {exportKindLabel(topology)}. Edits apply to the next run only. Fields that
            differ from the compared configuration are marked.
          </InfoHint>
          <Badge tone={changes.length > 0 ? "info" : "neutral"}>
            {changes.length === 0
              ? "No changes"
              : `${changes.length} change${changes.length === 1 ? "" : "s"}`}
          </Badge>
          <IconButton
            label="Reset all"
            hint="Put the editor back to the project's configuration"
            icon={<RotateCcw />}
            disabled={readOnly || (editor.edits === null && editor.fromRun === null)}
            onClick={() => editor.reset()}
          />
        </div>
      </header>

      <RerunNotice project={project} />
      {project.config.kind === "invalid" && (
        <Callout tone="warning" title="The project's configuration does not resolve">
          <span className="text-xs">
            {project.config.error.message} The editor starts from the library defaults.
          </span>
        </Callout>
      )}

      {tab && (
        <div
          role="tabpanel"
          id={`params-panel-${tab.id}`}
          aria-labelledby={`params-tab-${tab.id}`}
        >
          <SchemaValueForm
            key={`${form.topology}:${tab.id}`}
            schema={form.schema}
            value={working}
            baseline={base}
            ui={tabUi(ui, tabs, tab.id)}
            messages={check.messages}
            renderField={renderField}
            columns={wide && layout.twoColumns ? 2 : 1}
            labelPlacement="side"
            className={cn(
              layout.className,
              // A lone group's heading would repeat the tab's name.
              tab.groups.length === 1 && "[&>section>div:first-child]:sr-only",
            )}
            disabled={readOnly}
            onValueChange={(next) =>
              editor.edit(seedLossScales(working, next, lossPaths))
            }
          />
        </div>
      )}

      <Disclosure summary="Resulting patch">
        <PatchView patch={editor.editorPatch} />
      </Disclosure>
    </section>
  );
}

function baselineKey(baseline: Baseline): string {
  return baseline.kind === "run" ? `run:${baseline.id}` : baseline.kind;
}

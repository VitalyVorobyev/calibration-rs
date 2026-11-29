import type { JsonSchema, RenderField } from "@vitavision/forms";
import { SchemaValueForm } from "@vitavision/forms";
import { Tabs } from "@vitavision/ui";
import { useCallback, useMemo, useState } from "react";
import type {
  DatasetSpec,
  DetectorDefaults,
  ProjectViews,
} from "../../api/generated/types";
import { CamerasEditor } from "./CamerasEditor";
import { cornerStrategy } from "./detectorUi";
import { formMessages, usesLaser, type DraftMessage } from "./datasetModel";
import {
  datasetTabs,
  datasetUi,
  TAB_LABELS,
  tabProblems,
  workflowUi,
  type DatasetTab,
} from "./datasetUi";

/** The manifest's description: the workflow as a header row, then the
 * library's schema over a few tabs (cameras and pairing, target, robot
 * poses, laser, detector), each a dense list of property rows. Every changed
 * field is marked against the saved manifest with its reset (a rule and a
 * button in a slot kept for every row, so an edit moves nothing), the library's
 * messages sit under the fields they are about, and a tab that holds a
 * problem says how many. The cameras are a list of cards (`CamerasEditor`):
 * the schema's own control for a list of structures is a JSON box. */
export function DatasetForm({
  schema,
  detectorDefaults,
  manifest,
  baseline,
  onChange,
  messages,
  views,
  dataRoot,
  disabled,
}: {
  schema: JsonSchema;
  /** The library's detector defaults, shown in place of the options left unset. */
  detectorDefaults: DetectorDefaults | null;
  manifest: DatasetSpec;
  baseline: DatasetSpec | null;
  onChange: (next: DatasetSpec) => void;
  messages: readonly DraftMessage[];
  views: ProjectViews | null;
  dataRoot: string;
  disabled: boolean;
}) {
  const [chosen, setChosen] = useState<DatasetTab>("cameras");
  const tabs = useMemo(() => datasetTabs(manifest.topology), [manifest.topology]);
  // A workflow that leaves the chosen tab out falls back to the first.
  const tab = tabs.includes(chosen) ? chosen : "cameras";
  const strategy = cornerStrategy(manifest.detector);
  const ui = useMemo(
    () =>
      datasetUi(
        manifest.topology,
        manifest.cameras.length,
        tab,
        manifest.target.kind,
        strategy,
        detectorDefaults,
      ),
    [
      manifest.topology,
      manifest.cameras.length,
      tab,
      manifest.target.kind,
      strategy,
      detectorDefaults,
    ],
  );
  const header = useMemo(() => workflowUi(), []);
  const fieldMessages = useMemo(() => formMessages(messages), [messages]);
  const problems = useMemo(() => tabProblems(messages), [messages]);
  const laser = usesLaser(manifest.topology);

  const renderField = useCallback<RenderField>(
    (ctx) =>
      ctx.path === "cameras" ? (
        <CamerasEditor
          cameras={manifest.cameras}
          baseline={baseline?.cameras ?? null}
          onChange={(cameras) => onChange({ ...manifest, cameras })}
          views={views}
          dataRoot={dataRoot}
          laser={laser}
          disabled={disabled}
          messages={fieldMessages}
        />
      ) : undefined,
    [manifest, baseline, onChange, views, dataRoot, laser, disabled, fieldMessages],
  );

  const common = {
    schema,
    value: manifest,
    baseline: baseline ?? undefined,
    messages: fieldMessages,
    columns: 1 as const,
    disabled,
    onValueChange: (v: unknown) => onChange(v as DatasetSpec),
  };

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <div className="px-3 pt-3 pb-2">
        <SchemaValueForm {...common} ui={header} />
      </div>
      <Tabs
        label="Dataset settings"
        idPrefix="dataset"
        className="px-3"
        active={tab}
        onSelect={setChosen}
        items={tabs.map((id) => {
          const n = problems.get(id) ?? 0;
          return {
            id,
            label: TAB_LABELS[id],
            ...(n > 0
              ? { count: n, title: `${n} ${n === 1 ? "problem" : "problems"}` }
              : {}),
          };
        })}
      />
      <div
        role="tabpanel"
        id={`dataset-panel-${tab}`}
        aria-labelledby={`dataset-tab-${tab}`}
        className="min-h-0 flex-1 overflow-y-auto p-3"
      >
        <SchemaValueForm {...common} ui={ui} renderField={renderField} />
      </div>
    </div>
  );
}

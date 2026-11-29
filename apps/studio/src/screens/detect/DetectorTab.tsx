import { SchemaValueForm, type JsonSchema } from "@vitavision/forms";
import {
  Badge,
  Button,
  Callout,
  ErrorBox,
  IconButton,
  SegmentedControl,
  SkeletonRows,
} from "@vitavision/ui";
import { RotateCcw, ScanSearch } from "lucide-react";
import { useMemo } from "react";
import { api } from "../../api";
import type {
  DetectionDetail,
  DetectorSpec,
  ProjectView,
} from "../../api/generated/types";
import { useReadOnly } from "../../session/jobs";
import { useQuery } from "../../session/query";
import { detectorSchema, detectorUi, sameDetector } from "./detectorModel";
import { useApplyDetector } from "./useApplyDetector";
import { describeDiff, diffDetections } from "./overlayModel";
import type { PreviewState } from "./useDetectData";

export type ShownDetection = "saved" | "preview";

/** The detector's settings for trying out. Edit them (the form is the
 * library's own schema, changed fields marked against the saved settings),
 * Preview runs the detector on this image with them and nothing else is
 * written, and Apply to project saves them into the manifest, after which
 * the other images' detections are stale and Detect all reads them again. */
export function DetectorTab({
  project,
  working,
  onWorking,
  hasImage,
  preview,
  onPreview,
  shown,
  onShown,
  saved,
  detecting,
  onRedetect,
  applied,
  onApplied,
}: {
  project: ProjectView;
  /** The settings being edited, or `null` when untouched (the saved ones). */
  working: DetectorSpec | null;
  onWorking: (next: DetectorSpec | null) => void;
  hasImage: boolean;
  preview: PreviewState | null;
  onPreview: () => void;
  shown: ShownDetection;
  onShown: (next: ShownDetection) => void;
  /** The image's cached detection, to compare the preview with. */
  saved: DetectionDetail | undefined;
  /** A detect-all job is live. */
  detecting: boolean;
  onRedetect: () => void;
  /** The settings were just applied (offer to detect again). */
  applied: boolean;
  onApplied: (applied: boolean) => void;
}) {
  const readOnly = useReadOnly();
  const form = useQuery("dataset_form", {}, () => api.datasetForm());
  const schema = useMemo(
    () => detectorSchema(form.data?.schema as JsonSchema | undefined),
    [form.data],
  );
  const { value, base, changed, writable, draftDirty, apply } = useApplyDetector({
    project,
    working,
    onWorking,
    onApplied,
  });

  const targetKind =
    project.dataset.kind === "ok" ? project.dataset.spec.target.kind : "";
  const defaults = form.data?.detector_defaults ?? null;
  const ui = useMemo(
    () => detectorUi(targetKind, value, defaults),
    [targetKind, value, defaults],
  );

  const diff = useMemo(
    () => (preview?.detail && saved ? diffDetections(saved, preview.detail) : null),
    [preview, saved],
  );

  return (
    <div className="flex min-h-0 flex-1 flex-col gap-3 overflow-y-auto">
      {!writable && (
        <Callout tone="info" title="Uses a dataset.toml outside this project">
          Preview works. To save detector settings, make an editable copy on the Dataset
          screen.
        </Callout>
      )}
      {draftDirty && writable && (
        <Callout tone="warning" title="Unsaved dataset edits">
          Save or revert the edits on the Dataset screen first: applying the detector
          writes the project file.
        </Callout>
      )}
      {applied && !changed && (
        <Callout
          tone="success"
          title="Detector settings saved"
          actions={
            <>
              <Button size="sm" disabled={readOnly || detecting} onClick={onRedetect}>
                Detect all with the new settings
              </Button>
              <Button size="sm" variant="ghost" onClick={() => onApplied(false)}>
                Later
              </Button>
            </>
          }
        >
          The detections of the other images were made with the old settings. Detect all
          reads them again with the new ones.
        </Callout>
      )}

      {schema === null ? (
        form.error ? (
          <ErrorBox>The settings form is not available: {form.error.message}</ErrorBox>
        ) : (
          <div role="status" aria-busy aria-label="Loading the settings">
            <SkeletonRows rows={5} />
          </div>
        )
      ) : (
        <SchemaValueForm
          schema={schema}
          value={{ detector: value }}
          baseline={{ detector: base }}
          ui={ui}
          columns={1}
          disabled={readOnly}
          onValueChange={(next) => {
            const detector = (next as { detector?: DetectorSpec | null }).detector ?? {};
            onWorking(sameDetector(detector, base) ? null : detector);
          }}
        />
      )}

      <div className="sticky bottom-0 flex flex-col gap-2 border-t border-line bg-surface pt-2">
        {preview && (
          <div className="flex flex-col gap-1.5" aria-label="Preview result">
            <div className="flex flex-wrap items-center gap-2">
              <Badge tone="info">Preview (unsaved settings)</Badge>
              {preview.detail && saved && (
                <SegmentedControl
                  aria-label="Detection shown"
                  value={shown}
                  onValueChange={(v) => onShown(v === "preview" ? "preview" : "saved")}
                  options={[
                    { value: "saved", label: "Saved" },
                    { value: "preview", label: "Preview" },
                  ]}
                />
              )}
            </div>
            {preview.loading && <p className="text-xs text-fg-muted">Detecting…</p>}
            {preview.error && (
              <p role="alert" className="text-xs text-defect">
                The preview failed: {preview.error.message}
              </p>
            )}
            {preview.detail && (
              <p className="text-xs text-fg" role="status">
                {preview.detail.features.length} features.{" "}
                {diff ? describeDiff(diff) : "No saved detection to compare with."}
              </p>
            )}
          </div>
        )}
        <div className="flex flex-wrap items-center gap-2">
          <IconButton
            label="Preview on this image"
            hint="Runs the detector on this image with these settings. Nothing is written until you apply them to the project."
            variant="secondary"
            icon={<ScanSearch />}
            disabled={!hasImage || preview?.loading === true}
            onClick={onPreview}
          />
          <Button
            size="sm"
            variant="primary"
            disabled={readOnly || !writable || draftDirty || !changed}
            onClick={() => void apply()}
          >
            Apply to project
          </Button>
          <IconButton
            label="Discard"
            hint="Back to the saved settings"
            icon={<RotateCcw />}
            disabled={!changed && preview === null}
            onClick={() => {
              onWorking(null);
              onShown("saved");
            }}
          />
        </div>
      </div>
    </div>
  );
}

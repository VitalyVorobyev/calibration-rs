import { api, StudioError } from "../../api";
import {
  Button,
  Empty,
  ErrorBox,
  SegmentedControl,
  Select,
  ToggleChip,
} from "@vitavision/ui";
import type { StageView } from "@vitavision/stage2d";
import { lazy, Suspense, useMemo, useRef, useState } from "react";
import { NoImageList } from "../../components/NoImageList";
import { PoseStepper } from "../../components/PoseStepper";
import { ToolbarGroup, ViewerToolbar } from "../../components/ViewerToolbar";
import { useStore } from "../../store";
import { DepthStage } from "./DepthStage";
import { loadDisparityView, type DisparityView } from "./depthView";
import {
  BLOCK_SIZES,
  DEFAULT_BLOCK_SIZE,
  DEFAULT_DOWNSCALE,
  DOWNSCALES,
  downscaleLabel,
  matchedAtLabel,
  matchParams,
} from "./matchParams";

// Three.js is heavy (~900 KB); only pull it in when the 3D view is opened.
const PointCloudView = lazy(() =>
  import("./PointCloudView").then((m) => ({ default: m.PointCloudView })),
);

/** A reprojected 3D point cloud (flat position/colour arrays). */
type ViewMode = "rectified" | "disparity" | "overlay" | "depth" | "3d";

const VIEW_LABEL: Record<ViewMode, string> = {
  rectified: "rectified pair",
  disparity: "disparity",
  overlay: "overlay",
  depth: "depth",
  "3d": "3D cloud",
};

const VIEW_MODES = Object.keys(VIEW_LABEL) as ViewMode[];

/** Dense stereo / depth workspace: rectify a synchronized pair and dense-match
 * it server-side (the `disparity` job), then colour its fields here. */
export function DepthWorkspace() {
  const data = useStore((s) => s.data);
  const kind = useStore((s) => s.kind);
  const frames = useStore((s) => s.frames);
  const poseValues = useStore((s) => s.poseValues);
  const cameraValues = useStore((s) => s.cameraValues);
  const selectedPose = useStore((s) => s.selectedPose);
  const cameraA = useStore((s) => s.cameraA);
  const cameraB = useStore((s) => s.cameraB);
  const setSelectedPose = useStore((s) => s.setSelectedPose);
  const setCamera = useStore((s) => s.setCamera);

  const [semiGlobal, setSemiGlobal] = useState(true);
  const [viewMode, setViewMode] = useState<ViewMode>("overlay");
  const [resultState, setResultState] = useState<{
    key: string;
    result: DisparityView | null;
    error: string | null;
    /** The downscale the result was matched at (the control may have moved on). */
    downscale: number;
  } | null>(null);
  const [loading, setLoading] = useState(false);
  const [blockSize, setBlockSize] = useState(DEFAULT_BLOCK_SIZE);
  const [downscale, setDownscale] = useState<number>(DEFAULT_DOWNSCALE);
  // The zoom and pan of the 2D views, kept per image size: the fields share
  // one, the side-by-side pair (twice as wide) has its own, and a view of
  // another matching size is not carried over.
  const [stageViews, setStageViews] = useState<Record<string, StageView | null>>({});
  const requestSeqRef = useRef(0);

  const frameA = useMemo(
    () => frames.find((f) => f.pose === selectedPose && f.camera === cameraA) ?? null,
    [frames, selectedPose, cameraA],
  );
  const frameB = useMemo(
    () => frames.find((f) => f.pose === selectedPose && f.camera === cameraB) ?? null,
    [frames, selectedPose, cameraB],
  );
  const selectionKey = `${poseValues.length}|${selectedPose}|${cameraA}|${cameraB}|${frameA?.abs_path ?? ""}|${frameB?.abs_path ?? ""}`;
  const view = resultState?.key === selectionKey ? resultState.result : null;
  const result = view?.result ?? null;
  const error = resultState?.key === selectionKey ? resultState.error : null;
  const cloud = view?.cloud ?? null;

  if (!data || !kind) {
    return (
      <div className="flex min-h-0 flex-1 flex-col gap-3">
        <h2 className="text-sm font-semibold tracking-tight text-fg">
          Depth (dense stereo)
        </h2>
        <Empty className="flex-1 justify-center rounded-panel border border-dashed border-line bg-surface px-6 [&>p]:max-w-md">
          Load a rig export (two cameras + extrinsics) to compute dense disparity.
        </Empty>
      </div>
    );
  }
  const isRig =
    Array.isArray(data.cameras) &&
    Array.isArray(data.cam_se3_rig) &&
    data.cameras.length >= 2;
  if (!isRig) {
    return (
      <div className="flex min-h-0 flex-1 flex-col gap-3">
        <h2 className="text-sm font-semibold tracking-tight text-fg">
          Depth (dense stereo)
        </h2>
        <Empty className="flex-1 justify-center rounded-panel border border-dashed border-line bg-surface px-6 [&>p]:max-w-md">
          Dense matching needs a stereo rig export (two cameras with extrinsics).
        </Empty>
      </div>
    );
  }

  if (!frames.some((f) => f.abs_path !== null)) {
    return (
      <div className="flex min-h-0 flex-1 flex-col gap-3">
        <h2 className="text-sm font-semibold tracking-tight text-fg">
          Depth (dense stereo)
        </h2>
        <div className="flex flex-1 rounded-panel border border-dashed border-line bg-surface">
          <NoImageList />
        </div>
      </div>
    );
  }

  const canCompute = frameA != null && frameB != null && cameraA !== cameraB && !loading;

  const compute = async () => {
    const named = useStore.getState().run;
    if (!frameA?.abs_path || !frameB?.abs_path || named === null) return;
    const seq = ++requestSeqRef.current;
    const key = selectionKey;
    setLoading(true);
    setResultState((prev) =>
      prev?.key === key
        ? { key, result: prev.result, error: null, downscale: prev.downscale }
        : { key, result: null, error: null, downscale },
    );
    const args = {
      run: named,
      path_a: frameA.abs_path,
      path_b: frameB.abs_path,
      cam_a: cameraA,
      cam_b: cameraB,
      pose: selectedPose,
      params: matchParams({ blockSize, semiGlobal, downscale }),
    };
    const run = async () =>
      loadDisparityView(await (await api.jobs.disparity(args)).result);
    try {
      let next: DisparityView;
      try {
        next = await run();
      } catch (e) {
        // The blob store dropped the output: the job makes it again.
        if (!(e instanceof StudioError && e.kind === "blob_expired")) throw e;
        next = await run();
      }
      if (requestSeqRef.current === seq) {
        setResultState({ key, result: next, error: null, downscale });
      }
    } catch (e) {
      if (requestSeqRef.current === seq) {
        setResultState({ key, result: null, error: String(e), downscale });
      }
    } finally {
      if (requestSeqRef.current === seq) {
        setLoading(false);
      }
    }
  };

  // "3d" is rendered as WebGL below.
  const imgSrc = view == null || viewMode === "3d" ? null : view.images[viewMode];
  // The rectified pair is the two matched images side by side.
  const pair = viewMode === "rectified";
  const stageWidth = result ? (pair ? 2 * result.width : result.width) : 0;
  const stageKey = result
    ? `${pair ? "pair" : "field"}|${result.width}×${result.height}`
    : "";

  return (
    <section className="flex min-h-0 flex-1 flex-col gap-2.5">
      <ViewerToolbar label="Depth display">
        <ToolbarGroup label="Target">
          <PoseStepper
            poseValues={poseValues}
            selectedPose={selectedPose}
            onSelectPose={(p) => setSelectedPose(p)}
          />
        </ToolbarGroup>
        <ToolbarGroup label="Pair">
          {(
            [
              ["left", cameraA, "A"],
              ["right", cameraB, "B"],
            ] as const
          ).map(([name, value, which]) => (
            <div key={name} className="flex items-center gap-1.5">
              <span className="font-mono text-[11px] text-fg-muted">{name}</span>
              <Select
                aria-label={name}
                className="h-7 w-16 font-mono text-xs"
                value={String(value)}
                options={cameraValues.map((i) => ({
                  value: String(i),
                  label: String(i),
                }))}
                onValueChange={(v) => setCamera(Number(v), which)}
              />
            </div>
          ))}
        </ToolbarGroup>
        <ToolbarGroup label="Matching">
          <ToggleChip
            checked={semiGlobal}
            onCheckedChange={setSemiGlobal}
            title="Semi-global aggregation: fills low-texture regions"
          >
            SGM
          </ToggleChip>
          <div className="flex items-center gap-1.5">
            <span className="font-mono text-[11px] text-fg-muted">downscale</span>
            <Select
              aria-label="Downscale"
              className="h-7 w-24 font-mono text-xs"
              value={String(downscale)}
              options={DOWNSCALES.map((d) => ({
                value: String(d),
                label: downscaleLabel(d),
              }))}
              onValueChange={(v) => setDownscale(Number(v))}
            />
          </div>
          <div className="flex items-center gap-1.5">
            <span className="font-mono text-[11px] text-fg-muted">block</span>
            <Select
              aria-label="Block size"
              className="h-7 w-16 font-mono text-xs"
              value={String(blockSize)}
              options={BLOCK_SIZES.map((b) => ({ value: String(b), label: String(b) }))}
              onValueChange={(v) => setBlockSize(Number(v))}
            />
          </div>
          <Button
            variant="primary"
            size="sm"
            loading={loading}
            onClick={() => void compute()}
            disabled={!canCompute}
          >
            {loading ? "Matching…" : "Compute disparity"}
          </Button>
        </ToolbarGroup>
        {result && (
          <ToolbarGroup label="View">
            <SegmentedControl
              aria-label="View"
              value={viewMode}
              options={VIEW_MODES.map((m) => ({ value: m, label: VIEW_LABEL[m] }))}
              onValueChange={(v) => setViewMode(v as ViewMode)}
            />
          </ToolbarGroup>
        )}
      </ViewerToolbar>

      {error && <ErrorBox>{error}</ErrorBox>}

      <div className="relative grid min-h-0 flex-1 place-items-center overflow-hidden rounded-control bg-raised">
        {viewMode === "3d" && cloud ? (
          <Suspense fallback={<Hint>Loading 3D…</Hint>}>
            <div className="absolute inset-0">
              <PointCloudView positions={cloud.positions} colors={cloud.colors} />
            </div>
          </Suspense>
        ) : imgSrc && result ? (
          <DepthStage
            // A new matching size is a new stage: it opens fitted.
            key={stageKey}
            src={imgSrc}
            label={VIEW_LABEL[viewMode]}
            width={stageWidth}
            height={result.height}
            view={stageViews[stageKey] ?? null}
            onView={(next) => setStageViews((prev) => ({ ...prev, [stageKey]: next }))}
          />
        ) : (
          <Hint>
            {cameraA === cameraB
              ? "Pick two different cameras (left ≠ right)."
              : frameA && frameB
                ? "Press “Compute disparity” to rectify and dense-match this pair."
                : "No image pair for this pose / camera selection."}
          </Hint>
        )}
      </div>

      {result && (
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1 font-mono text-[11px] text-fg-muted">
          <Stat
            label="mode"
            value={result.metrics.semi_global ? "semi-global" : "block"}
          />
          <Stat label="density" value={`${(result.metrics.density * 100).toFixed(1)}%`} />
          <Stat
            label="disparity"
            value={`${result.metrics.disp_min.toFixed(1)}–${result.metrics.disp_max.toFixed(1)} px`}
          />
          <Stat
            label="planarity RMS"
            value={
              result.metrics.plane_rms == null
                ? "—"
                : `${result.metrics.plane_rms.toFixed(2)} px`
            }
          />
          <Stat label="plane inliers" value={`${result.metrics.plane_inliers}`} />
          <Stat label="cloud points" value={`${result.point_count}`} />
          <Stat
            label="baseline"
            value={`${(result.metrics.baseline_m * 1000).toFixed(0)} mm`}
          />
          <span data-testid="matched-at">
            {matchedAtLabel(
              result.width,
              result.height,
              resultState?.downscale ?? downscale,
            )}
          </span>
        </div>
      )}
    </section>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <span>
      {label} <span className="text-fg tabular-nums">{value}</span>
    </span>
  );
}

function Hint({ children }: { children: React.ReactNode }) {
  return (
    <p className="max-w-[26rem] text-center text-[12px] text-fg-muted">{children}</p>
  );
}

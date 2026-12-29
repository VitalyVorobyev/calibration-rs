import { DensityProvider, Empty, Tooltip } from "@vitavision/ui";
import { ChartScatter, Layers, ScanLine } from "lucide-react";
import { useCallback, useMemo, useRef, useState } from "react";
import { indexChoices } from "../../components/cameraChoices";
import { CameraPicker } from "../../components/CameraPicker";
import { PoseStepper } from "../../components/PoseStepper";
import {
  LayerToggles,
  ToolbarGroup,
  ViewerToolbar,
} from "../../components/ViewerToolbar";
import { adaptSceneExport } from "../../lib/sceneExport";
import { runSummary } from "../../project/projectModel";
import { useProject } from "../../project/projectStore";
import { useReadOnly } from "../../session/jobs";
import { useStore } from "../../store";
import { exportKindLabel } from "../../store/exportKind";
import { cameraImageSizes } from "./cameraImageSizes";
import {
  CameraIntrinsicsPanel,
  RelativePosePanel,
  TargetExtrinsicsPanel,
} from "./InspectorPanels";
import { CameraMove } from "./laser/CameraMove";
import { LaserAside } from "./laser/LaserAside";
import { LaserControls, SnapButtons } from "./laser/LaserControls";
import { LaserLegend } from "./laser/LaserLegend";
import { LaserPoints } from "./laser/LaserPoints";
import { snapCameras } from "./laser/snapCameras";
import { SnapDialog } from "./laser/SnapDialog";
import { useLaserLayer } from "./laser/useLaserLayer";
import { Scene } from "./Scene";

/** 3D rig scene + side panel that breaks down the
 * selected camera's intrinsics, the camera→target extrinsic for the
 * active pose, and the selected camera's pose relative to a chosen
 * reference camera (default cam 0). Click a frustum to pick a camera;
 * click a board to pick a pose. A rig with lasers also shows what they
 * measure (`laser/`): the active pose's laser lines as points with their
 * crossings, or an object's, from one laser image per camera. */
export function Viewer3DWorkspace() {
  // The element the active camera's label is drawn into: one this view owns,
  // so the label's DOM leaves it with the view, not from a canvas element
  // that is already gone when the scene unmounts.
  const labelPortal = useRef<HTMLDivElement>(null);
  const data = useStore((s) => s.data);
  const kind = useStore((s) => s.kind);
  const frames = useStore((s) => s.frames);
  const cameraA = useStore((s) => s.cameraA);
  const selectedPose = useStore((s) => s.selectedPose);
  const setSelectedPose = useStore((s) => s.setSelectedPose);
  const [showAllPoses, setShowAllPoses] = useState(false);
  // Seen from near, the planes cover the laser points: with those shown they
  // start hidden, and the choice is kept for each of the two pictures.
  const [laserPlanes, setLaserPlanes] = useState({ alone: true, withPoints: false });
  const [referenceCamera, setReferenceCamera] = useState<number>(0);
  // Why a camera's outline leaves its distortion out, by camera.
  const [outlineErrors, setOutlineErrors] = useState<ReadonlyMap<number, string>>(
    () => new Map(),
  );
  const onOutlineError = useCallback((camera: number, message: string | null) => {
    setOutlineErrors((prev) => {
      if ((prev.get(camera) ?? null) === message) return prev;
      const next = new Map(prev);
      if (message === null) next.delete(camera);
      else next.set(camera, message);
      return next;
    });
  }, []);

  // The shown run's record states each camera's image size.
  const run = useStore((s) => s.run);
  const runInfo = useProject((s) =>
    run && s.project?.dir === run.dir
      ? (s.project.runs.find((r) => r.id === run.id) ?? null)
      : null,
  );
  const cameraDimensions = useMemo(
    () => cameraImageSizes(runInfo ? runSummary(runInfo) : null, frames),
    [runInfo, frames],
  );

  // Rig exports render directly; a single-camera laserline export is
  // lifted into a one-camera rig at the origin so its laser plane + poses
  // show up too.
  const sceneData = useMemo(() => (data ? adaptSceneExport(data) : null), [data]);

  const project = useProject((s) => s.project);
  const readOnly = useReadOnly();
  const laser = useLaserLayer(run, kind, sceneData, selectedPose);
  const [openingSnap, setOpeningSnap] = useState(false);
  const picture = laser.on || laser.object ? "withPoints" : "alone";
  const showLaserPlanes = laserPlanes[picture];

  if (!data || !kind || !sceneData) {
    return (
      <div className="flex min-h-0 flex-1 flex-col gap-3">
        <h2 className="text-sm font-semibold tracking-tight text-fg">3D viewer</h2>
        <Empty className="flex-1 justify-center rounded-panel border border-dashed border-line bg-surface px-6 [&>p]:max-w-md">
          Load a rig export to see cameras and target poses in 3D.
        </Empty>
      </div>
    );
  }

  const camerasArr = sceneData.cameras;
  const camSe3Rig = sceneData.cam_se3_rig;
  const rigSe3Target = sceneData.rig_se3_target;
  const isRig =
    Array.isArray(camerasArr) &&
    Array.isArray(camSe3Rig) &&
    Array.isArray(rigSe3Target) &&
    camerasArr.length > 0;

  if (!isRig) {
    return (
      <div className="flex min-h-0 flex-1 flex-col gap-3">
        <h2 className="text-sm font-semibold tracking-tight text-fg">3D viewer</h2>
        <Empty className="flex-1 justify-center rounded-panel border border-dashed border-line bg-surface px-6 [&>p]:max-w-md">
          {`The 3D viewer needs a rig export (cameras + cam_se3_rig + rig_se3_target) or a single-camera laserline device. The current export is ${exportKindLabel(
            kind,
          )} — its remaining single-camera shapes will land in a follow-up.`}
        </Empty>
      </div>
    );
  }

  const numCameras = camerasArr.length;
  const numPoses = rigSe3Target.length;
  const hasLaserPlanes = (sceneData.laser_planes_rig?.length ?? 0) > 0;
  const cameraIndices = Array.from({ length: numCameras }, (_, i) => i);
  const outlineNote = [...outlineErrors].sort(([a], [b]) => a - b);
  const poseIndices = Array.from({ length: numPoses }, (_, i) => i);

  // Bound the picked indices to what the export actually has so an
  // older selection from a previous export doesn't render an out-of-
  // range readout.
  const safeCameraA = cameraA < numCameras ? cameraA : 0;
  const safeRefCamera = referenceCamera < numCameras ? referenceCamera : 0;
  const safePose = selectedPose < numPoses ? selectedPose : 0;

  const selectedCameraData = camerasArr[safeCameraA];
  const selectedCamSe3Rig = camSe3Rig[safeCameraA];
  const referenceCamSe3Rig = camSe3Rig[safeRefCamera];
  const targetPose = rigSe3Target[safePose];

  return (
    <div className="flex min-h-0 flex-1 flex-col gap-3">
      <ViewerToolbar label="Scene display">
        {numPoses > 0 && !laser.object && (
          <ToolbarGroup label="Target">
            <PoseStepper
              poseValues={poseIndices}
              selectedPose={safePose}
              onSelectPose={(next) => setSelectedPose(next, "A")}
            />
          </ToolbarGroup>
        )}
        {numCameras > 1 && (
          <ToolbarGroup label="Reference camera for the relative-pose readout" tip>
            <CameraPicker
              label="Reference camera"
              cameras={indexChoices(cameraIndices)}
              value={String(safeRefCamera)}
              onChange={(id) => setReferenceCamera(Number(id))}
            />
          </ToolbarGroup>
        )}
        <LayerToggles
          label="Layers"
          layers={[
            {
              label: "All poses",
              icon: <Layers />,
              checked: showAllPoses,
              onChange: setShowAllPoses,
            },
            hasLaserPlanes && {
              label: "Laser planes",
              icon: <ScanLine />,
              checked: showLaserPlanes,
              onChange: (show) =>
                setLaserPlanes((prev) => ({ ...prev, [picture]: show })),
            },
            laser.available &&
              !laser.object && {
                label: "Laser points",
                icon: <ChartScatter />,
                checked: laser.on,
                onChange: laser.setOn,
              },
          ]}
        />
        {laser.available && (
          <SnapButtons
            shown={laser.object}
            disabled={readOnly}
            onOpen={() => setOpeningSnap(true)}
            onClose={() => laser.showObject(null)}
          />
        )}
        {laser.drawn && (
          <LaserControls
            hasHeights={!laser.object}
            colorBy={laser.colorBy}
            onColorBy={laser.setColorBy}
            factor={laser.factor}
            onFactor={laser.setFactor}
            onFramePoints={() => laser.frame("points")}
            onFrameRig={() => laser.frame("rig")}
          />
        )}
      </ViewerToolbar>

      {openingSnap && run && (
        <SnapDialog
          run={run}
          cameras={snapCameras(runInfo, project, numCameras)}
          onClose={() => setOpeningSnap(false)}
          onSnap={(snap) => {
            setOpeningSnap(false);
            laser.showObject(snap);
          }}
        />
      )}

      {/* Side by side where there is room for both, else the panels under the
          scene. */}
      <div className="@container min-h-0 flex-1">
        <div
          className={`grid h-full grid-cols-1 grid-rows-[minmax(0,3fr)_minmax(0,2fr)] gap-3 overflow-hidden @2xl:grid-rows-1 ${
            picture === "withPoints"
              ? "@2xl:grid-cols-[minmax(0,1fr)_22rem]"
              : "@2xl:grid-cols-[minmax(0,1fr)_18rem]"
          }`}
        >
          <div
            ref={labelPortal}
            // Isolated: the labels' stacking order stays inside the scene, under a dialog.
            className="relative isolate overflow-hidden rounded-control border border-line"
          >
            <Scene
              data={sceneData}
              showAllPoses={showAllPoses}
              showLaserPlanes={hasLaserPlanes && showLaserPlanes}
              showTargets={!laser.object}
              cameraDimensions={cameraDimensions}
              labelPortal={labelPortal}
              onOutlineError={onOutlineError}
            >
              {laser.drawn && (
                <LaserPoints
                  positions={laser.drawn.positions}
                  colors={laser.drawn.colors}
                  marks={laser.drawn.marks}
                  selected={laser.selected}
                  onSelect={laser.select}
                  labelPortal={labelPortal}
                />
              )}
              <CameraMove to={laser.framing} />
            </Scene>
            {laser.drawn && (
              <LaserLegend
                lines={laser.drawn.snap.lines}
                scale={laser.drawn.scale}
                factor={laser.object ? 1 : laser.factor}
              />
            )}
            <div className="pointer-events-none absolute inset-x-0 bottom-0 flex items-center justify-between gap-3 whitespace-nowrap border-t border-line bg-raised/80 px-3 py-1.5 font-mono text-[10px] text-fg-muted backdrop-blur-sm">
              <span>
                cameras {numCameras} · poses {numPoses}
              </span>
              <span>
                cam {safeCameraA} · {laser.object ? "object" : `pose ${safePose}`} · ref{" "}
                {safeRefCamera}
              </span>
              {outlineNote.length > 0 && (
                <Tooltip
                  content={outlineNote.map(([cam, m]) => `cam ${cam}: ${m}`).join("\n")}
                >
                  <span className="pointer-events-auto text-defect">
                    {`cam ${outlineNote.map(([cam]) => cam).join(", ")}: outline without distortion`}
                  </span>
                </Tooltip>
              )}
              <span className="min-w-0 truncate">
                drag · scroll to zoom · click a frustum to select
              </span>
            </div>
          </div>

          <DensityProvider value="compact">
            <aside className="flex min-h-0 flex-col gap-2.5 overflow-y-auto text-[12px]">
              <LaserAside layer={laser} />
              <CameraIntrinsicsPanel
                cameraIndex={safeCameraA}
                camera={selectedCameraData}
              />
              <TargetExtrinsicsPanel
                cameraIndex={safeCameraA}
                poseIndex={safePose}
                camSe3Rig={selectedCamSe3Rig}
                rigSe3Target={targetPose}
              />
              <RelativePosePanel
                referenceCamera={safeRefCamera}
                selectedCamera={safeCameraA}
                referenceCamSe3Rig={referenceCamSe3Rig}
                selectedCamSe3Rig={selectedCamSe3Rig}
              />
            </aside>
          </DensityProvider>
        </div>
      </div>
    </div>
  );
}

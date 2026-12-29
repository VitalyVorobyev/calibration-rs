import { OrbitControls } from "@react-three/drei";
import { Canvas } from "@react-three/fiber";
import { FrameAxes, useSceneColors } from "@vitavision/three-react";
import { useMemo, type ReactNode, type RefObject } from "react";
import { showGizmos } from "../../lib/gizmoLayer";
import { useStore } from "../../store";
import type { AnyExport, Iso3Wire, LaserPlaneWire, CameraWire } from "../../store/types";
import type { TargetFeatureResidual } from "../../types";
import { CameraFrustum } from "./CameraFrustum";
import type { ImageSize } from "./cameraImageSizes";
import { FOV_DEG } from "./laser/framing";
import { laserFanPose } from "./laserFanPose";
import { LaserPlane } from "./LaserPlane";
import { LaserTargetCuts } from "./LaserTargetCuts";
import { sceneFit } from "./sceneScale";
import { TargetBoard } from "./TargetBoard";

interface SceneProps {
  data: AnyExport;
  showAllPoses: boolean;
  /** Render `laser_planes_rig` as bounded translucent quads. */
  showLaserPlanes: boolean;
  /** Whether the target boards and what the lasers draw on them show. */
  showTargets: boolean;
  /** Each camera's image size in pixels (`cameraImageSizes`): the border
   * its frustum outlines. A camera without one is drawn as its axes. */
  cameraDimensions: Map<number, ImageSize>;
  /** Where the active camera's DOM label goes (see `CameraFrustum`). */
  labelPortal: RefObject<HTMLElement | null>;
  /** Hears, per camera, why its outline leaves the distortion out. */
  onOutlineError?: ((camera: number, message: string | null) => void) | undefined;
  /** More to draw, in the rig frame. */
  children?: ReactNode;
}

// Stable fallbacks for the optional export arrays. `data.cam_se3_rig ?? []`
// would otherwise mint a fresh `[]` every render, changing the identity of
// the `useMemo` dependencies below on every render even when the export
// itself hasn't changed.
const EMPTY_ISO3: Iso3Wire[] = [];
const EMPTY_LASER_PLANES: LaserPlaneWire[] = [];
const EMPTY_CAMERAS: CameraWire[] = [];

/** R3F scene root. Renders rig origin + per-camera frustums + the
 * active pose's target board (or all poses as ghosts). Click events
 * on a frustum or board drive the workspace selection state. */
export function Scene({
  data,
  showAllPoses,
  showLaserPlanes,
  showTargets,
  cameraDimensions,
  labelPortal,
  onOutlineError,
  children,
}: SceneProps) {
  // Tokens via `@vitavision/three-react`; index.css aliases its token
  // names onto this app's palette.
  const colors = useSceneColors();
  const cameras = data.cameras ?? EMPTY_CAMERAS;
  const camSe3Rig = data.cam_se3_rig ?? EMPTY_ISO3;
  const rigSe3Target = data.rig_se3_target ?? EMPTY_ISO3;
  const laserPlanesRig = data.laser_planes_rig ?? EMPTY_LASER_PLANES;
  const cameraA = useStore((s) => s.cameraA);
  const selectedPose = useStore((s) => s.selectedPose);
  const setCamera = useStore((s) => s.setCamera);
  const setSelectedPose = useStore((s) => s.setSelectedPose);

  // Auto-fit: place the orbit camera so all frustums + the active
  // target board fit comfortably. Computed once per export — not on
  // every selection — so the user keeps their orbit pose while
  // navigating.
  const fit = useMemo(() => sceneFit(camSe3Rig, rigSe3Target), [camSe3Rig, rigSe3Target]);
  // Marker sizes follow the scene's extent, not a fixed length.
  const scale = fit.scale;

  // Pre-bucket residuals by pose for the target board. Avoids a linear
  // scan per board, especially when "show all poses" is on.
  const residualsByPose = useMemo(() => {
    const m = new Map<number, TargetFeatureResidual[]>();
    for (const r of data.diagnostics.per_feature_residuals.target) {
      const arr = m.get(r.view);
      if (arr) arr.push(r);
      else m.set(r.view, [r]);
    }
    return m;
  }, [data]);

  const visiblePoses: number[] = !showTargets
    ? []
    : showAllPoses
      ? rigSe3Target.map((_, i) => i)
      : [selectedPose].filter((i) => i >= 0 && i < rigSe3Target.length);
  const activePose =
    showTargets && selectedPose >= 0 && selectedPose < rigSe3Target.length
      ? rigSe3Target[selectedPose]
      : null;
  const activePoseResiduals =
    selectedPose >= 0 ? (residualsByPose.get(selectedPose) ?? []) : [];

  // Root each laser plane's fan at its owning camera (plane i belongs to
  // camera i); see `laserFanPose`.
  const laserFans = useMemo(
    () =>
      laserPlanesRig.map((plane, camera) => ({
        camera,
        ...laserFanPose(plane, camSe3Rig[camera]),
      })),
    [laserPlanesRig, camSe3Rig],
  );

  return (
    <Canvas
      orthographic={false}
      camera={{
        position: fit.cameraPos,
        fov: FOV_DEG,
        near: scale.near,
        far: scale.far,
      }}
      gl={{ antialias: true }}
      style={{ background: colors.background }}
      onCreated={showGizmos}
    >
      <ambientLight intensity={0.5} />
      <directionalLight position={[1, 2, 1]} intensity={0.4} />

      {/* Rig origin: X defect, Y normal, Z signal. */}
      <FrameAxes size={scale.axesSize} />

      {cameras
        .map((camera, id) => ({ camera, id }))
        .map(({ camera, id }) => {
          const pose = camSe3Rig[id];
          if (!pose) return null;
          return (
            <CameraFrustum
              key={`cam-${id}`}
              cameraIndex={id}
              camera={camera}
              camSe3Rig={pose}
              image={cameraDimensions.get(id) ?? null}
              farDepth={scale.frustumDepth}
              color={id === cameraA ? colors.signal : colors.muted}
              active={id === cameraA}
              onSelect={() => setCamera(id, "A")}
              label={`cam ${id}`}
              labelPortal={labelPortal}
              onOutlineError={onOutlineError}
            />
          );
        })}

      {showLaserPlanes &&
        laserFans.map((fan) => (
          <LaserPlane
            key={`laser-plane-${fan.camera}`}
            matrix={fan.matrix}
            reach={fan.reach}
            active={fan.camera === cameraA}
            onSelect={() => setCamera(fan.camera, "A")}
          />
        ))}

      {visiblePoses.map((poseIdx) => {
        const pose = rigSe3Target[poseIdx];
        if (!pose) return null;
        const residuals = residualsByPose.get(poseIdx) ?? [];
        return (
          <TargetBoard
            key={`board-${poseIdx}`}
            rigSe3Target={pose}
            residuals={residuals}
            color={poseIdx === selectedPose ? colors.signal : colors.muted}
            fillColor={colors.signal}
            ghost={showAllPoses && poseIdx !== selectedPose}
            onSelect={() => setSelectedPose(poseIdx, "A")}
          />
        );
      })}

      {activePose && laserPlanesRig.length > 0 && (
        <LaserTargetCuts
          rigSe3Target={activePose}
          residuals={activePoseResiduals}
          planesRig={laserPlanesRig}
        />
      )}

      {children}

      <OrbitControls
        target={fit.target}
        makeDefault
        enableDamping
        dampingFactor={0.08}
        minDistance={scale.minDistance}
        maxDistance={scale.maxDistance}
      />
    </Canvas>
  );
}

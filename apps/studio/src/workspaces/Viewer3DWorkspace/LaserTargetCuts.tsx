import { useMemo } from "react";
import { iso3FromWire } from "../../lib/se3";
import type { Iso3Wire, LaserPlaneWire } from "../../store/types";
import type { TargetFeatureResidual } from "../../types";
import { computeBoardBbox, laserCutOnTarget } from "./boardGeometry";

interface LaserTargetCutsProps {
  /** Active pose `rig_se3_target` (T_R_T). */
  rigSe3Target: Iso3Wire;
  /** Active-pose target residuals, used to clip cuts to the board bbox. */
  residuals: TargetFeatureResidual[];
  /** Laser planes in rig frame. */
  planesRig: LaserPlaneWire[];
}

const CUT_COLORS = ["#38bdf8", "#f97316", "#a3e635", "#f43f5e", "#c084fc", "#facc15"];

export function LaserTargetCuts({
  rigSe3Target,
  residuals,
  planesRig,
}: LaserTargetCutsProps) {
  const matrix = useMemo(() => iso3FromWire(rigSe3Target), [rigSe3Target]);
  const bbox = useMemo(() => computeBoardBbox(residuals), [residuals]);
  const cuts = useMemo(
    () =>
      planesRig.flatMap((plane, idx) => {
        const points = laserCutOnTarget(plane, rigSe3Target, bbox);
        return points === null ? [] : [{ idx, points }];
      }),
    [planesRig, rigSe3Target, bbox],
  );

  if (cuts.length === 0) return null;

  return (
    <group matrix={matrix} matrixAutoUpdate={false}>
      {cuts.map(({ idx, points }) => (
        <line key={`laser-cut-${idx}`}>
          <bufferGeometry>
            <bufferAttribute
              attach="attributes-position"
              args={[new Float32Array(points.flatMap(([x, y]) => [x, y, 0.0004])), 3]}
            />
          </bufferGeometry>
          <lineBasicMaterial
            color={CUT_COLORS[idx % CUT_COLORS.length]!}
            transparent
            opacity={0.95}
          />
        </line>
      ))}
    </group>
  );
}

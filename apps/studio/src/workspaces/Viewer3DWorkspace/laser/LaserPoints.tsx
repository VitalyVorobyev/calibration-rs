import { Html, Line } from "@react-three/drei";
import { useSceneColors } from "@vitavision/three-react";
import { useEffect, useMemo, useRef, type RefObject } from "react";
import type { Group, Material, Mesh } from "three";
import { CanvasTexture } from "three";
import { ColouredPoints } from "../../../components/ColouredPoints";
import { distanceText, type CrossingRow, type CrossingVerdict } from "./crossingModel";
import type { Vec3 } from "./snapModel";

/** The points are drawn after the scene, the markers after the points. */
const POINTS_ORDER = 5;
const MARKER_ORDER = 10;

/** A crossing as the scene marks it: its row and where its two lines are
 * drawn. */
export interface CrossingMark {
  row: CrossingRow;
  ends: [Vec3, Vec3];
}

interface LaserPointsProps {
  positions: Float32Array;
  /** One colour per point, linear. */
  colors: Float32Array;
  marks: readonly CrossingMark[];
  /** The key of the chosen crossing. */
  selected: string | null;
  onSelect: (key: string) => void;
  /** Where the chosen crossing's DOM label goes (see `CameraFrustum`). */
  labelPortal: RefObject<HTMLElement | null>;
}

/** The points of a snap in the rig frame with a marker at each crossing of
 * its lines. A marker keeps its size on the screen and joins the two lines;
 * the chosen one says how far apart they are. */
export function LaserPoints({
  positions,
  colors,
  marks,
  selected,
  onSelect,
  labelPortal,
}: LaserPointsProps) {
  const points = useRef<Group>(null);
  // The colours are a legend's, so they are shown as they are and not
  // through the canvas's tone curve; and over the laser planes and the
  // target, which the points lie in. After the cloud's own effects.
  useEffect(() => {
    points.current?.traverse((object) => {
      const material = (object as Mesh).material as Material | undefined;
      if (!material) return;
      object.renderOrder = POINTS_ORDER;
      material.toneMapped = false;
      material.depthTest = false;
      material.needsUpdate = true;
    });
  }, []);
  return (
    <>
      <group ref={points}>
        {/* Barely transparent: drawn with the planes, and so over them. */}
        <ColouredPoints positions={positions} colors={colors} size={3} opacity={0.99} />
      </group>
      {marks.map((mark) => (
        <Marker
          key={mark.row.key}
          mark={mark}
          selected={mark.row.key === selected}
          onSelect={() => onSelect(mark.row.key)}
          labelPortal={labelPortal}
        />
      ))}
    </>
  );
}

/** A marker's height, as a share of the view's at a distance of 1. */
const MARKER_SIZE = 0.022;

function Marker({
  mark: { row, ends },
  selected,
  onSelect,
  labelPortal,
}: {
  mark: CrossingMark;
  selected: boolean;
  onSelect: () => void;
  labelPortal: RefObject<HTMLElement | null>;
}) {
  const colors = useSceneColors();
  const tone: Record<CrossingVerdict, string> = {
    not_judged: colors.muted,
    no_limit: colors.fg,
    within: colors.normal,
    warning: colors.warn,
    failure: colors.defect,
  };
  const color = selected ? colors.signal : row.verdict ? tone[row.verdict] : colors.fg;
  const crossed = row.verdict === "failure" || row.verdict === "warning";
  const texture = useMemo(() => markerTexture(crossed), [crossed]);
  const size = MARKER_SIZE * (selected ? 1.5 : 1);
  const middle: Vec3 = [0, 1, 2].map(
    (axis) => (ends[0][axis]! + ends[1][axis]!) / 2,
  ) as Vec3;
  return (
    <group>
      <sprite
        position={middle}
        scale={[size, size, 1]}
        renderOrder={selected ? MARKER_ORDER + 1 : MARKER_ORDER}
        onClick={(e) => {
          e.stopPropagation();
          onSelect();
        }}
        onPointerOver={() => {
          document.body.style.cursor = "pointer";
        }}
        onPointerOut={() => {
          document.body.style.cursor = "";
        }}
      >
        <spriteMaterial
          map={texture}
          color={color}
          sizeAttenuation={false}
          depthTest={false}
          toneMapped={false}
          transparent
        />
      </sprite>
      <Line
        points={ends}
        color={color}
        lineWidth={selected ? 2.5 : 1}
        depthTest={false}
        toneMapped={false}
        transparent
        renderOrder={MARKER_ORDER}
      />
      {selected && (
        <Html
          position={middle}
          center
          portal={labelPortal as RefObject<HTMLElement>}
          style={{ pointerEvents: "none", marginTop: "-2.25rem" }}
        >
          <span className="whitespace-nowrap rounded border border-signal/70 bg-raised/90 px-1.5 py-0.5 font-mono text-xs text-signal shadow-sm">
            {`cam ${row.crossing.cameras.join(" – cam ")}: ${distanceText(row.crossing)} µm`}
          </span>
        </Html>
      )}
    </group>
  );
}

const TEXTURE_PX = 64;
const textures = new Map<boolean, CanvasTexture>();

/** A ring to be tinted, with a cross in it for a crossing over a limit. */
function markerTexture(crossed: boolean): CanvasTexture {
  let texture = textures.get(crossed);
  if (texture) return texture;
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = TEXTURE_PX;
  const g = canvas.getContext("2d");
  if (g) {
    g.strokeStyle = "white";
    g.lineWidth = 7;
    g.beginPath();
    g.arc(TEXTURE_PX / 2, TEXTURE_PX / 2, TEXTURE_PX / 2 - 5, 0, 2 * Math.PI);
    if (crossed) {
      const [a, b] = [TEXTURE_PX * 0.33, TEXTURE_PX * 0.67];
      g.moveTo(a, a);
      g.lineTo(b, b);
      g.moveTo(a, b);
      g.lineTo(b, a);
    }
    g.stroke();
  }
  texture = new CanvasTexture(canvas);
  textures.set(crossed, texture);
  return texture;
}

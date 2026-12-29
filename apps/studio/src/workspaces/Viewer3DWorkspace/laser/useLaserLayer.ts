import { normalizeColor } from "@vitavision/three";
import { seriesColour } from "@vitavision/charts";
import { useSceneColors } from "@vitavision/three-react";
import { useCallback, useMemo, useState } from "react";
import { isDemo } from "../../../api";
import type { StudioError } from "../../../api";
import type { RunRef } from "../../../api/generated/types";
import { useQuery } from "../../../session/query";
import type { AnyExport, ExportKind, Iso3Wire } from "../../../store/types";
import { crossingRows, type CrossingRow } from "./crossingModel";
import { extent, frameCrossing, framePoints, type Framing } from "./framing";
import type { CrossingMark } from "./LaserPoints";
import {
  cameraColors,
  crossingEnds,
  drawnPositions,
  heightColors,
  heightScale,
  loadCalibrationSnap,
  targetNormal,
  type ColorBy,
  type Factor,
  type HeightScale,
  type Snap,
  type Vec3,
} from "./snapModel";
import { sceneFit } from "../sceneScale";
import { useSceneAddress } from "./useSceneAddress";

/** The workflows whose runs `laser_snap` measures. */
const LASER_RIGS: readonly ExportKind[] = [
  "rig_laserline_device",
  "rig_handeye_laserline",
];

const EMPTY_ISO3: Iso3Wire[] = [];

/** `var(--series-1)` as three parses it, in the theme in force. */
function seriesCss(camera: number): string {
  const name = /--[\w-]+/.exec(seriesColour(camera))?.[0] ?? "";
  const style = getComputedStyle(document.documentElement);
  return normalizeColor(style.getPropertyValue(name).trim());
}

/** What the view can be put to. */
export type Framed = "points" | "crossing" | "rig";

/** What the scene draws of a snap. */
export interface DrawnSnap {
  snap: Snap;
  positions: Float32Array;
  colors: Float32Array;
  /** `null` when the colours are the cameras'. */
  scale: HeightScale | null;
  rows: CrossingRow[];
  marks: CrossingMark[];
}

export interface LaserLayer {
  /** Whether this run has laser points to show at all. */
  available: boolean;
  /** The layer is on (an object is shown whether it is or not). */
  on: boolean;
  setOn: (on: boolean) => void;
  drawn: DrawnSnap | null;
  loading: boolean;
  error: StudioError | null;
  retry: () => void;
  /** An object is shown instead of the calibration. */
  object: boolean;
  /** Show an object measured from its laser images; `null` closes it. */
  showObject: (snap: Snap | null) => void;
  colorBy: ColorBy;
  setColorBy: (by: ColorBy) => void;
  factor: Factor;
  setFactor: (factor: Factor) => void;
  selected: string | null;
  select: (key: string) => void;
  frame: (what: Framed) => void;
  framing: Framing | null;
}

/** The laser points of the scene: of view `view` of the shown run, or of an
 * object opened over it, with how they are drawn and what is framed. */
export function useLaserLayer(
  run: RunRef | null,
  kind: ExportKind | null,
  data: AnyExport | null,
  view: number,
): LaserLayer {
  const camSe3Rig = data?.cam_se3_rig ?? EMPTY_ISO3;
  const rigSe3Target = data?.rig_se3_target ?? EMPTY_ISO3;
  const { laser, setLaser } = useSceneAddress(rigSe3Target.length);
  const available =
    run !== null && kind !== null && LASER_RIGS.includes(kind) && !isDemo();

  const [colorBy, setColorBy] = useState<ColorBy>("height");
  const [factor, setFactor] = useState<Factor>(1);
  const [selected, setSelected] = useState<string | null>(null);
  // What was framed last, by a key that a new request changes. The layer
  // frames its points when it is turned on, by a link too: they are a few
  // centimetres of the rig.
  const [framed, setFramed] = useState<{ what: Framed; n: number }>({
    what: "points",
    n: 0,
  });
  // An object belongs to the run that measured it: another run closes it.
  const runKey = run ? `${run.dir}\n${run.id}` : null;
  const [opened, setOpened] = useState<{ run: string | null; snap: Snap } | null>(null);
  const object = opened !== null && opened.run === runKey ? opened.snap : null;

  const on = available && laser;
  const wanted = on && object === null;
  const query = useQuery(
    "laser_snap",
    { run, view },
    () => loadCalibrationSnap(run!, view),
    wanted,
  );
  const snap = object ?? (wanted ? (query.data ?? null) : null);

  const normals = useMemo(() => {
    const target = rigSe3Target[view];
    return new Map<number, Vec3>(
      target ? camSe3Rig.map((pose, camera) => [camera, targetNormal(target, pose)]) : [],
    );
  }, [camSe3Rig, rigSe3Target, view]);

  // The series' colours are the theme's.
  const theme = useSceneColors();
  const drawn = useMemo((): DrawnSnap | null => {
    if (!snap) return null;
    const { target } = snap;
    const by = target ? factor : 1;
    const scale = target && colorBy === "height" ? heightScale(target.heights) : null;
    const rows = crossingRows(snap.crossings, target?.limits ?? null);
    return {
      snap,
      positions: drawnPositions(snap, normals, by),
      colors:
        target && scale
          ? heightColors(target.heights, scale)
          : cameraColors(snap, seriesCss),
      scale,
      rows,
      marks: rows.map((row) => ({
        row,
        ends: crossingEnds(snap, row.crossing, normals, by),
      })),
    };
    // oxlint-disable-next-line react-hooks/exhaustive-deps
  }, [snap, normals, factor, colorBy, theme]);

  const framing = useMemo((): Framing | null => {
    if (framed.what === "rig") {
      const { cameraPos: eye, target } = sceneFit(camSe3Rig, rigSe3Target);
      return { key: `${framed.n} rig`, eye, target };
    }
    if (!drawn) return null;
    const mark = drawn.marks.find((m) => m.row.key === selected);
    if (framed.what === "crossing" && mark) {
      // Its place in another view is another thing to look at.
      const key = `${framed.n} ${object ? "object" : view}`;
      const { radius } = extent(drawn.snap.positions);
      return frameCrossing(key, mark.ends, mark.row.crossing.normal, radius);
    }
    // The side the rig sees the points from.
    const first = drawn.snap.lines.find((line) => line.points > 0)?.camera ?? 0;
    const normal = drawn.snap.crossings[0]?.normal ?? normals.get(first) ?? [0, 0, -1];
    return framePoints(drawn.snap, `${framed.n} points`, normal);
  }, [drawn, framed, selected, object, view, normals, camSe3Rig, rigSe3Target]);

  const request = useCallback(
    (what: Framed) => setFramed((last) => ({ what, n: last.n + 1 })),
    [],
  );
  const select = useCallback(
    (key: string) => {
      setSelected(key);
      request("crossing");
    },
    [request],
  );
  const showObject = (next: Snap | null) => {
    setOpened(next && { run: runKey, snap: next });
    setSelected(null);
    request(next || laser ? "points" : "rig");
  };

  return {
    available,
    on,
    setOn: (next: boolean) => {
      setLaser(next);
      request(next ? "points" : "rig");
    },
    drawn,
    loading: wanted && query.loading,
    error: wanted ? query.error : null,
    retry: query.refetch,
    object: object !== null,
    showObject,
    colorBy,
    setColorBy,
    factor,
    setFactor,
    selected,
    select,
    frame: request,
    framing,
  };
}

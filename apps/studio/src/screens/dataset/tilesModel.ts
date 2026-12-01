/** Tiled captures: one image file that holds several cameras' images side
 * by side or stacked. In the manifest such a capture is several cameras
 * that read the same files (`images`, and `laser_images` when given) and
 * differ by `roi_xywh`. These rules split a camera into equal tiles, find
 * the cameras that are tiles of one image, and undo a split. Pure. */
import type { CameraSource, ImagePattern, ProjectViews } from "../../api/generated/types";
import { joinPath } from "../../lib/paths";
import { nextIdAfter } from "./camerasModel";

/** `horizontal`: tiles side by side, left to right (the image's width is
 * divided); `vertical`: stacked, top to bottom (its height is). */
export type TileDirection = "horizontal" | "vertical";

/** An image's size in pixels. */
export interface PixelSize {
  width: number;
  height: number;
}

/** `[x, y, width, height]` in the source image's pixels, as `roi_xywh`. */
export type Roi = [number, number, number, number];

/** The most tiles a split offers. */
export const MAX_TILES = 16;

/** The most tiles `size` splits into along `direction`: `MAX_TILES`, or
 * fewer when the image has fewer pixels across (no tile is empty). */
export function maxTiles(size: PixelSize, direction: TileDirection): number {
  const across = direction === "horizontal" ? size.width : size.height;
  return Math.max(1, Math.min(MAX_TILES, across));
}

/** The `n` tiles of an image of `size` along `direction`, in order. Each is
 * `⌊extent / n⌋` pixels across, the first `extent mod n` one pixel more, so
 * the tiles cover the image exactly, without a gap or an overlap. `n` is an
 * integer in `[1, maxTiles]`. */
export function tileRois(size: PixelSize, n: number, direction: TileDirection): Roi[] {
  const extent = direction === "horizontal" ? size.width : size.height;
  if (!Number.isInteger(n) || n < 1 || n > extent) {
    throw new RangeError(`cannot split ${extent} px into ${n} tiles`);
  }
  const base = Math.floor(extent / n);
  const extra = extent % n;
  const rois: Roi[] = [];
  let at = 0;
  for (let k = 0; k < n; k++) {
    const len = base + (k < extra ? 1 : 0);
    rois.push(
      direction === "horizontal" ? [at, 0, len, size.height] : [0, at, size.width, len],
    );
    at += len;
  }
  return rois;
}

/** `candidate`, or the next id after it (`nextIdAfter`) when it is taken. */
function freeId(candidate: string, taken: ReadonlySet<string>): string {
  return taken.has(candidate) ? nextIdAfter(candidate, taken) : candidate;
}

/** `source` split into `n` cameras, one a tile of its image of `size` along
 * `direction`: tile `k` is `<stem>_<k>` with the `k`-th tile as its
 * `roi_xywh`, every other field (`images`, `laser_images`) the source's.
 * `n = 1` is one camera `<stem>` without a region (a split undone). An id
 * in `taken` (the other cameras') is stepped past with `nextIdAfter`, so the
 * ids stay unique. */
export function tileCameras(
  source: CameraSource,
  size: PixelSize,
  n: number,
  direction: TileDirection,
  taken: ReadonlySet<string>,
  stem: string = source.id,
): CameraSource[] {
  const { roi_xywh: _drop, ...rest } = source;
  if (n === 1) return [{ ...rest, id: freeId(stem, taken) }];
  const used = new Set(taken);
  return tileRois(size, n, direction).map((roi, k) => {
    const id = freeId(`${stem}_${k}`, used);
    used.add(id);
    return { ...rest, id, roi_xywh: roi };
  });
}

/** The cameras that are tiles of one image. */
export interface TileGroup {
  /** Their places in the manifest's `cameras`, in order. */
  indices: number[];
  /** The id a split names its tiles after: the first camera's id, without
   * its `_0` when the group has more than one camera. */
  stem: string;
  /** How its regions are laid out: tiles side by side share `y` and the
   * height, stacked ones `x` and the width. `null` for one camera, and for
   * regions that are neither (edited by hand). */
  direction: TileDirection | null;
}

function samePattern(
  a: ImagePattern | null | undefined,
  b: ImagePattern | null | undefined,
) {
  if (a == null || b == null) return a == null && b == null;
  if (a.kind === "glob" && b.kind === "glob") return a.pattern === b.pattern;
  if (a.kind === "list" && b.kind === "list") {
    return a.paths.length === b.paths.length && a.paths.every((p, i) => p === b.paths[i]);
  }
  return false;
}

/** Whether two cameras read the same image files. */
function sameFiles(a: CameraSource, b: CameraSource): boolean {
  return samePattern(a.images, b.images) && samePattern(a.laser_images, b.laser_images);
}

function layoutOf(cameras: CameraSource[]): TileDirection | null {
  if (cameras.length < 2) return null;
  const rois = cameras.map((c) => c.roi_xywh);
  if (rois.some((r) => r == null)) return null;
  const [first, ...others] = rois as Roi[];
  if (others.every((r) => r[1] === first![1] && r[3] === first![3])) return "horizontal";
  if (others.every((r) => r[0] === first![0] && r[2] === first![2])) return "vertical";
  return null;
}

/** The manifest's cameras grouped by the files they read, each group in
 * the order of its first camera. A camera of its own is a group of one. */
export function tileGroups(cameras: readonly CameraSource[]): TileGroup[] {
  const groups: number[][] = [];
  cameras.forEach((camera, i) => {
    const group = groups.find((g) => sameFiles(cameras[g[0]!]!, camera));
    if (group) group.push(i);
    else groups.push([i]);
  });
  return groups.map((indices) => {
    const members = indices.map((i) => cameras[i]!);
    const first = members[0]!.id;
    const stem = members.length > 1 && first.endsWith("_0") ? first.slice(0, -2) : first;
    return { indices, stem, direction: layoutOf(members) };
  });
}

/** The group camera `index` belongs to. */
export function groupOf(cameras: readonly CameraSource[], index: number): TileGroup {
  const group = tileGroups(cameras).find((g) => g.indices.includes(index));
  if (!group) throw new RangeError(`no camera ${index}`);
  return group;
}

/** `cameras` with the group of camera `index` split again into `n` tiles of
 * an image of `size` along `direction` (`tileCameras` of its first camera,
 * named after the group's stem), in the place of its first camera; the other
 * cameras are kept as they are. */
export function splitCameras(
  cameras: readonly CameraSource[],
  index: number,
  size: PixelSize,
  n: number,
  direction: TileDirection,
): CameraSource[] {
  const group = groupOf(cameras, index);
  const first = group.indices[0]!;
  const others = cameras.filter((_, i) => !group.indices.includes(i));
  const taken = new Set(others.map((c) => c.id));
  const tiles = tileCameras(cameras[first]!, size, n, direction, taken, group.stem);
  const after = cameras.filter((_, i) => i > first && !group.indices.includes(i));
  return [...cameras.slice(0, first), ...tiles, ...after];
}

/** The first image of any of the cameras `ids` in `views` (they read the
 * same files), as a path under `dataRoot`; `null` when none has one yet. */
export function firstImage(
  views: ProjectViews | null,
  ids: readonly string[],
  dataRoot: string,
): string | null {
  if (!views) return null;
  for (const id of ids) {
    const camera = views.cameras.indexOf(id);
    if (camera < 0) continue;
    const rel = views.views.find((v) => v.images[camera] != null)?.images[camera];
    if (rel != null) return joinPath(dataRoot, rel);
  }
  return null;
}

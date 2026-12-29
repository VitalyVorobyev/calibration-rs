/** Which laser image of a folder belongs to which camera: by the names the
 * run's dataset gives its laser images, else by the cameras' ids. What
 * neither tells stays unassigned. */
import type { CameraSource } from "../../../api/generated/types";

export type SnapCamera = Pick<CameraSource, "id" | "laser_images" | "roi_xywh">;

/** One image per camera taken together. */
export interface SnapSet {
  /** What its file names share apart from the camera (`003`). */
  name: string;
  /** The file of each camera; `null` where the folder has none. */
  files: (string | null)[];
}

const IMAGE = /\.(png|jpe?g|bmp|tiff?|webp|pgm)$/i;

export function isImage(name: string): boolean {
  return IMAGE.test(name);
}

const escape = (text: string) => text.replace(/[\\^$.*+?()[\]{}|]/g, "\\$&");

/** One segment of a glob pattern as the source of a regular expression that
 * captures its wildcards. */
function segment(pattern: string): string {
  return pattern
    .split(/(\*+|\?+|\[[^\]]*\])/)
    .map((part) => {
      if (part.startsWith("*")) return "([^/]*)";
      if (part.startsWith("?")) return `([^/]{${part.length}})`;
      if (/^\[.*\]$/.test(part)) return `(${part.replace("[!", "[^")})`;
      return escape(part);
    })
    .join("");
}

/** What the wildcards of the last `depth` segments of `pattern` stand for in
 * `path`; `null` when it does not match. */
function captured(pattern: string, path: string, depth: number): string | null {
  const tail = pattern.split("/").slice(-depth).map(segment).join("/");
  const match = new RegExp(`(?:^|/)${tail}$`).exec(path);
  return match && match.slice(1).filter(Boolean).join(" ");
}

/** The images of `folder` (`paths`, relative to it) as sets: the fullest
 * first, of as full ones those named for the laser (a folder may hold the
 * cameras' other images too), and then by name. A file that several cameras claim is left out,
 * unless each of them is a region of it. */
export function snapSets(
  cameras: readonly SnapCamera[],
  folder: string,
  paths: readonly string[],
): SnapSet[] {
  const images = paths.filter(isImage);
  const globs = cameras.map((c) =>
    c.laser_images?.kind === "glob" ? c.laser_images.pattern.replace(/^\.\//, "") : null,
  );
  const deepest = Math.max(0, ...globs.map((g) => g?.split("/").length ?? 0));
  for (let depth = deepest; depth > 0; depth--) {
    const sets = collect(cameras, images, (camera, path) => {
      const glob = globs[camera];
      return glob ? captured(glob, `${folder}/${path}`, depth) : null;
    });
    if (sets.length > 0) return sets;
  }
  const byId = collect(cameras, images, (camera, path) =>
    withoutId(cameras[camera]!.id, path),
  );
  if (byId.length > 0) return byId;
  // One sensor that sees every camera: each image is a snap.
  return cameras.length > 0 && cameras.every((c) => c.roi_xywh != null)
    ? collect(cameras, images, (_camera, path) => path)
    : [];
}

/** `path` without the camera's id, which must stand on its own in it. */
function withoutId(id: string, path: string): string | null {
  const whole = new RegExp(`(^|[^a-z0-9])${escape(id)}(?![a-z0-9])`, "i");
  if (!whole.test(path)) return null;
  const rest = path.replace(IMAGE, "").replace(whole, "$1");
  return rest.replace(/^[^a-z0-9]+|[^a-z0-9]+$/gi, "");
}

function collect(
  cameras: readonly SnapCamera[],
  images: readonly string[],
  nameOf: (camera: number, path: string) => string | null,
): SnapSet[] {
  const sets = new Map<string, SnapSet>();
  for (const path of images) {
    const claims = cameras.flatMap((camera, i) => {
      const name = nameOf(i, path);
      return name === null ? [] : [{ i, name, region: camera.roi_xywh != null }];
    });
    if (claims.length > 1 && !claims.every((claim) => claim.region)) continue;
    for (const { i, name } of claims) {
      let set = sets.get(name);
      if (!set) sets.set(name, (set = { name, files: cameras.map(() => null) }));
      set.files[i] ??= path;
    }
  }
  const count = (set: SnapSet) => set.files.filter((f) => f !== null).length;
  const other = (set: SnapSet) => (/laser/i.test(set.name) ? 0 : 1);
  return [...sets.values()].sort(
    (a, b) =>
      count(b) - count(a) ||
      other(a) - other(b) ||
      a.name.localeCompare(b.name, "en", { numeric: true, sensitivity: "base" }),
  );
}

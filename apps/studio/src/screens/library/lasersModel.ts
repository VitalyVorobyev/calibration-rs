/** A laser project drafted from a rig hand-eye run, as the dialog edits it:
 * each camera's laser images and its laser's apex, and whether the lines may
 * be arcs. Pure rules; the control is `LasersDialog`. */
import type {
  ImagePattern,
  LaserProjectDraft,
  ProjectSpec,
  ProjectViews,
} from "../../api/generated/types";
import { relativePath } from "../../lib/paths";
import { inlineManifest } from "../../project/projectModel";

/** An apex as typed: x, y and z in millimetres. */
export type ApexText = readonly [string, string, string];

export interface LasersForm {
  dir: string;
  /** Each camera's laser images; `null` for none. */
  images: (ImagePattern | null)[];
  apexes: ApexText[];
  /** The lines may be arcs: one bend fitted per laser. */
  bend: boolean;
  /** Also what the arcs leave over, four more numbers per laser; only beside
   * the bend. */
  shape: boolean;
}

export const AXES = ["x", "y", "z"] as const;
const NO_APEX: ApexText = ["", "", ""];

export function lasersForm(draft: LaserProjectDraft): LasersForm {
  const cameras = inlineManifest(draft.spec)?.cameras ?? [];
  return {
    dir: draft.dir,
    images: cameras.map((c) => c.laser_images ?? null),
    apexes: cameras.map(() => NO_APEX),
    bend: true,
    shape: true,
  };
}

/** `list` with `value` at `index`. */
export const withItem = <T>(list: readonly T[], index: number, value: T): T[] =>
  list.map((item, i) => (i === index ? value : item));

/** A pattern typed for a camera's laser images; an empty one is none. */
export const typedPattern = (text: string): ImagePattern | null =>
  text.trim() === "" ? null : { kind: "glob", pattern: text };

/** The numbers of an apex; `null` while one is missing or is no number. */
function apexMm(apex: ApexText): [number, number, number] | null {
  const [x, y, z] = apex.map((t) => (t.trim() === "" ? NaN : Number(t))) as [
    number,
    number,
    number,
  ];
  return [x, y, z].every(Number.isFinite) ? [x, y, z] : null;
}

/** Whether a field of an apex holds something that is no number (a decimal
 * comma, say). */
export const isNotNumber = (text: string): boolean =>
  text.trim() !== "" && !Number.isFinite(Number(text));

const isBlank = (apex: ApexText) => apex.every((t) => t.trim() === "");

/** Whether `text` in a clipboard is more than one value: a row or a table. */
export const isApexTable = (text: string): boolean =>
  text.trim().split(/[\s,;]+/).length > 1;

/** A pasted table of apexes, one row per camera of `x y z` in millimetres,
 * separated by tabs, spaces, commas or semicolons (so never with a decimal
 * comma). A row may start with its
 * camera's id; then every row must, and they may be in any order. */
export function parseApexTable(
  text: string,
  cameras: readonly string[],
): { value: ApexText[] } | { problem: string } {
  const rows = text
    .split(/\r?\n/)
    .map((line) => line.split(/[\s,;]+/).filter((t) => t !== ""))
    .filter((row) => row.length > 0);
  if (rows.length !== cameras.length) {
    return {
      problem: `The pasted table has ${count(rows.length, "row")} for ${count(cameras.length, "camera")}.`,
    };
  }
  const named = rows.every((row) => row.length === 4 && cameras.includes(row[0]!));
  const value: ApexText[] = cameras.map(() => NO_APEX);
  for (const [i, row] of rows.entries()) {
    const numbers = named ? row.slice(1) : row;
    const camera = named ? cameras.indexOf(row[0]!) : i;
    const apex = numbers as unknown as ApexText;
    if (numbers.length !== 3 || apexMm(apex) === null) {
      return {
        problem: `Row ${i + 1} of the pasted table is not x, y, z in numbers with a decimal point: “${row.join(" ")}”.`,
      };
    }
    if (!isBlank(value[camera]!)) {
      return { problem: `The pasted table names ${cameras[camera]} twice.` };
    }
    value[camera] = apex;
  }
  return { value };
}

/** Whether the calibration needs each laser's apex: for the bend, and for a
 * line that scatters under the target's cover. */
export const needsApexes = (draft: LaserProjectDraft, form: LasersForm): boolean =>
  form.bend || draft.laser_scatter === "pattern";

/** The project the form describes: the draft with its edits. */
export function lasersSpec(draft: LaserProjectDraft, form: LasersForm): ProjectSpec {
  const manifest = inlineManifest(draft.spec);
  if (manifest === null) return draft.spec;
  const cameras = manifest.cameras.map((camera, i) => {
    const { laser_images: _drafted, ...rest } = camera;
    const images = form.images[i] ?? null;
    return images === null ? rest : { ...rest, laser_images: images };
  });
  const config: Record<string, unknown> = { ...draft.spec.config };
  if (!form.bend || !form.shape) {
    const { estimate_shape: _shape, ...optimize } = (config["optimize"] ?? {}) as Record<
      string,
      unknown
    >;
    config["optimize"] = optimize;
  }
  if (!form.bend) {
    // The two go together: without a bend that loss takes the ends of an
    // arc for wrong points.
    const {
      estimate_bend: _bend,
      laser_loss: _loss,
      ...optimize
    } = (config["optimize"] ?? {}) as Record<string, unknown>;
    config["optimize"] = optimize;
  }
  const apexes = form.apexes.map(apexMm);
  if (apexes.length > 0 && apexes.every((a) => a !== null)) {
    config["laser_apexes_cam"] = apexes.map((a) => a.map((mm) => mm / 1000));
  }
  return {
    ...draft.spec,
    config,
    dataset: {
      root: relativePath(form.dir, draft.data_root),
      manifest: { ...manifest, cameras },
    },
  };
}

/** `spec` as `project_views` reads it in the data folder itself, before the
 * project's own folder exists. */
export const inDataFolder = (spec: ProjectSpec): ProjectSpec => ({
  ...spec,
  dataset: { ...spec.dataset, root: "." },
});

/** What a camera's laser images are to its target images. */
export interface LaserCount {
  target: number;
  /** The laser frames that pair with a view; `null` when not known. */
  paired: number | null;
  unpaired: number;
}

/** The count of camera `index`: of the library's pairing `views` when there
 * is one, else of the draft's own listing while its images are the draft's. */
export function laserCount(
  draft: LaserProjectDraft,
  form: LasersForm,
  views: ProjectViews | null,
  index: number,
): LaserCount {
  const camera = draft.cameras[index];
  const target = camera?.target_frames ?? 0;
  if (form.images[index] == null) return { target, paired: 0, unpaired: 0 };
  if (views?.laser_frames) {
    return {
      target,
      paired: views.views.filter((v) => v.laser_frames?.[index] != null).length,
      unpaired: views.laser_frames.unpaired.filter((f) => f.camera === index).length,
    };
  }
  const drafted = inlineManifest(draft.spec)?.cameras[index]?.laser_images ?? null;
  const same = drafted === form.images[index];
  return { target, paired: same ? (camera?.laser_frames ?? 0) : null, unpaired: 0 };
}

/** "20 of 20", "18 of 20, 2 unpaired", "none found". */
export function countText({ target, paired, unpaired }: LaserCount): string {
  if (paired === null) return "…";
  if (paired === 0 && unpaired === 0) return "none found";
  return `${paired} of ${target}${unpaired > 0 ? `, ${unpaired} unpaired` : ""}`;
}

/** What the form still lacks before a project can be made of it, in words;
 * `null` when nothing. */
export function missing(
  draft: LaserProjectDraft,
  form: LasersForm,
  counts: readonly LaserCount[],
): string | null {
  const id = (i: number) => draft.cameras[i]?.id ?? `camera ${i}`;
  const names = (test: (i: number) => boolean) =>
    draft.cameras
      .map((_, i) => i)
      .filter(test)
      .map(id)
      .join(", ");
  const parts: string[] = [];
  if (form.dir.trim() === "") parts.push("a folder");
  const images = names((i) => counts[i]?.paired === 0);
  if (images) parts.push(`laser images of ${images}`);
  const required = needsApexes(draft, form) || form.apexes.some((a) => !isBlank(a));
  const apexes = names((i) => apexMm(form.apexes[i] ?? NO_APEX) === null);
  if (required && apexes) parts.push(`x, y, z of the laser apex of ${apexes}`);
  return parts.length === 0 ? null : `Missing: ${parts.join("; ")}.`;
}

const count = (n: number, noun: string) => `${n} ${noun}${n === 1 ? "" : "s"}`;

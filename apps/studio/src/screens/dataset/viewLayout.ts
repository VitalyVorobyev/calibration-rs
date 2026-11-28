/** How the Dataset screen lays its images out: the pure rules (a single
 * camera is a wrapping grid, several are the matrix; the matrix's cell
 * height follows its width at the image aspect; the thumbnail size to ask
 * for) and what is remembered per project (the cell width, the settings
 * panel's width). A per-viewer convenience kept in the browser's storage: a
 * storage that throws just forgets. */
import { create } from "zustand";

/** Thumbnails are shown 4:3 (cropped to fill, as the matrix always did). */
export const CELL_ASPECT = 3 / 4;
export const MIN_CELL = 64;
export const MAX_CELL = 320;
export const DEFAULT_CELL = 112;
export const MIN_PANEL = 288;
export const MAX_PANEL = 560;
export const DEFAULT_PANEL = 368;

export const clamp = (v: number, lo: number, hi: number) =>
  Math.min(hi, Math.max(lo, Math.round(v)));

/** A cell's height for width `w`. */
export const cellHeight = (w: number) => Math.round(w * CELL_ASPECT);

/** The thumbnail resource size (longest side, px) that stays sharp at a
 * cell `w` px wide on a screen of twice the density. */
export function thumbSize(w: number): 160 | 320 | 640 {
  return w <= 80 ? 160 : w <= 160 ? 320 : 640;
}

/** One camera is a grid of its images; any more are a camera × view matrix. */
export type ViewsLayout = "grid" | "matrix";
export const viewsLayout = (cameras: number): ViewsLayout =>
  cameras <= 1 ? "grid" : "matrix";

/** How many columns a grid row of `width` px holds at cell width `cell`
 * with `gap` px between (at least one). */
export function gridColumns(width: number, cell: number, gap: number): number {
  return Math.max(1, Math.floor((width + gap) / (cell + gap)));
}

interface Prefs {
  /** The shared width of a camera's column / a grid's thumbnail, px. */
  cell: number;
}

const KEY = (dir: string) => `calib-dataset-views:${dir}`;
const PANEL_KEY = "calib-dataset-panel";

function read<T>(key: string, parse: (raw: unknown) => T | null): T | null {
  try {
    const raw = localStorage.getItem(key);
    return raw === null ? null : parse(JSON.parse(raw));
  } catch {
    return null;
  }
}

function write(key: string, value: unknown): void {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch {
    // Not remembered; the choice holds for this session.
  }
}

export function readCell(dir: string): number {
  const prefs = read<Prefs>(KEY(dir), (r) =>
    typeof r === "object" && r !== null && typeof (r as Prefs).cell === "number"
      ? { cell: clamp((r as Prefs).cell, MIN_CELL, MAX_CELL) }
      : null,
  );
  return prefs?.cell ?? DEFAULT_CELL;
}

export function writeCell(dir: string, cell: number): void {
  write(KEY(dir), { cell } satisfies Prefs);
}

export function readPanel(): number {
  const w = read<number>(PANEL_KEY, (r) => (typeof r === "number" ? r : null));
  return w === null ? DEFAULT_PANEL : clamp(w, MIN_PANEL, MAX_PANEL);
}

export const useDatasetLayout = create<{
  /** The project the values belong to. */
  dir: string | null;
  cell: number;
  panel: number;
  open: (dir: string) => void;
  setCell: (cell: number) => void;
  setPanel: (panel: number) => void;
}>()((set, get) => ({
  dir: null,
  cell: DEFAULT_CELL,
  panel: readPanel(),
  open: (dir) => {
    if (get().dir !== dir) set({ dir, cell: readCell(dir) });
  },
  setCell: (cell) => {
    const next = clamp(cell, MIN_CELL, MAX_CELL);
    set({ cell: next });
    const { dir } = get();
    if (dir !== null) writeCell(dir, next);
  },
  setPanel: (panel) => {
    const next = clamp(panel, MIN_PANEL, MAX_PANEL);
    set({ panel: next });
    write(PANEL_KEY, next);
  },
}));

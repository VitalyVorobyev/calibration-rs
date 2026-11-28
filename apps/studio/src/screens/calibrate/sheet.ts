/** The settings sheet's tabs: which curated groups (`curate.ts`) make which
 * tab, the `UiSchema` that shows one tab of the form, and which tabs hold a
 * changed field. Pure, so the layout rules are testable without a DOM. */
import type { FieldUi, UiGroup, UiSchema } from "@vitavision/forms";

export type SheetTabId = "camera" | "fix" | "solver" | "init" | "other";

const TAB_OF_GROUP: Record<string, SheetTabId> = {
  camera: "camera",
  fix: "fix",
  loss: "solver",
  solver: "solver",
  init: "init",
  other: "other",
};

const TAB_ORDER: readonly SheetTabId[] = ["camera", "fix", "solver", "init", "other"];

export const TAB_LABELS: Record<SheetTabId, string> = {
  camera: "Camera",
  fix: "Fix & free",
  solver: "Solver",
  init: "Initialization",
  other: "All fields",
};

/** How a tab lays its form out. `twoColumns` means two columns when the
 * sheet is wide enough; a tab of wide controls (a model card, a loss row)
 * is always one, and a tab of switches and numbers packs two. `className`
 * sizes the side-label column to the tab's longest labels (the form sets
 * the column itself, hence the important flag) and stops a card-like tab
 * growing past a readable width. */
export interface TabLayout {
  twoColumns: boolean;
  className: string;
}

export const TAB_LAYOUT: Record<SheetTabId, TabLayout> = {
  camera: { twoColumns: false, className: "max-w-xl [--field-label-w:9rem]!" },
  fix: { twoColumns: true, className: "[--field-label-w:12rem]!" },
  solver: { twoColumns: false, className: "max-w-3xl [--field-label-w:15rem]!" },
  init: { twoColumns: true, className: "[--field-label-w:12rem]!" },
  other: { twoColumns: true, className: "[--field-label-w:12rem]!" },
};

export interface SheetTab {
  id: SheetTabId;
  label: string;
  /** The tab's groups, in the curated order. */
  groups: UiGroup[];
  /** Every field path of the tab's groups. */
  fields: string[];
}

/** The tabs of `ui`, in their fixed order, only those with content. */
export function sheetTabs(ui: UiSchema): SheetTab[] {
  const tabs = new Map<SheetTabId, SheetTab>();
  for (const group of ui.groups ?? []) {
    if (group.fields.length === 0) continue;
    const id = TAB_OF_GROUP[group.id] ?? "other";
    const tab = tabs.get(id) ?? { id, label: TAB_LABELS[id], groups: [], fields: [] };
    tab.groups.push(group);
    tab.fields.push(...group.fields);
    tabs.set(id, tab);
  }
  return TAB_ORDER.flatMap((id) => tabs.get(id) ?? []);
}

/** The `UiSchema` that shows only `active`'s groups: the other tabs' groups
 * are dropped and their fields hidden (hidden fields keep their values, so
 * the form still edits one configuration). */
export function tabUi(
  ui: UiSchema,
  tabs: readonly SheetTab[],
  active: SheetTabId,
): UiSchema {
  const fields: Record<string, FieldUi> = { ...ui.fields };
  for (const tab of tabs) {
    if (tab.id === active) continue;
    for (const path of tab.fields) fields[path] = { ...fields[path], hidden: true };
  }
  return {
    ...ui,
    groups: tabs.find((t) => t.id === active)?.groups ?? [],
    fields,
  };
}

const related = (a: string, b: string) =>
  a === b || a.startsWith(`${b}.`) || b.startsWith(`${a}.`);

/** How many of the `changed` paths each tab holds (a path counts once, for
 * the first tab that has it); a tab with none is absent. */
export function changedCounts(
  tabs: readonly SheetTab[],
  changed: readonly string[],
): Map<SheetTabId, number> {
  const counts = new Map<SheetTabId, number>();
  for (const path of changed) {
    const tab = tabs.find((t) => t.fields.some((f) => related(path, f)));
    if (tab) counts.set(tab.id, (counts.get(tab.id) ?? 0) + 1);
  }
  return counts;
}

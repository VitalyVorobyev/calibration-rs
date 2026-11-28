import type { ComponentProps } from "react";
import type { LibraryLayout } from "./layoutStore";
import { ProjectCards } from "./ProjectCards";
import { ProjectTable } from "./ProjectTable";

/** The projects of a tree node in the layout the user chose: cards (the
 * default) or the sortable table. Both select on click and open on
 * double-click or Enter. */
export function ProjectList({
  layout,
  previews,
  ...table
}: { layout: LibraryLayout; previews: Readonly<Record<string, string>> } & ComponentProps<
  typeof ProjectTable
>) {
  if (layout === "cards") return <ProjectCards previews={previews} {...table} />;
  return (
    <div className="shrink-0 overflow-x-auto rounded-panel border border-line bg-surface">
      <ProjectTable {...table} />
    </div>
  );
}

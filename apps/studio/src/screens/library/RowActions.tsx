import { Button, DropdownMenu, MenuItem, MenuSeparator, toast } from "@vitavision/ui";
import { MoreHorizontal } from "lucide-react";
import { api } from "../../api";
import { useProject } from "../../project/projectStore";
import { useReadOnly } from "../../session/jobs";
import type { ProjectRow } from "./libraryModel";

/** A project's Open button and its menu, on a table row and on a card
 * alike. The row's own click selects; these are not it. */
export function RowActions({
  row,
  onOpen,
  onCalibrate,
}: {
  row: ProjectRow;
  onOpen: (row: ProjectRow) => void;
  onCalibrate: (row: ProjectRow) => void;
}) {
  const readOnly = useReadOnly();
  return (
    <span
      className="flex items-center justify-end gap-1"
      onClick={(e) => e.stopPropagation()}
      onDoubleClick={(e) => e.stopPropagation()}
      onKeyDown={(e) => e.stopPropagation()}
    >
      <Button size="sm" variant="secondary" onClick={() => onOpen(row)}>
        Open
      </Button>
      <DropdownMenu
        align="end"
        trigger={
          <Button size="sm" variant="ghost" aria-label={`More for ${row.entry.name}`}>
            <MoreHorizontal aria-hidden className="size-4" />
          </Button>
        }
      >
        <MenuItem onSelect={() => onOpen(row)}>Open</MenuItem>
        <MenuItem onSelect={() => onCalibrate(row)}>Open in Calibrate</MenuItem>
        <MenuSeparator />
        <MenuItem
          onSelect={() => {
            void navigator.clipboard
              ?.writeText(row.entry.dir)
              .then(() => toast({ title: "Folder copied", description: row.entry.dir }));
          }}
        >
          Copy folder path
        </MenuItem>
        <MenuItem
          disabled={readOnly}
          onSelect={() => {
            void api
              .forgetRecent({ dir: row.entry.dir })
              .then(() => useProject.getState().refreshRecent());
          }}
        >
          Remove from recent
        </MenuItem>
      </DropdownMenu>
    </span>
  );
}

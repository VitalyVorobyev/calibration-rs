import { Button, cn, Tooltip } from "@vitavision/ui";
import { LayoutGrid, Rows3 } from "lucide-react";
import { useLibraryLayout, type LibraryLayout } from "./layoutStore";

const CHOICES: { layout: LibraryLayout; label: string; Icon: typeof LayoutGrid }[] = [
  { layout: "cards", label: "Cards", Icon: LayoutGrid },
  { layout: "table", label: "Table", Icon: Rows3 },
];

/** Cards or the table: two icon buttons, the chosen one pressed. */
export function LayoutToggle() {
  const layout = useLibraryLayout((s) => s.layout);
  const setLayout = useLibraryLayout((s) => s.setLayout);
  return (
    <div
      role="group"
      aria-label="Show projects as"
      className="flex items-center gap-0.5 rounded-control border border-line p-0.5"
    >
      {CHOICES.map(({ layout: choice, label, Icon }) => (
        <Tooltip key={choice} content={`${label} view`}>
          <Button
            size="sm"
            variant="ghost"
            aria-label={`${label} view`}
            aria-pressed={layout === choice}
            className={cn(layout === choice && "bg-raised text-fg")}
            onClick={() => setLayout(choice)}
          >
            <Icon aria-hidden className="size-3.5" />
          </Button>
        </Tooltip>
      ))}
    </div>
  );
}

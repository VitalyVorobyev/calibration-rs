import { cn, Panel } from "@vitavision/ui";
import type { ReactNode } from "react";

/** The Library's card, composed from `Panel`: a 16:10 picture on top (a
 * thumbnail, or a schematic), then the title, a line under it, the facts as
 * small text, and a footer for the card's actions. Used by the sample cards
 * and the project cards alike, so both read as one family. */
export function LibraryCard({
  media,
  badge,
  title,
  subtitle,
  facts,
  status,
  footer,
  active = false,
}: {
  media: ReactNode;
  /** A mark over the picture's corner (a state: downloaded, …). */
  badge?: ReactNode;
  title: ReactNode;
  subtitle?: ReactNode;
  /** Short facts, shown as a dotted line. */
  facts?: readonly string[];
  /** The latest verdict, or a download state: shown beside the title. */
  status?: ReactNode;
  footer?: ReactNode;
  /** The card the selection is on. */
  active?: boolean;
}) {
  return (
    <Panel
      className={cn(
        "flex h-full flex-col overflow-hidden transition-colors",
        active && "border-signal bg-signal/6",
      )}
      bodyClassName="flex flex-1 flex-col p-0"
    >
      <div className="relative aspect-[16/10] shrink-0 overflow-hidden border-b border-line bg-raised">
        {media}
        {badge && (
          <div className="absolute top-2 left-2 rounded-control bg-surface">{badge}</div>
        )}
      </div>
      <div className="flex flex-1 flex-col gap-1.5 p-3">
        <div className="flex items-start justify-between gap-2">
          <h3 className="min-w-0 text-sm leading-snug font-semibold text-fg">{title}</h3>
          {status && <div className="shrink-0">{status}</div>}
        </div>
        {subtitle && <p className="text-xs leading-snug text-fg-muted">{subtitle}</p>}
        {facts && facts.length > 0 && (
          <p className="text-[11px] leading-snug text-fg-subtle">{facts.join(" · ")}</p>
        )}
        {footer && <div className="mt-auto flex flex-col gap-2 pt-2">{footer}</div>}
      </div>
    </Panel>
  );
}

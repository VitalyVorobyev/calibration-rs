import { Badge, cn, HighlightedText } from "@vitavision/ui";
import { Images, Star } from "lucide-react";
import type { KeyboardEvent } from "react";
import { Thumb } from "../../components/ViewMatrix/Thumb";
import { querySpans, relativeToRoots, type ProjectRow } from "./libraryModel";
import { projectFacts, projectSubtitle, rmsText } from "./cardModel";
import { LibraryCard } from "./LibraryCard";
import { RowActions } from "./RowActions";
import { VerdictBadge } from "./VerdictMark";

/** The projects of a tree node as cards: a picture of the dataset, the name
 * and device, the latest run's verdict and RMS. As the table does: a click
 * selects, double-click or Enter opens, and the arrow keys move between
 * the cards. */
export function ProjectCards({
  rows,
  roots,
  query,
  activeDir,
  previews,
  onSelect,
  onOpen,
  onCalibrate,
}: {
  rows: ProjectRow[];
  roots: readonly string[];
  /** The search text, whose words are marked in the names. */
  query: string;
  /** The project the selection is on, when it is one. */
  activeDir: string | null;
  /** The first image of each project's dataset, by project folder. */
  previews: Readonly<Record<string, string>>;
  onSelect: (row: ProjectRow) => void;
  onOpen: (row: ProjectRow) => void;
  onCalibrate: (row: ProjectRow) => void;
}) {
  const onKeyDown = (e: KeyboardEvent<HTMLLIElement>, row: ProjectRow) => {
    if (e.target !== e.currentTarget) return;
    if (e.key === "Enter") {
      e.preventDefault();
      onOpen(row);
    } else if (e.key === " ") {
      e.preventDefault();
      onSelect(row);
    } else if (e.key.startsWith("Arrow") || e.key === "Home" || e.key === "End") {
      const cards = [
        ...e.currentTarget.parentElement!.querySelectorAll<HTMLElement>(":scope > li"),
      ];
      const at = cards.indexOf(e.currentTarget);
      const next =
        e.key === "Home"
          ? 0
          : e.key === "End"
            ? cards.length - 1
            : at + (e.key === "ArrowRight" || e.key === "ArrowDown" ? 1 : -1);
      const target = cards[Math.min(Math.max(next, 0), cards.length - 1)];
      if (target) {
        e.preventDefault();
        target.focus();
      }
    }
  };

  return (
    <ul
      aria-label="Projects"
      className="grid grid-cols-[repeat(auto-fill,minmax(15rem,1fr))] gap-3"
    >
      {rows.map((row) => {
        const active = row.entry.dir === activeDir;
        const preview = previews[row.entry.dir] ?? null;
        const rms = rmsText(row.rms);
        return (
          <li
            key={row.entry.dir}
            tabIndex={0}
            aria-current={active ? "true" : undefined}
            aria-label={row.entry.name}
            onClick={() => onSelect(row)}
            onDoubleClick={() => onOpen(row)}
            onKeyDown={(e) => onKeyDown(e, row)}
            className={cn(
              "min-w-0 cursor-pointer rounded-panel outline-none",
              "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-signal",
            )}
          >
            <LibraryCard
              active={active}
              media={
                preview ? (
                  <Thumb path={preview} max={320} />
                ) : (
                  <span
                    title="No image to show"
                    className="grid size-full place-items-center text-fg-subtle"
                  >
                    <Images aria-hidden className="size-8" />
                  </span>
                )
              }
              badge={
                row.latest?.notes.starred ? (
                  <Badge tone="info">
                    <Star aria-label="starred run" className="size-3 fill-current" />
                  </Badge>
                ) : undefined
              }
              title={
                <HighlightedText
                  text={row.entry.name}
                  spans={querySpans(row.entry.name, query)}
                />
              }
              status={<VerdictBadge verdict={row.verdict} />}
              subtitle={
                <span title={row.entry.dir}>
                  {projectSubtitle(row, relativeToRoots(row.entry.dir, roots))}
                </span>
              }
              facts={[...projectFacts(row), ...(rms ? [`RMS ${rms}`] : [])]}
              footer={<RowActions row={row} onOpen={onOpen} onCalibrate={onCalibrate} />}
            />
          </li>
        );
      })}
    </ul>
  );
}

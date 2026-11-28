import { cn, StatusDot } from "@vitavision/ui";
import { ImageOff } from "lucide-react";
import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import type { ViewRow } from "../../api/generated/types";
import { imagePath } from "../../components/ViewMatrix/matrixModel";
import { Thumb } from "../../components/ViewMatrix/Thumb";
import { useElementWidth } from "../../hooks/useElementWidth";
import { gridColumns, thumbSize } from "./viewLayout";

const GAP = 8;

/** A single camera's images as a wrapping grid of thumbnails, the view's
 * token under each. One tab stop (the selected tile, else the first); the
 * arrows step by tile and by row, Home and End jump, and the selection
 * follows focus, as in the matrix. `cell` is the tile's minimum width. */
export function ImageGrid({
  views,
  camera,
  dataRoot,
  cell,
  selected,
  onSelect,
  "aria-label": label,
}: {
  views: readonly ViewRow[];
  /** The camera's index in the manifest (its image in each view). */
  camera: number;
  dataRoot: string;
  cell: number;
  /** The selected view's token. */
  selected: string | null;
  onSelect: (token: string) => void;
  "aria-label": string;
}) {
  const [ref, width] = useElementWidth<HTMLDivElement>();
  const cols = width === null ? 4 : gridColumns(width, cell, GAP);
  const rootRef = useRef<HTMLDivElement | null>(null);
  const index = Math.max(
    0,
    views.findIndex((v) => v.token === selected),
  );

  const onKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    const step =
      e.key === "ArrowRight"
        ? 1
        : e.key === "ArrowLeft"
          ? -1
          : e.key === "ArrowDown"
            ? cols
            : e.key === "ArrowUp"
              ? -cols
              : 0;
    let next: number;
    if (step !== 0) next = Math.min(views.length - 1, Math.max(0, index + step));
    else if (e.key === "Home") next = 0;
    else if (e.key === "End") next = views.length - 1;
    else return;
    e.preventDefault();
    const view = views[next];
    if (!view) return;
    onSelect(view.token);
    rootRef.current
      ?.querySelector<HTMLElement>(`[data-token="${CSS.escape(view.token)}"]`)
      ?.focus();
  };

  return (
    <div
      ref={(node) => {
        rootRef.current = node;
        ref(node);
      }}
      role="listbox"
      aria-label={label}
      onKeyDown={onKeyDown}
      style={{ gridTemplateColumns: `repeat(${cols}, minmax(0, 1fr))`, gap: GAP }}
      className="grid h-full content-start overflow-y-auto p-0.5"
    >
      {views.map((view, i) => (
        <Tile
          key={view.token}
          view={view}
          path={imagePath(dataRoot, view, camera)}
          max={thumbSize(cell)}
          selected={view.token === selected}
          tabbable={i === index}
          onSelect={() => onSelect(view.token)}
        />
      ))}
    </div>
  );
}

/** A tile loads its thumbnail only while it is near the scroll viewport, so
 * hundreds of images ask for nothing until they come into view. */
function Tile({
  view,
  path,
  max,
  selected,
  tabbable,
  onSelect,
}: {
  view: ViewRow;
  path: string | null;
  max: 160 | 320 | 640;
  selected: boolean;
  tabbable: boolean;
  onSelect: () => void;
}) {
  const box = useRef<HTMLSpanElement | null>(null);
  const [near, setNear] = useState(typeof IntersectionObserver === "undefined");
  useEffect(() => {
    const node = box.current;
    if (!node || typeof IntersectionObserver === "undefined") return;
    const io = new IntersectionObserver(
      ([entry]) => setNear(entry?.isIntersecting ?? false),
      {
        rootMargin: "240px",
      },
    );
    io.observe(node);
    return () => io.disconnect();
  }, []);
  return (
    <button
      type="button"
      role="option"
      aria-selected={selected}
      aria-label={`view ${view.token}, ${path === null ? "no image" : (view.images[0] ?? "")}`}
      data-token={view.token}
      tabIndex={tabbable ? 0 : -1}
      onClick={onSelect}
      className="flex min-w-0 flex-col gap-1 rounded-control p-1 text-left outline-none hover:bg-raised focus-visible:outline-2 focus-visible:outline-signal aria-selected:bg-signal/12"
    >
      <span
        ref={box}
        className={cn(
          "relative block aspect-[4/3] w-full overflow-hidden rounded-[3px] bg-raised",
          selected && "ring-2 ring-signal",
        )}
      >
        {path === null ? (
          <span
            title="This camera has no image for this view"
            className="grid size-full place-items-center bg-defect/8 text-defect"
          >
            <ImageOff aria-hidden className="size-4" />
          </span>
        ) : (
          near && <Thumb path={path} max={max} />
        )}
      </span>
      <span className="flex min-w-0 items-center gap-1.5 font-mono text-[11px] text-fg">
        {path === null && <StatusDot tone="defect" />}
        <span className="truncate">{view.token}</span>
      </span>
    </button>
  );
}

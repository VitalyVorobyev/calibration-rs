import { Empty, IconButton, Input, SkeletonRows, Slider, Tooltip } from "@vitavision/ui";
import type { SequenceMatrixSelection } from "@vitavision/workbench";
import { AlertTriangle, Images, Search } from "lucide-react";
import { useMemo, useState } from "react";
import type { DatasetSpec, ProjectViews } from "../../api/generated/types";
import { cameraLabel } from "../../components/cameraChoices";
import { CameraPicker } from "../../components/CameraPicker";
import {
  filterViews,
  hasGap,
  NO_ROW_FILTER,
  type RowFilter,
} from "../../components/ViewMatrix/matrixModel";
import { ViewMatrix } from "../../components/ViewMatrix/ViewMatrix";
import type { Selection } from "../../lib/selection";
import { ImageGrid } from "./ImageGrid";
import { cellHeight, MAX_CELL, MIN_CELL, thumbSize, viewsLayout } from "./viewLayout";

const ALL = "__all__";

/** The dataset's images with the filters that find a bad view among
 * hundreds: only the views with a missing image, one camera, a token. One
 * camera is a wrapping grid of its images; several are the camera × view
 * matrix, whose columns share one draggable width. The thumbnail size (the
 * same number) is a slider in the toolbar. The selection is the app's (a
 * camera and a view), so the keys that step views and cameras move it here
 * too. */
export function MatrixPane({
  reply,
  loading,
  manifest,
  dataRoot,
  selection,
  cell,
  onCell,
  onSelect,
}: {
  reply: ProjectViews | null;
  loading: boolean;
  manifest: DatasetSpec | null;
  dataRoot: string;
  selection: Selection;
  /** The shared cell width (a grid tile's minimum), px. */
  cell: number;
  onCell: (cell: number) => void;
  onSelect: (camera: number, view: number) => void;
}) {
  const [filter, setFilter] = useState<RowFilter>(NO_ROW_FILTER);
  const [camera, setCamera] = useState(ALL);

  const all = useMemo(() => reply?.views ?? [], [reply]);
  const views = useMemo(() => filterViews(all, filter), [all, filter]);
  const cameras = useMemo(
    () => (reply?.cameras ?? []).filter((c) => camera === ALL || c === camera),
    [reply, camera],
  );
  const problems = useMemo(() => all.filter(hasGap).length, [all]);
  const layout = viewsLayout(reply?.cameras.length ?? 0);

  // The matrix's selection is the app's: a camera and a view by index.
  const value = useMemo<SequenceMatrixSelection | null>(() => {
    const v = selection.view !== null ? all[selection.view] : undefined;
    const c = selection.camera !== null ? reply?.cameras[selection.camera] : undefined;
    return v && c ? { row: v.token, col: c } : null;
  }, [selection, all, reply]);

  const choose = (next: SequenceMatrixSelection) => {
    const view = all.findIndex((v) => v.token === next.row);
    const cam = reply?.cameras.indexOf(next.col) ?? -1;
    if (view >= 0 && cam >= 0) onSelect(cam, view);
  };

  return (
    <div className="flex min-h-0 min-w-0 flex-1 flex-col gap-3">
      <div
        role="group"
        aria-label="Filter the views"
        className="flex flex-wrap items-center gap-2"
      >
        <IconButton
          label={problems > 0 ? `Problems only · ${problems}` : "Problems only"}
          hint="Only the views with a missing image"
          icon={<AlertTriangle />}
          pressed={filter.problemsOnly}
          disabled={problems === 0 && !filter.problemsOnly}
          variant={filter.problemsOnly ? "secondary" : "ghost"}
          onClick={() => setFilter({ ...filter, problemsOnly: !filter.problemsOnly })}
        />
        {(reply?.cameras.length ?? 0) > 1 && (
          <CameraPicker
            label="Show one camera, or all"
            value={camera}
            onChange={setCamera}
            cameras={[
              { id: ALL, label: "All" },
              ...(reply?.cameras ?? []).map((c, i) => ({
                id: c,
                label: cameraLabel(c, i),
              })),
            ]}
          />
        )}
        <div className="relative w-36">
          <Search
            aria-hidden
            className="pointer-events-none absolute top-1/2 left-2.5 size-3.5 -translate-y-1/2 text-fg-subtle"
          />
          <Input
            type="search"
            aria-label="Find a view by its token"
            placeholder="View token…"
            className="pl-8"
            value={filter.token}
            onChange={(e) => setFilter({ ...filter, token: e.target.value })}
          />
        </div>
        <span className="ml-auto flex items-center gap-2">
          <Tooltip content="Thumbnail size">
            <span className="flex items-center gap-1.5 text-fg-subtle">
              <Images aria-hidden className="size-3.5" />
              <Slider
                aria-label="Thumbnail size"
                className="w-24"
                min={MIN_CELL}
                max={MAX_CELL}
                step={8}
                value={cell}
                onValueChange={onCell}
              />
            </span>
          </Tooltip>
          <span className="font-mono text-xs whitespace-nowrap text-fg-muted">
            {views.length === all.length
              ? `${all.length} ${all.length === 1 ? "view" : "views"}`
              : `${views.length} of ${all.length} views`}
          </span>
        </span>
      </div>

      <div className="min-h-0 flex-1">
        {reply === null ? (
          <div
            role="status"
            aria-busy
            aria-label="Reading the layout"
            className="max-w-md"
          >
            <SkeletonRows rows={4} />
          </div>
        ) : all.length === 0 ? (
          <Empty className="py-10">
            {loading
              ? "Looking for the images…"
              : `Nothing matches ${patternsOf(manifest)}. Check the image patterns of the cameras.`}
          </Empty>
        ) : views.length === 0 ? (
          <Empty className="py-10">No view passes the filter.</Empty>
        ) : layout === "grid" ? (
          <ImageGrid
            aria-label="Images"
            views={views}
            camera={0}
            dataRoot={dataRoot}
            cell={cell}
            selected={value?.row ?? null}
            onSelect={(token) => {
              const view = all.findIndex((v) => v.token === token);
              if (view >= 0) onSelect(0, view);
            }}
          />
        ) : (
          <ViewMatrix
            aria-label="Camera by view"
            views={views}
            cameras={cameras}
            dataRoot={dataRoot}
            value={value}
            onValueChange={choose}
            colWidth={cell}
            rowHeight={cellHeight(cell)}
            thumbMax={thumbSize(cell)}
            resizable={{ min: MIN_CELL, max: MAX_CELL, onChange: onCell }}
            className="h-full"
          />
        )}
      </div>
    </div>
  );
}

/** The cameras' patterns as one phrase: `cam0/*.png`, `cam1/*.png`. */
function patternsOf(manifest: DatasetSpec | null): string {
  const patterns = (manifest?.cameras ?? []).map((c) =>
    c.images.kind === "glob" ? `“${c.images.pattern}”` : "the list of images",
  );
  return patterns.length === 0 ? "the cameras" : [...new Set(patterns)].join(", ");
}

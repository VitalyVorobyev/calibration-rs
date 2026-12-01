import { IconToggleGroup, InfoHint, NumberInput } from "@vitavision/ui";
import { Columns3, Rows3 } from "lucide-react";
import { useState } from "react";
import { api } from "../../api";
import type { CameraSource, ProjectViews } from "../../api/generated/types";
import { useImageSize } from "../../hooks/useImageSize";
import {
  firstImage,
  groupOf,
  maxTiles,
  splitCameras,
  type TileDirection,
} from "./tilesModel";

const DIRECTIONS = [
  { value: "horizontal", label: "Side by side", icon: <Columns3 /> },
  { value: "vertical", label: "Stacked", icon: <Rows3 /> },
] as const;

/** One row that splits the image of camera `index` (with the cameras that
 * are already tiles of it) into equal tiles: how many, and side by side or
 * stacked. Each tile becomes a camera with its region (`roi_xywh`), which
 * stays editable where the regions are edited; one tile undoes the split.
 * The image's size is read from the camera's first image in `views`, so
 * the row waits until the library has listed one. Used by the New project
 * dialog's Layout step and the Dataset screen's cameras. */
export function TileSplit({
  cameras,
  index,
  views,
  dataRoot,
  disabled,
  named = false,
  onChange,
}: {
  cameras: CameraSource[];
  index: number;
  views: ProjectViews | null;
  dataRoot: string;
  disabled: boolean;
  /** Name the camera in the row (where several rows stand together). */
  named?: boolean;
  onChange: (next: CameraSource[]) => void;
}) {
  const group = groupOf(cameras, index);
  const ids = [...group.indices.map((i) => cameras[i]!.id), group.stem];
  const path = firstImage(views, ids, dataRoot);
  const size = useImageSize(path !== null ? api.urls.image({ path }) : null);
  // The direction asked for while the image is still one tile.
  const [chosen, setChosen] = useState<TileDirection>("horizontal");
  const direction = group.direction ?? chosen;
  const n = group.indices.length;
  const known = size !== null && size !== "error" ? size : null;

  const split = (count: number, along: TileDirection) => {
    if (known === null || !Number.isInteger(count)) return;
    if (count === n && along === group.direction) return;
    onChange(splitCameras(cameras, index, known, count, along));
  };

  return (
    <div
      role="group"
      aria-label={`Tiles of ${group.stem}`}
      className="flex items-center gap-1.5 text-xs"
    >
      {named && <span className="font-mono text-fg">{group.stem}</span>}
      <span className="text-fg-muted">Tiles</span>
      <NumberInput
        aria-label={`Number of tiles of ${group.stem}`}
        className="w-14"
        min={1}
        max={known ? maxTiles(known, direction) : 1}
        value={n}
        disabled={disabled || known === null}
        onValueChange={(v) => split(v, direction)}
      />
      <IconToggleGroup
        aria-label={`Tile layout of ${group.stem}`}
        size="sm"
        items={DIRECTIONS}
        value={group.direction ?? (n === 1 ? chosen : "")}
        disabled={disabled || known === null}
        onValueChange={(v) => {
          if (v !== "horizontal" && v !== "vertical") return;
          setChosen(v);
          if (n > 1 && v !== group.direction) {
            split(Math.min(n, known ? maxTiles(known, v) : n), v);
          }
        }}
      />
      <span className="font-mono text-fg-subtle" data-testid="tile-image-size">
        {size === "error"
          ? "image does not open"
          : known
            ? `${known.width} × ${known.height} px`
            : path === null
              ? "no image yet"
              : "…"}
      </span>
      <InfoHint label="About tiles">
        One image file that holds several cameras’ images side by side or stacked: each
        tile becomes a camera that reads the same files with its own region. One tile
        undoes the split.
      </InfoHint>
    </div>
  );
}

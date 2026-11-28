import { IconButton } from "@vitavision/ui";
import { Maximize, ZoomIn, ZoomOut } from "lucide-react";

export interface ZoomControlsProps {
  onFit: () => void;
  onOneToOne: () => void;
  onZoomIn: () => void;
  onZoomOut: () => void;
  /** Show the keyboard shortcuts in the tooltips — only where the
   * workspace actually wires those global shortcuts (Diagnose does via
   * `useKeyboardNav` + its own window keydown handler; Epipolar doesn't). */
  hints?: boolean;
}

/** Zoom out / zoom in / fit / 1:1 as icon buttons for a
 * `FrameCanvas`-backed viewer, each named by its tooltip. DiagnoseWorkspace
 * and EpipolarWorkspace share this one definition. */
export function ZoomControls({
  onFit,
  onOneToOne,
  onZoomIn,
  onZoomOut,
  hints,
}: ZoomControlsProps) {
  return (
    <div className="flex items-center gap-0.5">
      <IconButton
        label="Zoom out"
        icon={<ZoomOut />}
        size="sm"
        shortcut={hints ? "−" : undefined}
        onClick={onZoomOut}
      />
      <IconButton
        label="Zoom in"
        icon={<ZoomIn />}
        size="sm"
        shortcut={hints ? "+" : undefined}
        onClick={onZoomIn}
      />
      <IconButton
        label="Fit"
        icon={<Maximize />}
        size="sm"
        shortcut={hints ? "f" : undefined}
        onClick={onFit}
      />
      <IconButton
        label="1:1"
        icon={<span className="font-mono text-[11px] leading-none">1:1</span>}
        size="sm"
        shortcut={hints ? "1" : undefined}
        onClick={onOneToOne}
      />
    </div>
  );
}

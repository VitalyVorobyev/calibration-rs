import { IconButton, SegmentedControl } from "@vitavision/ui";
import { Focus, FolderOpen, Maximize, X } from "lucide-react";
import { ToolbarGroup } from "../../../components/ViewerToolbar";
import { FACTORS, type ColorBy, type Factor } from "./snapModel";

/** The toolbar's controls of the laser points: what their colours say, how
 * much their height errors are exaggerated, and framing them. An object has
 * no height error, so only the last. */
export function LaserControls({
  hasHeights,
  colorBy,
  onColorBy,
  factor,
  onFactor,
  onFramePoints,
  onFrameRig,
}: {
  hasHeights: boolean;
  colorBy: ColorBy;
  onColorBy: (by: ColorBy) => void;
  factor: Factor;
  onFactor: (factor: Factor) => void;
  onFramePoints: () => void;
  onFrameRig: () => void;
}) {
  return (
    <>
      {hasHeights && (
        <ToolbarGroup label="Colour of the laser points" tip>
          <SegmentedControl
            aria-label="Colour of the laser points"
            value={colorBy}
            options={[
              { value: "height", label: "Height error" },
              { value: "camera", label: "Camera" },
            ]}
            onValueChange={(value) => onColorBy(value as ColorBy)}
          />
        </ToolbarGroup>
      )}
      {hasHeights && (
        <ToolbarGroup
          label="Height error of the laser points, drawn this many times as large"
          tip
        >
          <SegmentedControl
            aria-label="Exaggeration of the height error"
            className="font-mono"
            value={String(factor)}
            options={FACTORS.map((f) => ({ value: String(f), label: `${f}×` }))}
            onValueChange={(value) => onFactor(Number(value) as Factor)}
          />
        </ToolbarGroup>
      )}
      <ToolbarGroup label="View of the laser points">
        <IconButton
          size="sm"
          label="Frame the laser points"
          icon={<Focus />}
          onClick={onFramePoints}
        />
        <IconButton
          size="sm"
          label="Frame the whole rig"
          icon={<Maximize />}
          onClick={onFrameRig}
        />
      </ToolbarGroup>
    </>
  );
}

/** "Open snap…", and while an object is shown the way back to the
 * calibration. */
export function SnapButtons({
  shown,
  disabled,
  onOpen,
  onClose,
}: {
  shown: boolean;
  disabled: boolean;
  onOpen: () => void;
  onClose: () => void;
}) {
  return (
    <ToolbarGroup label="Snap of an object">
      <IconButton
        size="sm"
        label="Open snap…"
        hint="Measure any object from one laser image per camera"
        icon={<FolderOpen />}
        disabled={disabled}
        onClick={onOpen}
      />
      {shown && (
        <IconButton
          size="sm"
          label="Close the snap"
          hint="Back to the calibration's views"
          icon={<X />}
          onClick={onClose}
        />
      )}
    </ToolbarGroup>
  );
}

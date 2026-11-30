import { SegmentedControl, Select } from "@vitavision/ui";
import { SEGMENTED_MAX, type CameraChoice } from "./cameraChoices";

/** The camera chooser: a strip of segments switched with one click, or a
 * select for a rig of more than `SEGMENTED_MAX` cameras. */
export function CameraPicker({
  cameras,
  value,
  onChange,
  label = "Camera",
  size = "sm",
}: {
  cameras: readonly CameraChoice[];
  value: string;
  onChange: (id: string) => void;
  /** The accessible name; the picker draws no caption. */
  label?: string;
  /** `sm` is the toolbar's height, `md` a comfortable row's. */
  size?: "sm" | "md";
}) {
  const segmented = cameras.length <= SEGMENTED_MAX;
  const choose = (id: string) => {
    if (id !== "") onChange(id);
  };
  if (segmented) {
    return (
      <span className="inline-flex">
        <SegmentedControl
          aria-label={label}
          size={size}
          className="font-mono"
          value={value}
          options={cameras.map((c) => ({ value: c.id, label: c.label }))}
          onValueChange={choose}
        />
      </span>
    );
  }
  return (
    <Select
      aria-label={label}
      className={size === "sm" ? "h-7 w-28 font-mono text-xs" : "w-32 font-mono"}
      value={value}
      options={cameras.map((c) => ({ value: c.id, label: c.label }))}
      onValueChange={choose}
    />
  );
}

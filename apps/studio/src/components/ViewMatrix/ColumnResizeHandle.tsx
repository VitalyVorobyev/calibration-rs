import { useDragResize } from "../../hooks/useDragResize";

/** The drag handle on a column header's right edge: one width for every
 * column, so dragging any boundary resizes them all. A keyboard separator
 * too (←/→, Shift for bigger steps). */
export function ColumnResizeHandle({
  width,
  min,
  max,
  onChange,
}: {
  width: number;
  min: number;
  max: number;
  onChange: (width: number) => void;
}) {
  const drag = useDragResize({ value: width, onChange });
  return (
    <span
      role="separator"
      aria-orientation="vertical"
      aria-label="Column width"
      aria-valuenow={width}
      aria-valuemin={min}
      aria-valuemax={max}
      tabIndex={0}
      title="Drag to resize the columns"
      {...drag}
      className="absolute inset-y-0 right-0 z-10 w-2 cursor-col-resize touch-none outline-none hover:bg-signal/40 focus-visible:bg-signal/60"
    />
  );
}

import { useCallback, useRef, type KeyboardEvent, type PointerEvent } from "react";

/** The props of a one-dimensional drag handle (a `role="separator"`): a
 * drag along x changes `value` by the distance dragged (`sign` -1 when
 * dragging left should grow it), the arrow keys by `step` (`Shift` by five
 * steps). `onChange` gets the proposed value; the owner clamps it. */
export function useDragResize({
  value,
  onChange,
  step = 8,
  sign = 1,
}: {
  value: number;
  onChange: (next: number) => void;
  step?: number;
  sign?: 1 | -1;
}) {
  const start = useRef<{ x: number; value: number } | null>(null);
  return {
    onPointerDown: useCallback(
      (e: PointerEvent<HTMLElement>) => {
        if (e.button !== 0) return;
        e.preventDefault();
        e.stopPropagation();
        e.currentTarget.setPointerCapture(e.pointerId);
        start.current = { x: e.clientX, value };
      },
      [value],
    ),
    onPointerMove: useCallback(
      (e: PointerEvent<HTMLElement>) => {
        const s = start.current;
        if (s) onChange(s.value + sign * (e.clientX - s.x));
      },
      [onChange, sign],
    ),
    onPointerUp: useCallback((e: PointerEvent<HTMLElement>) => {
      start.current = null;
      if (e.currentTarget.hasPointerCapture(e.pointerId))
        e.currentTarget.releasePointerCapture(e.pointerId);
    }, []),
    onKeyDown: useCallback(
      (e: KeyboardEvent<HTMLElement>) => {
        const d = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
        if (d === 0) return;
        e.preventDefault();
        e.stopPropagation();
        onChange(value + sign * d * step * (e.shiftKey ? 5 : 1));
      },
      [value, onChange, step, sign],
    ),
    onClick: useCallback((e: { stopPropagation: () => void }) => e.stopPropagation(), []),
  };
}

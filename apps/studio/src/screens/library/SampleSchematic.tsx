import type { SampleInfo } from "../../api/generated/types";

const BOARD = { x: 84, y: 18, size: 64 };

/** The cells a target is drawn with: its own grid, kept legible. */
function gridOf(target: SampleInfo["target"]): { rows: number; cols: number } {
  const clamp = (n: number) => Math.min(Math.max(n, 3), 12);
  if (target.kind === "chessboard" || target.kind === "charuco") {
    return { rows: clamp(target.rows + 1), cols: clamp(target.cols + 1) };
  }
  return { rows: 7, cols: 9 };
}

/** What a sample not yet downloaded shows in place of its images: its
 * target (a chessboard, or a ring grid for ring targets) seen by as many
 * cameras as the sample has. Colours come from the design tokens. */
export function SampleSchematic({ sample }: { sample: SampleInfo }) {
  const { rows, cols } = gridOf(sample.target);
  const cell = BOARD.size / Math.max(rows, cols);
  const w = cell * cols;
  const h = cell * rows;
  const x0 = BOARD.x + (BOARD.size - w) / 2;
  const y0 = BOARD.y + (BOARD.size - h) / 2;
  const rings = sample.target.kind === "ringgrid";
  const cameras = Math.min(Math.max(sample.cameras, 1), 4);
  const camY = (i: number) => 50 + (i - (cameras - 1) / 2) * 20;

  const cells = [];
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      if (rings) {
        cells.push(
          <circle
            key={`${r}-${c}`}
            cx={x0 + (c + 0.5) * cell}
            cy={y0 + (r + 0.5) * cell}
            r={cell * 0.3}
            className="fill-none stroke-fg-subtle"
            strokeWidth={0.8}
          />,
        );
      } else if ((r + c) % 2 === 0) {
        cells.push(
          <rect
            key={`${r}-${c}`}
            x={x0 + c * cell}
            y={y0 + r * cell}
            width={cell}
            height={cell}
            className="fill-fg-subtle"
          />,
        );
      }
    }
  }

  return (
    <svg
      viewBox="0 0 160 100"
      role="img"
      aria-label={`${sample.cameras === 1 ? "One camera" : `${sample.cameras} cameras`} viewing a ${rings ? "ring grid" : "chessboard"}`}
      className="size-full"
      preserveAspectRatio="xMidYMid slice"
    >
      <rect width={160} height={100} className="fill-raised" />
      {Array.from({ length: cameras }, (_, i) => (
        <g key={i}>
          <line
            x1={30}
            y1={camY(i)}
            x2={x0}
            y2={50 + (i - (cameras - 1) / 2) * 6}
            className="stroke-signal"
            strokeWidth={0.8}
            strokeDasharray="2 2.5"
            opacity={0.7}
          />
          <rect
            x={14}
            y={camY(i) - 6}
            width={18}
            height={12}
            rx={2.5}
            className="fill-surface stroke-signal"
            strokeWidth={1.2}
          />
          <circle cx={25} cy={camY(i)} r={3.2} className="fill-signal" />
        </g>
      ))}
      <rect
        x={x0}
        y={y0}
        width={w}
        height={h}
        className="fill-surface stroke-line-strong"
        strokeWidth={1}
      />
      {cells}
    </svg>
  );
}

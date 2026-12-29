import { Input } from "@vitavision/ui";
import { useState } from "react";
import type { LaserProjectDraft } from "../../api/generated/types";
import { PathField } from "../../components/PathField";
import { folderPattern } from "../dataset/datasetModel";
import {
  AXES,
  countText,
  isApexTable,
  isNotNumber,
  parseApexTable,
  typedPattern,
  withItem,
  type ApexText,
  type LaserCount,
  type LasersForm,
} from "./lasersModel";

const HEAD = "pr-2 pb-1 text-left text-[11px] font-medium text-fg-muted";

/** One row per camera: its laser images with how many match, and its
 * laser's apex. A table of apexes pasted into any apex field fills them
 * all. */
export function LasersTable({
  draft,
  form,
  counts,
  onChange,
}: {
  draft: LaserProjectDraft;
  form: LasersForm;
  counts: LaserCount[];
  onChange: (form: LasersForm) => void;
}) {
  const [problem, setProblem] = useState<string | null>(null);
  const ids = draft.cameras.map((c) => c.id);

  const paste = (text: string) => {
    const parsed = parseApexTable(text, ids);
    if ("problem" in parsed) {
      setProblem(parsed.problem);
      return;
    }
    setProblem(null);
    onChange({ ...form, apexes: parsed.value });
  };

  return (
    <div className="flex flex-col gap-1.5">
      <table className="w-full border-collapse">
        <thead>
          <tr>
            <th className={HEAD}>Camera</th>
            <th className={HEAD}>Laser images</th>
            <th className={HEAD}>Found</th>
            {AXES.map((axis) => (
              <th key={axis} className={HEAD}>
                Apex {axis}, mm
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {draft.cameras.map((camera, i) => {
            const images = form.images[i] ?? null;
            const pattern = images?.kind === "glob" ? images.pattern : "";
            const setPattern = (text: string) =>
              onChange({
                ...form,
                images: withItem(form.images, i, typedPattern(text)),
              });
            const count = counts[i];
            return (
              <tr key={camera.id}>
                <td className="py-0.5 pr-2 font-mono text-xs">{camera.id}</td>
                <td className="w-full py-0.5 pr-2">
                  <PathField
                    aria-label={`Laser images of ${camera.id}`}
                    kind="folder"
                    base={draft.data_root}
                    value={pattern}
                    placeholder={
                      images?.kind === "list"
                        ? `${images.paths.length} listed files`
                        : "a pattern, e.g. laser/*.png"
                    }
                    onValueChange={setPattern}
                    onPick={(folder) => setPattern(folderPattern(folder, pattern))}
                  />
                </td>
                <td className="py-0.5 pr-2 text-xs whitespace-nowrap tabular-nums">
                  {count && (
                    <span
                      data-testid={`found-${camera.id}`}
                      className={count.paired === 0 ? "text-warn" : "text-fg-muted"}
                    >
                      {countText(count)}
                    </span>
                  )}
                </td>
                {AXES.map((axis, a) => (
                  <td key={axis} className="py-0.5 pr-2">
                    <Input
                      aria-label={`Laser apex ${axis} of ${camera.id}, mm`}
                      inputMode="decimal"
                      aria-invalid={isNotNumber(form.apexes[i]?.[a] ?? "")}
                      className="w-20 font-mono text-xs"
                      value={form.apexes[i]?.[a] ?? ""}
                      onChange={(e) =>
                        onChange({
                          ...form,
                          apexes: withItem(
                            form.apexes,
                            i,
                            withItem(
                              form.apexes[i] ?? [],
                              a,
                              e.target.value,
                            ) as unknown as ApexText,
                          ),
                        })
                      }
                      onPaste={(e) => {
                        const text = e.clipboardData.getData("text");
                        if (!isApexTable(text)) return;
                        e.preventDefault();
                        paste(text);
                      }}
                    />
                  </td>
                ))}
              </tr>
            );
          })}
        </tbody>
      </table>
      <p className="text-xs text-fg-muted">
        The apex is the point a laser&apos;s fan of light spreads from, in its
        camera&apos;s frame: x right, y down, z forward. Paste a table (x y z, one row per
        camera) into any of its fields to fill them all.
      </p>
      {problem !== null && (
        <p role="alert" className="text-xs text-defect">
          {problem}
        </p>
      )}
    </div>
  );
}

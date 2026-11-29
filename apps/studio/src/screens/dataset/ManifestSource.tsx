import { Button, InfoHint } from "@vitavision/ui";
import { FileText, Info } from "lucide-react";
import type { ProjectView } from "../../api/generated/types";
import { dirnamePath, joinPath, relativePath } from "../../lib/paths";
import { useDraft } from "../../project/draftStore";
import { useProject } from "../../project/projectStore";

/** The panel's one quiet line when the manifest is a file of its own (a
 * hand-written `dataset.toml`): where it is, and the way to edit it here, an
 * editable copy in the project file. The file itself is never written. */
export function ManifestSource({ project }: { project: ProjectView }) {
  const manifest = useDraft((s) => s.manifest);
  const reference =
    typeof project.spec.dataset.manifest === "string"
      ? project.spec.dataset.manifest
      : null;
  if (manifest === null || reference === null) return null;
  const file = joinPath(project.dir, reference);
  const folder = dirnamePath(file);
  const where = relativePath(project.dir, folder);
  const name = reference.split("/").pop() ?? reference;
  const copy = () =>
    useProject.getState().save({
      ...project.spec,
      dataset: { root: relativePath(project.dir, folder), manifest },
    });
  return (
    <div className="flex min-w-0 items-center gap-2 border-b border-line px-3 py-2 text-xs text-fg-muted">
      <FileText aria-hidden className="size-3.5 shrink-0" />
      <span className="line-clamp-2 min-w-0 flex-1" title={file}>
        Uses <span className="font-mono text-fg">{name}</span> from{" "}
        {where === "." ? (
          "the project folder"
        ) : (
          <span className="font-mono">{where}</span>
        )}
      </span>
      <InfoHint icon={Info} label="About this manifest">
        The description is read from that file, which stays as it is. An editable copy
        puts it in the project file; the file is not changed.
      </InfoHint>
      <Button size="sm" variant="primary" onClick={() => void copy()}>
        Make editable copy
      </Button>
    </div>
  );
}

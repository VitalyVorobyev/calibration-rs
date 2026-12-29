import { Button, Dialog, ErrorBox, Field, Select } from "@vitavision/ui";
import { useState } from "react";
import { api, asStudioError } from "../../../api";
import type { RunRef } from "../../../api/generated/types";
import { PathField } from "../../../components/PathField";
import { joinPath } from "../../../lib/paths";
import { isImage, snapSets, type SnapCamera, type SnapSet } from "./matchImages";
import { loadObjectSnap, type Snap } from "./snapModel";

/** The images of `folder` and of the folders in it, relative to it. */
async function listImages(folder: string): Promise<string[]> {
  const { entries } = await api.listDir({ path: folder, show: "all" });
  const files = entries.filter((e) => e.kind === "file").map((e) => e.name);
  const inner = await Promise.all(
    entries
      .filter((e) => e.kind === "dir")
      .map(async (dir) => {
        const listing = await api.listDir({ path: dir.path, show: "all" });
        return listing.entries
          .filter((e) => e.kind === "file")
          .map((e) => `${dir.name}/${e.name}`);
      }),
  );
  return [...files, ...inner.flat()].filter(isImage);
}

/** Choose one laser image per camera of any object and measure them. A
 * folder fills the cameras in by their file names; each can be set by hand,
 * and one left empty takes no part. It stays open until the back end has
 * measured the snap. */
export function SnapDialog({
  run,
  cameras,
  onSnap,
  onClose,
}: {
  run: RunRef;
  cameras: readonly SnapCamera[];
  onSnap: (snap: Snap) => void;
  onClose: () => void;
}) {
  const [folder, setFolder] = useState("");
  /** The folder `sets` were read from. */
  const [source, setSource] = useState("");
  const [sets, setSets] = useState<SnapSet[]>([]);
  const [chosen, setChosen] = useState(0);
  /** Each camera's image, relative to `source` where it lies in it. */
  const [paths, setPaths] = useState<string[]>(() => cameras.map(() => ""));
  const [note, setNote] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const take = (set: SnapSet) => setPaths(set.files.map((file) => file ?? ""));

  const read = async (path: string) => {
    setFolder(path);
    setSource(path);
    setError(null);
    setNote(null);
    try {
      const images = await listImages(path);
      const found = snapSets(cameras, path, images);
      setSets(found);
      setChosen(0);
      if (found[0]) take(found[0]);
      else
        setNote(
          images.length === 0
            ? "No image in this folder."
            : `The names of its ${images.length} images do not say which camera took them: choose each camera's below.`,
        );
    } catch (e) {
      setSets([]);
      setError(asStudioError(e).message);
    }
  };

  const readTyped = () => {
    const path = folder.trim();
    if (path !== "" && path !== source) void read(path);
  };

  const images = paths.flatMap((path, camera) =>
    path.trim() === "" ? [] : [{ camera, path: joinPath(source, path.trim()) }],
  );
  const measure = async () => {
    setBusy(true);
    setError(null);
    try {
      onSnap(await loadObjectSnap(run, images));
    } catch (e) {
      setError(asStudioError(e).message);
      setBusy(false);
    }
  };

  return (
    <Dialog
      open
      onOpenChange={(open) => {
        if (!open) onClose();
      }}
      title="Open snap"
      description={`One laser image per camera of any object, measured with the calibration of ${run.id}. Nothing is stored.`}
      className="w-[min(40rem,calc(100vw-2rem))]"
      footer={
        <>
          <Button variant="ghost" onClick={onClose}>
            Cancel
          </Button>
          <Button
            variant="primary"
            disabled={busy || images.length === 0}
            onClick={() => void measure()}
          >
            {busy ? "Measuring…" : "Measure"}
          </Button>
        </>
      }
    >
      <div className="mt-4 flex flex-col gap-3">
        <Field label="Folder" as="group">
          {/* A folder typed in is read on Enter or when the field is left. */}
          <div
            onKeyDown={(e) => {
              if (e.key === "Enter" && e.target instanceof HTMLInputElement) readTyped();
            }}
            onBlur={(e) => {
              if (e.target instanceof HTMLInputElement) readTyped();
            }}
          >
            <PathField
              aria-label="Snap folder"
              kind="folder"
              value={folder}
              onValueChange={setFolder}
              onPick={(path) => void read(path)}
            />
          </div>
        </Field>
        {sets.length > 1 && (
          <Field label="Snap">
            <Select
              value={String(chosen)}
              options={sets.map((set, i) => ({
                value: String(i),
                label: `${set.name || "unnamed"} (${set.files.filter(Boolean).length} of ${cameras.length} cameras)`,
              }))}
              onValueChange={(value) => {
                setChosen(Number(value));
                take(sets[Number(value)]!);
              }}
            />
          </Field>
        )}
        {note && (
          <p role="status" className="text-xs text-fg-muted">
            {note}
          </p>
        )}
        <div className="grid grid-cols-[auto_minmax(0,1fr)] items-center gap-x-3 gap-y-1.5">
          {cameras.map((camera, i) => (
            <div key={camera.id} className="contents">
              <span className="font-mono text-xs">{camera.id}</span>
              <PathField
                aria-label={`Laser image of ${camera.id}`}
                kind="file"
                placeholder="no image"
                base={source || undefined}
                value={paths[i] ?? ""}
                onValueChange={(value) =>
                  setPaths(paths.map((path, j) => (j === i ? value : path)))
                }
              />
            </div>
          ))}
        </div>
        {error !== null && <ErrorBox>{error}</ErrorBox>}
      </div>
    </Dialog>
  );
}

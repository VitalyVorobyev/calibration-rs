import type { FieldMessages } from "@vitavision/forms";
import type { ReactNode } from "react";
import { diffPaths } from "@vitavision/forms";
import {
  Badge,
  Button,
  Field,
  IconButton,
  InfoHint,
  Input,
  NumberInput,
  Switch,
} from "@vitavision/ui";
import { ArrowDown, ArrowUp, Copy, Plus, RotateCcw, Trash2 } from "lucide-react";
import type { CameraSource, ProjectViews } from "../../api/generated/types";
import { ImagePatternField } from "./ImagePatternField";
import { nextCameraId, duplicateCamera, newCamera, move } from "./camerasModel";
import { patternMatch } from "./datasetModel";
import { TileSplit } from "./TileSplit";
import { tileGroups } from "./tilesModel";

/** The manifest's cameras as cards: the id in the card's header with its
 * actions (icon buttons), where its images are (with what the pattern
 * matches now), the split of its image into tiles (on the first camera of
 * the tiles) and its crop region, laser frames for the
 * workflows that use them. Cameras are added, duplicated (the next id, its
 * pattern following), moved and removed; a card edited from the saved
 * version says so and resets. Messages on any field of a card show under
 * it: the form cannot place them on a card it did not draw. */
export function CamerasEditor({
  cameras,
  baseline,
  onChange,
  views,
  dataRoot,
  laser,
  disabled,
  messages,
}: {
  cameras: CameraSource[];
  /** The saved cameras, to mark what changed. */
  baseline: CameraSource[] | null;
  onChange: (next: CameraSource[]) => void;
  views: ProjectViews | null;
  dataRoot: string;
  /** Whether the workflow uses laser frames. */
  laser: boolean;
  disabled: boolean;
  messages: FieldMessages;
}) {
  const set = (i: number, camera: CameraSource) =>
    onChange(cameras.map((c, j) => (j === i ? camera : c)));
  // The tile row sits on the first camera of each image's tiles.
  const groupFirsts = new Set(tileGroups(cameras).map((g) => g.indices[0]));
  const listMessage = messages["cameras"];
  const listText = typeof listMessage === "string" ? listMessage : listMessage?.text;

  return (
    <div className="flex flex-col gap-2">
      {listText && (
        <p role="alert" className="text-xs text-defect">
          {listText}
        </p>
      )}
      {cameras.map((camera, i) => {
        const saved = baseline?.[i];
        const changed = saved === undefined ? "new" : diffPaths(camera, saved).length > 0;
        const idMessage = fieldMessage(messages, `cameras.${i}.id`);
        return (
          // A camera is its place in the list: renaming it keeps the focus.
          <section
            // oxlint-disable-next-line react/no-array-index-key
            key={i}
            aria-label={`Camera ${camera.id || i + 1}`}
            className="flex flex-col gap-2.5 rounded-control border border-line bg-surface p-2.5"
            data-changed={changed === false ? undefined : ""}
          >
            <header className="flex items-center gap-1">
              <Input
                aria-label="Camera id"
                value={camera.id}
                disabled={disabled}
                className="min-w-0 flex-1 font-mono"
                aria-invalid={"error" in idMessage ? true : undefined}
                onChange={(e) => set(i, { ...camera, id: e.target.value })}
              />
              {changed === "new" && <Badge tone="info">new</Badge>}
              {changed === true && <Badge tone="info">changed</Badge>}
              <span className="flex shrink-0 items-center">
                {changed === true && saved && (
                  <IconButton
                    label={`Reset camera ${camera.id}`}
                    hint="Back to the saved camera"
                    icon={<RotateCcw />}
                    disabled={disabled}
                    onClick={() => set(i, saved)}
                  />
                )}
                <IconButton
                  label={`Move ${camera.id} up`}
                  icon={<ArrowUp />}
                  disabled={disabled || i === 0}
                  onClick={() => onChange(move(cameras, i, -1))}
                />
                <IconButton
                  label={`Move ${camera.id} down`}
                  icon={<ArrowDown />}
                  disabled={disabled || i === cameras.length - 1}
                  onClick={() => onChange(move(cameras, i, 1))}
                />
                <IconButton
                  label={`Duplicate ${camera.id}`}
                  hint="With the next camera id"
                  icon={<Copy />}
                  disabled={disabled}
                  onClick={() =>
                    onChange([
                      ...cameras.slice(0, i + 1),
                      duplicateCamera(camera, cameras),
                      ...cameras.slice(i + 1),
                    ])
                  }
                />
                <IconButton
                  label={`Remove ${camera.id}`}
                  icon={<Trash2 />}
                  disabled={disabled || cameras.length === 1}
                  onClick={() => onChange(cameras.filter((_, j) => j !== i))}
                />
              </span>
            </header>
            {"error" in idMessage && (
              <p role="alert" className="-mt-1.5 text-xs text-defect">
                {idMessage.error}
              </p>
            )}

            <Field
              as="group"
              label="Images"
              {...fieldMessage(messages, `cameras.${i}.images`)}
            >
              <ImagePatternField
                label={`Camera ${camera.id} images`}
                value={camera.images}
                dataRoot={dataRoot}
                disabled={disabled}
                match={views ? patternMatch(views, i) : null}
                onChange={(images) => set(i, { ...camera, images })}
              />
            </Field>

            {groupFirsts.has(i) && (
              <TileSplit
                cameras={cameras}
                index={i}
                views={views}
                dataRoot={dataRoot}
                disabled={disabled}
                onChange={onChange}
              />
            )}

            <div className="flex items-center gap-1.5">
              <Switch
                checked={camera.roi_xywh != null}
                disabled={disabled}
                label="Crop to a region"
                onCheckedChange={(on) => {
                  const { roi_xywh: _drop, ...rest } = camera;
                  set(i, on ? { ...rest, roi_xywh: [0, 0, 100, 100] } : rest);
                }}
              />
              <InfoHint>
                For tiled strips: only this region of each image is used.
              </InfoHint>
            </div>
            {camera.roi_xywh != null && (
              <Field
                as="group"
                label="Region (x, y, width, height)"
                {...fieldMessage(messages, `cameras.${i}.roi_xywh`)}
              >
                <div className="grid grid-cols-4 gap-1.5">
                  {(["x", "y", "width", "height"] as const).map((name, k) => (
                    <NumberInput
                      key={name}
                      aria-label={`Camera ${camera.id} region ${name}`}
                      unit="px"
                      min={0}
                      disabled={disabled}
                      value={camera.roi_xywh![k]}
                      onValueChange={(v) => {
                        const roi = [...camera.roi_xywh!] as [
                          number,
                          number,
                          number,
                          number,
                        ];
                        roi[k] = v;
                        set(i, { ...camera, roi_xywh: roi });
                      }}
                    />
                  ))}
                </div>
              </Field>
            )}

            {laser && (
              <>
                <div className="flex items-center gap-1.5">
                  <Switch
                    checked={camera.laser_images != null}
                    disabled={disabled}
                    label="Laser frames"
                    onCheckedChange={(on) => {
                      const { laser_images: _drop, ...rest } = camera;
                      set(
                        i,
                        on
                          ? {
                              ...rest,
                              laser_images: {
                                kind: "glob",
                                pattern: `${camera.id}_laser/*.png`,
                              },
                            }
                          : rest,
                      );
                    }}
                  />
                  <InfoHint>
                    One image a view with the laser line on, from this camera.
                  </InfoHint>
                </div>
                {camera.laser_images != null && (
                  <Field
                    as="group"
                    label="Laser images"
                    {...fieldMessage(messages, `cameras.${i}.laser_images`)}
                  >
                    <ImagePatternField
                      label={`Camera ${camera.id} laser images`}
                      value={camera.laser_images}
                      dataRoot={dataRoot}
                      disabled={disabled}
                      onChange={(laser_images) => set(i, { ...camera, laser_images })}
                    />
                  </Field>
                )}
              </>
            )}
          </section>
        );
      })}
      <Button
        size="sm"
        variant="secondary"
        disabled={disabled}
        className="self-start"
        onClick={() => onChange([...cameras, newCamera(nextCameraId(cameras))])}
      >
        <Plus aria-hidden className="size-3.5" />
        Add a camera
      </Button>
    </div>
  );
}

type Message = { error: string } | { description: ReactNode } | Record<string, never>;

/** The message on `path` as the props a `Field` takes: an error in its
 * error slot (announced, in the defect colour), a warning under the label
 * in the warn colour. */
function fieldMessage(messages: FieldMessages, path: string): Message {
  const m = messages[path];
  if (m === undefined) return {};
  const message = typeof m === "string" ? { severity: "error", text: m } : m;
  return message.severity === "error"
    ? { error: message.text }
    : { description: <span className="text-warn">{message.text}</span> };
}

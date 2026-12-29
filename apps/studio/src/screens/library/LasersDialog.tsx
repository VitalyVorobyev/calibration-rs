import {
  Button,
  Callout,
  Checkbox,
  Dialog,
  ErrorBox,
  Field,
  SkeletonRows,
  toast,
} from "@vitavision/ui";
import { useEffect, useMemo, useState } from "react";
import { useNavigate } from "react-router";
import { api, asStudioError } from "../../api";
import type { LaserProjectDraft } from "../../api/generated/types";
import { PathField } from "../../components/PathField";
import { useProjectDialog } from "../../project/dialogs";
import { inlineManifest } from "../../project/projectModel";
import { useProject } from "../../project/projectStore";
import { useProjectViews } from "../../project/useProjectViews";
import { useReadOnly } from "../../session/jobs";
import { placePath } from "../../shell/screens";
import { LasersTable } from "./LasersTable";
import {
  inDataFolder,
  laserCount,
  lasersForm,
  lasersSpec,
  missing,
  needsApexes,
  type LasersForm,
} from "./lasersModel";

/** Calibrate the lasers of a rig hand-eye run: the project of its second
 * stage as the back end drafts it (`draft_laser_project`), with the laser
 * images it found and the lasers' apexes to fill in. Nothing is written
 * until Create, which opens the new project on Calibrate. */
export function LasersDialog({ dir, run }: { dir: string; run: string }) {
  const close = useProjectDialog((s) => s.close);
  const navigate = useNavigate();
  const readOnly = useReadOnly();
  const [draft, setDraft] = useState<LaserProjectDraft | null>(null);
  const [form, setForm] = useState<LasersForm | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [creating, setCreating] = useState(false);

  useEffect(() => {
    let live = true;
    api.draftLaserProject({ dir, run }).then(
      (answer) => {
        if (!live) return;
        setDraft(answer);
        setForm(lasersForm(answer));
      },
      (e: unknown) => live && setError(asStudioError(e).message),
    );
    return () => {
      live = false;
    };
  }, [dir, run]);

  const spec = useMemo(
    () => (draft && form ? lasersSpec(draft, form) : null),
    [draft, form],
  );
  const refused = draft?.refused ?? null;
  const views = useProjectViews(
    draft?.data_root ?? null,
    spec && inDataFolder(spec),
    spec !== null && refused === null,
  );
  const counts =
    draft && form
      ? draft.cameras.map((_, i) => laserCount(draft, form, views.data, i))
      : [];
  const lacking = draft && form ? missing(draft, form, counts) : null;
  const blocked = lacking ?? (views.loading ? "Checking the images…" : null);
  // What a run would refuse; an incomplete form is said by `lacking`.
  const messages = blocked === null ? (views.data?.messages ?? []) : [];

  const create = async () => {
    if (!form || !spec) return;
    setCreating(true);
    setError(null);
    const project = form.dir.trim();
    const ok = await useProject.getState().create(project, spec);
    setCreating(false);
    if (!ok) {
      // Said here, not by the shell's strip over the screens.
      setError(
        useProject.getState().error?.message ?? "The project could not be created.",
      );
      useProject.getState().clearError();
      return;
    }
    toast({ title: "Project created", description: project, tone: "success" });
    close();
    void navigate(
      placePath({
        screen: "calibrate",
        tab: null,
        project: useProject.getState().project?.dir ?? project,
        run: null,
      }),
    );
  };

  const margin = draft && inlineManifest(draft.spec)?.laser?.target_margin_m;
  const limits = draft?.spec.quality;

  return (
    <Dialog
      open
      onOpenChange={(open) => {
        if (!open) close();
      }}
      title="Calibrate lasers"
      description={`A new project that fits each camera's laser over ${run}, which stays as it is. Nothing is written until you create it.`}
      className="w-[min(60rem,calc(100vw-2rem))]"
      footer={
        <>
          {refused === null && blocked !== null && (
            <p role="status" className="mr-auto self-center text-xs text-fg-muted">
              {blocked}
            </p>
          )}
          <Button variant="ghost" onClick={close}>
            Cancel
          </Button>
          <Button
            variant="primary"
            disabled={
              readOnly || creating || !spec || refused !== null || blocked !== null
            }
            title={blocked ?? undefined}
            onClick={() => void create()}
          >
            {creating ? "Creating…" : "Create project"}
          </Button>
        </>
      }
    >
      <div className="mt-4 flex flex-col gap-4">
        {!draft && error === null && <SkeletonRows rows={4} />}
        {draft && refused !== null && (
          <Callout tone="error" title={`${run} cannot carry laser planes`}>
            {refused} In this app: open the project of {run}, state the cover&apos;s laser
            scatter surface in it, run it again, and calibrate the lasers from the new
            run.
          </Callout>
        )}
        {draft && form && refused === null && (
          <>
            <Field label="Project folder" as="group">
              <PathField
                aria-label="Project folder"
                kind="folder"
                value={form.dir}
                onValueChange={(value) => setForm({ ...form, dir: value })}
              />
            </Field>
            <LasersTable draft={draft} form={form} counts={counts} onChange={setForm} />
            <Checkbox
              checked={form.bend}
              onCheckedChange={(bend) => setForm({ ...form, bend })}
              label="Lines may be arcs"
              description="A laser line on a flat target that is slightly curved is fitted with one bend per laser. Needs the apexes."
            />
            <Checkbox
              checked={form.bend && form.shape}
              disabled={!form.bend}
              onCheckedChange={(shape) => setForm({ ...form, shape })}
              label="Correct each line's fine shape too"
              description="Takes away waves along a line that repeat in every view, a few hundredths of a millimetre. Needs at least three lines across every part of a laser's fan, and is valid for these cameras and lasers only."
            />
            <p className="text-xs text-fg-muted">
              {draft.laser_scatter === "pattern" &&
                "The run's target has a cover and the lines scatter on the pattern under it, so the apexes are needed. "}
              {draft.laser_scatter === "cover_top" &&
                "The run's target has a cover and the lines scatter on its top. "}
              {!needsApexes(draft, form) && "Without a bend the apexes are optional. "}
              {margin != null &&
                `Laser points more than ${margin * 1000} mm outside the pattern are left out. `}
              {limits?.laser_crossing_warn_m != null &&
                limits.laser_crossing_fail_m != null &&
                `Where two laser lines cross, a median distance over ${limits.laser_crossing_warn_m * 1000} mm is a warning, over ${limits.laser_crossing_fail_m * 1000} mm a failure. `}
              These and every other setting can be changed in the new project.
            </p>
            {messages.length > 0 && (
              <Callout tone="warning" title="A run would refuse this">
                <ul className="flex flex-col gap-1">
                  {messages.map((m) => (
                    <li key={m.message}>{m.message}</li>
                  ))}
                </ul>
              </Callout>
            )}
            {views.error && <ErrorBox>{views.error.message}</ErrorBox>}
          </>
        )}
        {error !== null && <ErrorBox>{error}</ErrorBox>}
      </div>
    </Dialog>
  );
}

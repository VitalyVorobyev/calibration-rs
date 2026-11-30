/** The read-only demo's transport: no back end, only the replies a real
 * server gave, recorded under `demo-data/` next to the page
 * (`e2e/demo/record.spec.ts` records them; `bun run build:demo` copies them
 * in).
 *
 * - A command is `demo-data/cmd/<name>/<key>.json`, `<key>` the hash of its
 *   argument object (`demoKey.ts`); the file holds `{ "reply": … }`, or
 *   `{ "error": <StudioError> }` for a call the server refused.
 * - A resource is `demo-data/r/<name>/<key>` (`.html` for a report), the
 *   bytes the server sent.
 * - A command that writes or starts a job, and any call nobody recorded,
 *   rejects with `unknown_command` saying the demo does not offer it.
 * - The event stream is open and silent: nothing ever happens in the demo.
 *
 * All URLs are relative to the page's base (`./` in the demo build), so the
 * demo works from any sub-path. */
import type { Commands, Jobs } from "../generated/client";
import { asStudioError, StudioError, type Transport } from "../transport";
import { commandFile, resourceFile } from "./demoKey";

/** The folder of the recorded replies, relative to the page. */
export const DEMO_DATA = `${import.meta.env.BASE_URL}demo-data/`;

/** What the demo never does: every command that writes, and every job. */
export const DEMO_WRITES = [
  "add_root",
  "remove_root",
  "forget_recent",
  "create_project",
  "save_project",
  "set_run_notes",
  "delete_run",
  "import_export",
  "set_project_seed",
  "export_seed",
  "detect_preview",
  "cancel_job",
  "fetch_sample",
  "calibrate",
  "disparity",
  "detect_all",
] as const satisfies readonly (keyof Commands | keyof Jobs)[];

const WRITES = new Set<string>(DEMO_WRITES);

/** The demo's refusal of `name`. */
export function unavailable(name: string): StudioError {
  return new StudioError({
    kind: "unknown_command",
    message: `Not available in the read-only demo (${name}): install Calibration Studio to run, edit or detect.`,
  });
}

/** One recorded reply: the reply, or the server's refusal. */
type Recorded = { reply: unknown } | { error: unknown };

export const staticTransport: Transport = {
  async invoke(name, args) {
    if (WRITES.has(name)) throw unavailable(name);
    let response: Response;
    try {
      response = await fetch(`${DEMO_DATA}${commandFile(name, args)}`);
    } catch (e) {
      const error = asStudioError(e);
      error.network = true;
      throw error;
    }
    if (!response.ok) throw unavailable(name);
    let recorded: Recorded;
    try {
      recorded = (await response.json()) as Recorded;
    } catch {
      // A host's own page for a missing file, not a recording.
      throw unavailable(name);
    }
    if ("error" in recorded) throw asStudioError(recorded.error);
    return recorded.reply;
  },

  subscribe(_onEvent, _after, onStatus) {
    onStatus?.(true);
    return { ready: Promise.resolve(), close: () => undefined };
  },

  resourceUrl: (name, query) => `${DEMO_DATA}${resourceFile(name, query)}`,
};

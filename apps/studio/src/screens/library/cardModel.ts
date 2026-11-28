/** What a Library card says, as pure rules over the wire types: where a
 * sample lives once downloaded, the facts on its card, and the facts on a
 * project's. The cards only draw them. */
import type { ProjectEntry, RootFolder, SampleInfo } from "../../api/generated/types";
import { fixed } from "../../lib/format";
import { exportKindLabel } from "../../store/exportKind";
import { dateOf, type ProjectRow } from "./libraryModel";

function norm(path: string): string {
  return path.replace(/\\/g, "/").replace(/\/+$/, "");
}

/** The folder of the downloaded sample `id`: the scanned project named
 * `id` inside the samples' folder, else `null` (not downloaded yet). */
export function downloadedSampleDir(
  id: string,
  projects: readonly ProjectEntry[],
  roots: readonly RootFolder[],
): string | null {
  const samples = roots.find((r) => r.samples);
  if (!samples) return null;
  const want = `${norm(samples.path)}/${id}`;
  return projects.find((p) => norm(p.dir) === want)?.dir ?? null;
}

/** The facts on a sample's card, besides its title and description. */
export function sampleFacts(sample: SampleInfo): string[] {
  const facts = [exportKindLabel(sample.topology)];
  facts.push(sample.cameras === 1 ? "1 camera" : `${sample.cameras} cameras`);
  if (sample.robot) facts.push("robot poses");
  if (sample.laser) facts.push("laser");
  return facts;
}

/** The licence as a card says it: `NOASSERTION` is "no licence stated". */
export function licenceLabel(licence: string): string {
  return licence === "NOASSERTION" ? "no licence stated" : licence;
}

/** The line under a project's name: its device, else where it is. */
export function projectSubtitle(row: ProjectRow, relativeDir: string): string {
  const device = row.entry.device;
  if (!device) {
    // A folder outside the user's roots (the samples') is named, not
    // spelled out as a long absolute path.
    const absolute = relativeDir.startsWith("/") || /^[A-Za-z]:\//.test(relativeDir);
    return absolute ? (relativeDir.split("/").pop() ?? relativeDir) : relativeDir;
  }
  const label = device.label ?? device.id;
  return device.product ? `${device.product} · ${label}` : label;
}

/** The facts on a project's card: workflow, runs and when. */
export function projectFacts(row: ProjectRow): string[] {
  const facts = [
    row.entry.topology ? exportKindLabel(row.entry.topology) : "manifest unreadable",
  ];
  const runs = row.entry.runs.length;
  facts.push(runs === 0 ? "no run" : runs === 1 ? "1 run" : `${runs} runs`);
  if (row.updated !== null) facts.push(`updated ${dateOf(row.updated)}`);
  return facts;
}

/** The RMS of a project's latest run as its card writes it. */
export function rmsText(rms: number | null): string | null {
  return rms === null ? null : `${fixed(rms, 3)} px`;
}

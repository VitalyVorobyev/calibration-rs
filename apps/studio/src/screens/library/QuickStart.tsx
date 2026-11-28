import { Badge, Button, Callout, Disclosure, Progress, Tooltip } from "@vitavision/ui";
import { Download, Loader2 } from "lucide-react";
import { Thumb } from "../../components/ViewMatrix/Thumb";
import type { SampleInfo } from "../../api/generated/types";
import { useLibraryScan } from "../../project/useLibraryScan";
import { useReadOnly } from "../../session/jobs";
import { useSession } from "../../session/session";
import { downloadedSampleDir, licenceLabel, sampleFacts } from "./cardModel";
import { LibraryCard } from "./LibraryCard";
import { SampleSchematic } from "./SampleSchematic";
import { useOpenSample, type OpenSample } from "./useOpenSample";

/** The Quick Start samples a back end can fetch, as cards: each opens as a
 * project of its own (downloaded on first use) and lands on its Dataset
 * screen. */
export function QuickStart({
  samples,
  collapsed = false,
}: {
  samples: readonly SampleInfo[];
  /** Folded away (a library that has projects does not need them in view). */
  collapsed?: boolean;
}) {
  const opening = useOpenSample();
  const scan = useLibraryScan();
  const roots = useSession((s) => (s.status.kind === "ready" ? s.status.info.roots : []));
  if (samples.length === 0) return null;
  const projects = scan.data?.projects ?? [];
  const grid = (
    <ul className="grid grid-cols-[repeat(auto-fill,minmax(15rem,1fr))] gap-3">
      {samples.map((sample) => {
        const dir = downloadedSampleDir(sample.id, projects, roots);
        return (
          <li key={sample.id} className="min-w-0">
            <SampleCard
              sample={sample}
              dir={dir}
              preview={dir === null ? null : (scan.data?.previews?.[dir] ?? null)}
              opening={opening}
            />
          </li>
        );
      })}
    </ul>
  );
  if (collapsed) {
    return (
      <Disclosure summary="Quick start samples" count={samples.length}>
        <div className="pt-2">{grid}</div>
      </Disclosure>
    );
  }
  return (
    <section aria-labelledby="samples-title" className="flex flex-col gap-2">
      <h2
        id="samples-title"
        className="text-[10px] font-semibold tracking-wider text-fg-muted uppercase"
      >
        Quick start
      </h2>
      {grid}
    </section>
  );
}

function SampleCard({
  sample,
  dir,
  preview,
  opening,
}: {
  sample: SampleInfo;
  /** The sample's project folder once downloaded. */
  dir: string | null;
  preview: string | null;
  opening: OpenSample;
}) {
  const readOnly = useReadOnly();
  const busy = opening.pending === sample.id;
  const error = opening.errors[sample.id];
  const downloaded = dir !== null;
  return (
    <LibraryCard
      media={
        preview ? <Thumb path={preview} max={320} /> : <SampleSchematic sample={sample} />
      }
      badge={downloaded ? <Badge tone="normal">Downloaded</Badge> : undefined}
      title={sample.title}
      subtitle={<span className="line-clamp-3">{sample.description}</span>}
      facts={[...sampleFacts(sample), licenceLabel(sample.licence)]}
      footer={
        <>
          {busy && (
            <Progress
              aria-label={downloaded ? "Opening the sample" : "Downloading the sample"}
            />
          )}
          {error && (
            <Callout tone="error" title="The sample did not open">
              {error}
            </Callout>
          )}
          <Tooltip
            content={
              downloaded
                ? "Open it as a project"
                : "Download the images from their publisher, then open it as a project"
            }
          >
            <Button
              size="sm"
              variant="primary"
              disabled={readOnly || opening.pending !== null}
              aria-busy={busy}
              aria-label={`${downloaded ? "Open" : "Download and open"} ${sample.title}`}
              onClick={() => void opening.open(sample.id, dir)}
            >
              {busy ? (
                <Loader2 aria-hidden className="size-3.5 animate-spin" />
              ) : (
                !downloaded && <Download aria-hidden className="size-3.5" />
              )}
              {busy
                ? downloaded
                  ? "Opening…"
                  : "Downloading…"
                : downloaded
                  ? "Open"
                  : "Download & open"}
            </Button>
          </Tooltip>
        </>
      }
    />
  );
}

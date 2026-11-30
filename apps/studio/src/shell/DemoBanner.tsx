import { Callout } from "@vitavision/ui";
import { useEffect, useState } from "react";
import { demoInfo, isDemo, type DemoInfo } from "../api";

/** Where Calibration Studio is installed from. */
const RELEASES = "https://github.com/VitalyVorobyev/calibration-rs/releases";

const LINK = "text-signal underline-offset-2 hover:underline";

/** The strip under the header in the read-only demo: what it shows, where
 * the app is installed from, and whose images these are. Nothing outside
 * the demo. */
export function DemoBanner() {
  const [info, setInfo] = useState<DemoInfo | null>(null);
  useEffect(() => {
    if (!isDemo()) return;
    demoInfo().then(setInfo, () => setInfo(null));
  }, []);
  if (!isDemo()) return null;
  const sample = info?.sample;
  return (
    <Callout tone="info" className="mx-3 mt-1 mb-2">
      <span className="inline-flex flex-wrap items-baseline gap-x-1.5">
        <strong className="font-semibold text-fg">
          Read-only demo{sample ? ` on ${sample.title}` : ""}.
        </strong>
        <span>
          Running, editing and detecting need the app:{" "}
          <a className={LINK} href={RELEASES} target="_blank" rel="noreferrer">
            install Calibration Studio
          </a>
          .
        </span>
        {sample && (
          <span className="text-fg-muted">
            Images:{" "}
            <a className={LINK} href={sample.source_url} target="_blank" rel="noreferrer">
              {sample.citation}
            </a>{" "}
            ({sample.licence}).
          </span>
        )}
        {info?.note && <span className="text-fg-muted">{info.note}</span>}
      </span>
    </Callout>
  );
}

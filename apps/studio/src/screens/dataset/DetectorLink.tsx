import { Link, useLocation } from "react-router";
import { parsePlace, placePath, screenPlace } from "../../shell/screens";
import { useInspectorTab } from "../detect/inspectorTab";
import type { DraftMessage } from "./datasetModel";

/** Under the target: the way to the detector settings, which the Detect
 * screen edits (where they can be tried on an image), and the library's
 * problems with them, which no field of this form shows. */
export function DetectorLink({ messages }: { messages: readonly DraftMessage[] }) {
  const location = useLocation();
  const to = placePath(
    screenPlace("detect", parsePlace(location.pathname, location.search)),
  );
  return (
    <div className="mt-3 flex flex-col gap-1.5 text-xs">
      {messages.length > 0 && (
        <ul
          aria-label="Problems with the detector settings"
          className="flex flex-col gap-1.5 rounded-control border border-defect/30 bg-defect/8 p-2.5"
        >
          {messages.map((m) => (
            <li key={m.text} className="flex gap-2 text-fg">
              <span
                aria-hidden
                className="mt-1.5 size-1.5 shrink-0 rounded-full bg-defect"
              />
              <span className="min-w-0 break-words">{m.text}</span>
            </li>
          ))}
        </ul>
      )}
      <Link
        className="self-start text-signal underline-offset-2 hover:underline"
        to={to}
        onClick={() => useInspectorTab.getState().setTab("detector")}
      >
        Detection settings →
      </Link>
    </div>
  );
}

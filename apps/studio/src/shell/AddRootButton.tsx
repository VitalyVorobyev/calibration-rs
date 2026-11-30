/** "Add folder…": the desktop's one act of granting a folder — the native
 * dialog, then `add_root`. Shown only where the roots can change and a
 * native dialog exists (the desktop app); a server's roots are its own. */
import { Button, Tooltip } from "@vitavision/ui";
import { FolderPlus } from "lucide-react";
import { useState } from "react";
import { api, hasNativeFolderDialog, pickNativeFolder } from "../api";
import { useSession } from "../session/session";

export function AddRootButton({
  onAdded,
  hint,
  variant = "primary",
}: {
  /** Called with the root as the back end now names it. */
  onAdded?: (root: string) => void;
  /** What adding a folder does, as the button's tooltip. */
  hint?: string;
  variant?: "primary" | "secondary";
}) {
  const editable = useSession(
    (s) => s.status.kind === "ready" && s.status.info.roots_editable,
  );
  const setInfo = useSession((s) => s.setInfo);
  const [error, setError] = useState<string | null>(null);
  if (!editable || !hasNativeFolderDialog()) return null;

  const add = async () => {
    try {
      const path = await pickNativeFolder();
      if (path === null) return;
      const status = useSession.getState().status;
      const before = new Set(
        status.kind === "ready" ? status.info.roots.map((r) => r.path) : [],
      );
      const info = await api.addRoot({ path });
      setInfo(info);
      setError(null);
      // The back end names the root canonically (symbolic links resolved);
      // a folder already a root is that root.
      const added = info.roots.find((r) => !before.has(r.path))?.path ?? path;
      onAdded?.(added);
    } catch (e) {
      setError(String(e));
    }
  };

  const button = (
    <Button variant={variant} size="sm" onClick={() => void add()}>
      <FolderPlus aria-hidden className="size-3.5" />
      Add folder…
    </Button>
  );
  return (
    <span className="flex flex-col items-start gap-1">
      {hint ? <Tooltip content={hint}>{button}</Tooltip> : button}
      {error && <span className="text-[11px] text-defect">{error}</span>}
    </span>
  );
}

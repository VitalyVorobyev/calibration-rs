/** Opening a Quick Start sample from its card: one at a time, with the
 * card that is working marked pending and a failure kept for its card. On
 * success the sample is the open project and the app is on its Dataset
 * screen. */
import { useCallback, useState } from "react";
import { useNavigate } from "react-router";
import { openSample } from "../../project/projectActions";
import { placePath } from "../../shell/screens";

export interface OpenSample {
  /** The id being fetched or opened, if any. */
  pending: string | null;
  /** The failure of each sample's last try, by id. */
  errors: Readonly<Record<string, string>>;
  /** Open sample `id`; `dir` is its folder when it is downloaded already. */
  open: (id: string, dir: string | null) => Promise<void>;
}

export function useOpenSample(): OpenSample {
  const navigate = useNavigate();
  const [pending, setPending] = useState<string | null>(null);
  const [errors, setErrors] = useState<Record<string, string>>({});
  const open = useCallback(
    async (id: string, dir: string | null) => {
      setPending(id);
      setErrors((e) => Object.fromEntries(Object.entries(e).filter(([k]) => k !== id)));
      const opened = await openSample(id, dir);
      setPending(null);
      if ("error" in opened) {
        setErrors((e) => ({ ...e, [id]: opened.error }));
        return;
      }
      void navigate(
        placePath({ screen: "dataset", tab: null, project: opened.dir, run: null }),
      );
    },
    [navigate],
  );
  return { pending, errors, open };
}

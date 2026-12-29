/** The scene's place in the address beside its project and run: `view` (the
 * selected target pose) and `laser=1` (the laser points are shown), so a
 * link opens the points of one view. The view is written while the layer is
 * on; without it the address stays as short as the other tabs'. */
import { useEffect } from "react";
import { useLocation, useNavigate } from "react-router";
import { parsePlace, placePath } from "../../../shell/screens";
import { useStore } from "../../../store";

const LASER = "laser";
const VIEW = "view";

/** The query that opens the laser points of `view` (of the selected view
 * without one) on the scene of the place at `pathname` and `search`. */
export function laserPointsPath(pathname: string, search: string, view?: number): string {
  const path = placePath({ ...parsePlace(pathname, search), tab: "scene" });
  const query = new URLSearchParams({ [LASER]: "1" });
  if (view !== undefined) query.set(VIEW, String(view));
  return `${path}${path.includes("?") ? "&" : "?"}${query}`;
}

/** The view a query names; `null` for none or not a number. */
export function viewParam(search: string): number | null {
  const text = new URLSearchParams(search).get(VIEW) ?? "";
  return /^\d{1,6}$/.test(text) ? Number(text) : null;
}

/** Whether the address shows the laser points, and what turns them on and
 * off. `views` is how many the shown run has. */
export function useSceneAddress(views: number): {
  laser: boolean;
  setLaser: (on: boolean) => void;
} {
  const { pathname, search } = useLocation();
  const navigate = useNavigate();
  const laser = new URLSearchParams(search).get(LASER) === "1";
  const named = viewParam(search);
  const run = useStore((s) => s.run?.id ?? null);
  const pose = useStore((s) => s.selectedPose);
  // The address and the shown run may differ while a run opens.
  const settled = run !== null && parsePlace(pathname, search).run === run;

  // Address → view. Before the other direction, which reads the store as
  // this left it.
  useEffect(() => {
    if (!settled || named === null || named >= views) return;
    const { selectedPose, setSelectedPose } = useStore.getState();
    if (named !== selectedPose) setSelectedPose(named, "A");
    // Only a change of the address's view or run acts.
    // oxlint-disable-next-line react-hooks/exhaustive-deps
  }, [settled, run, named]);

  // View → address.
  useEffect(() => {
    const { selectedPose } = useStore.getState();
    if (!settled || !laser || named === selectedPose) return;
    const params = new URLSearchParams(search);
    params.set(VIEW, String(selectedPose));
    void navigate({ pathname, search: `?${params}` }, { replace: true });
  }, [settled, laser, named, pose, pathname, search, navigate]);

  const setLaser = (on: boolean) => {
    const params = new URLSearchParams(search);
    if (on) params.set(LASER, "1");
    else {
      params.delete(LASER);
      params.delete(VIEW);
    }
    void navigate(
      { pathname, search: params.size > 0 ? `?${params}` : "" },
      { replace: true },
    );
  };
  return { laser, setLaser };
}

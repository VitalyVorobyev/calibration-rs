/** The Detect inspector's open tab, kept while the screen is left, so a link
 * from another screen (the Dataset screen's way to the detector settings)
 * can open the Detect screen on the tab it is about. */
import { create } from "zustand";

export type InspectorTab = "features" | "rejected" | "detector";

export const useInspectorTab = create<{
  tab: InspectorTab;
  setTab: (tab: InspectorTab) => void;
}>()((set) => ({
  tab: "features",
  setTab: (tab) => set({ tab }),
}));

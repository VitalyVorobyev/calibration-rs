/** How the Library lists projects: cards or the sortable table. A
 * per-viewer convenience, remembered in the browser's storage (the theme's
 * pattern); it is never needed, so a storage that throws just forgets. */
import { create } from "zustand";

export type LibraryLayout = "cards" | "table";

const KEY = "calib-library-layout";

function read(): LibraryLayout {
  try {
    return localStorage.getItem(KEY) === "table" ? "table" : "cards";
  } catch {
    return "cards";
  }
}

export const useLibraryLayout = create<{
  layout: LibraryLayout;
  setLayout: (layout: LibraryLayout) => void;
}>()((set) => ({
  layout: read(),
  setLayout: (layout) => {
    set({ layout });
    try {
      localStorage.setItem(KEY, layout);
    } catch {
      // Not remembered; the choice holds for this session.
    }
  },
}));

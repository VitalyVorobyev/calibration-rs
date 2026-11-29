/** Whether the Features tab shows its feature table instead of the score
 * histogram. A per-viewer convenience, remembered in the browser's storage
 * (the Library layout's pattern); a storage that throws just forgets. */
import { create } from "zustand";

const KEY = "calib-detect-feature-table";

function read(): boolean {
  try {
    return localStorage.getItem(KEY) === "1";
  } catch {
    return false;
  }
}

export const useFeatureTable = create<{
  table: boolean;
  setTable: (table: boolean) => void;
}>()((set) => ({
  table: read(),
  setTable: (table) => {
    set({ table });
    try {
      localStorage.setItem(KEY, table ? "1" : "0");
    } catch {
      // Not remembered; the choice holds for this session.
    }
  },
}));

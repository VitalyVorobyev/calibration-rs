/** The global shortcuts as the help lists them: what `keymap.ts` binds,
 * grouped. A screen adds its own groups beside these. `⌘` is `Ctrl` off
 * macOS. */
import type { ShortcutGroup } from "@vitavision/ui";

export const GLOBAL_SHORTCUTS: readonly ShortcutGroup[] = [
  {
    title: "Go to",
    shortcuts: [
      { keys: ["⌘1…7"], description: "Library … Device, in the rail's order" },
      { keys: ["⌘K"], description: "Command palette: project, run, camera, screen" },
    ],
  },
  {
    title: "Selection",
    shortcuts: [
      { keys: ["[", "]"], description: "Previous / next view" },
      { keys: [",", "."], description: "Previous / next camera" },
      { keys: ["⇧[", "⇧]"], description: "Previous / next run" },
      { keys: ["Esc"], description: "Clear the selection, then close panels" },
    ],
  },
  {
    title: "Detect",
    shortcuts: [
      { keys: ["X"], description: "Exclude the picked features, else this image" },
      { keys: ["⇧X"], description: "Exclude the whole view" },
      { keys: ["⌘Z"], description: "Undo the last exclusion" },
      {
        keys: ["Click", "⇧ Click", "⇧ Drag"],
        description: "Pick a feature, add to the picked ones, box",
      },
    ],
  },
  {
    title: "Project",
    shortcuts: [
      { keys: ["⌘S"], description: "Save the project's unsaved edits" },
      { keys: ["⌘↵"], description: "Calibrate: run with the editor's parameters" },
      { keys: ["?"], description: "This list" },
    ],
  },
];

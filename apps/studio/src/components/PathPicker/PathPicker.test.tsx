// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { TooltipProvider } from "@vitavision/ui";
import { afterEach, describe, expect, it } from "vitest";
import type { DirListing, ServerInfo } from "../../api/generated/types";
import { useSession } from "../../session/session";
import { backend, resetShellStores, SERVER } from "../../test/shellKit";
import { PathPickerHost } from "./PathPicker";
import { requestPath, usePathPicker } from "./pickerStore";

afterEach(() => {
  cleanup();
  usePathPicker.getState().answer(null);
  resetShellStores();
});

const DESKTOP: ServerInfo = {
  ...SERVER,
  shell: "desktop",
  roots: [
    { path: "/cache/samples", samples: true },
    { path: "/home/me/data", samples: false },
  ],
  roots_editable: true,
};

/** A listing: the roots at the top, an empty folder anywhere else. */
function listing(info: () => ServerInfo) {
  return ({ path }: { path?: string | null }): DirListing => ({
    path: path ?? null,
    parent: null,
    entries:
      path == null
        ? info().roots.map((r) => ({
            name: r.path,
            path: r.path,
            kind: "dir" as const,
            is_project: false,
          }))
        : [],
    truncated: false,
  });
}

function open(info: ServerInfo) {
  useSession.setState({ status: { kind: "ready", info } });
  render(
    <TooltipProvider>
      <PathPickerHost />
    </TooltipProvider>,
  );
  let answer: Promise<string | null> = Promise.resolve(null);
  act(() => {
    answer = requestPath({ title: "Pick the folder of images", mode: "folder" });
  });
  return answer;
}

describe("the path picker", () => {
  it("says in the browser that the server's folders are fixed", async () => {
    backend(SERVER, { commands: { list_dir: listing(() => SERVER) } });
    void open(SERVER);
    await screen.findByRole("option", { name: "/data/" });
    expect(
      screen.getByText("The server reads only the folders it was started with."),
    ).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Add folder…" })).toBeNull();
  });

  it("adds a folder on the desktop and opens it, ready to be chosen", async () => {
    let info = DESKTOP;
    const mock = backend(DESKTOP, {
      nativeFolder: () => "/home/me/new",
      commands: {
        list_dir: listing(() => info),
        add_root: ({ path }) => {
          info = { ...info, roots: [...info.roots, { path, samples: false }] };
          return info;
        },
      },
    });
    const answer = open(DESKTOP);
    await screen.findByRole("option", { name: "/home/me/data/" });
    expect(screen.queryByText(/reads only the folders/)).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Add folder…" }));
    await waitFor(() =>
      expect(
        mock.calls.some(
          (c) =>
            c.command === "list_dir" &&
            (c.args as { path?: string }).path === "/home/me/new",
        ),
      ).toBe(true),
    );
    // The new folder is open: choosing it takes one click.
    fireEvent.click(await screen.findByRole("button", { name: "Choose this folder" }));
    expect(await answer).toBe("/home/me/new");
  });
});

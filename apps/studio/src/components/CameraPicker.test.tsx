// @vitest-environment jsdom
import { fireEvent, render, screen } from "@testing-library/react";
import { TooltipProvider } from "@vitavision/ui";
import { describe, expect, it, vi } from "vitest";
import { CameraPicker } from "./CameraPicker";
import { cameraLabel, indexChoices, pairAfterPick } from "./cameraChoices";

describe("CameraPicker", () => {
  it("switches camera with one click on its segment", () => {
    const onChange = vi.fn();
    render(
      <CameraPicker cameras={indexChoices([0, 1, 2])} value="0" onChange={onChange} />,
    );
    expect(screen.getByRole("radiogroup", { name: "Camera" })).toBeTruthy();
    fireEvent.click(screen.getByRole("radio", { name: "cam 2" }));
    expect(onChange).toHaveBeenCalledWith("2");
  });

  it("swaps a pair when one side picks the other side's camera", () => {
    expect(pairAfterPick(1, "A", 0, 1)).toEqual({ a: 1, b: 0 });
    expect(pairAfterPick(2, "A", 0, 1)).toEqual({ a: 2, b: 1 });
    expect(pairAfterPick(0, "B", 0, 1)).toEqual({ a: 1, b: 0 });
    expect(pairAfterPick(2, "B", 0, 1)).toEqual({ a: 0, b: 2 });
  });

  it("is a select for a rig of more than six cameras", () => {
    render(
      <TooltipProvider>
        <CameraPicker
          cameras={indexChoices([0, 1, 2, 3, 4, 5, 6])}
          value="3"
          onChange={() => {}}
        />
      </TooltipProvider>,
    );
    expect(screen.queryByRole("radiogroup")).toBeNull();
    expect(screen.getByRole("combobox", { name: "Camera" }).textContent).toContain(
      "cam 3",
    );
  });

  it("labels a camera by a short id, else by its index", () => {
    expect(cameraLabel("left", 0)).toBe("left");
    expect(cameraLabel("camera-serial-0042", 3)).toBe("cam 3");
  });
});

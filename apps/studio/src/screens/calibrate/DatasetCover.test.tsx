// @vitest-environment jsdom
/** The cover a dataset states, where the parameters would show none. */
import { cleanup, render } from "@testing-library/react";
import { TooltipProvider } from "@vitavision/ui";
import { afterEach, describe, expect, it } from "vitest";
import type { TargetCoverSpec } from "../../api/generated/types";
import { cameraRenderer } from "./cameraRenderer";
import { coverText } from "./coverText";

const STATED: TargetCoverSpec = {
  thickness: { kind: "stated", thickness_m: 0.00155 },
  refractive_index: 1.49,
};
afterEach(cleanup);

/** What the form draws for `path`; `null` when it keeps its own control. */
function drawn(path: string, value: unknown, cover: TargetCoverSpec | null) {
  const field = cameraRenderer(
    {},
    {},
    [],
    null,
    cover,
  )({ path, value, onChange: () => {}, disabled: false } as never);
  return field
    ? render(<TooltipProvider>{field}</TooltipProvider>).container.textContent
    : null;
}

describe("the cover of a dataset", () => {
  it("is shown where the configuration has none", () => {
    expect(drawn("target.cover", null, STATED)).toContain(
      "1.55 mm, index 1.49 · from the dataset",
    );
    expect(drawn("handeye.target.cover", undefined, STATED)).toContain("1.55 mm");
  });

  it("leaves the form's control to a cover of the configuration's own", () => {
    expect(drawn("target.cover", STATED, STATED)).toBeNull();
    expect(drawn("target.cover", null, null)).toBeNull();
  });

  it("says when a run estimates the thickness", () => {
    expect(coverText({ thickness: { kind: "estimate", initial_m: 0.0015 } })).toBe(
      "estimated from 1.5 mm, index 1.5",
    );
  });
});

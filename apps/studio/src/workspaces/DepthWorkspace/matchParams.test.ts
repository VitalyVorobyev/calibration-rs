import { describe, expect, it } from "vitest";
import {
  BLOCK_SIZES,
  DEFAULT_BLOCK_SIZE,
  DEFAULT_DOWNSCALE,
  DOWNSCALES,
  downscaleLabel,
  matchedAtLabel,
  matchParams,
} from "./matchParams";

describe("matchParams", () => {
  it("passes the controls through", () => {
    expect(matchParams({ blockSize: 11, semiGlobal: true, downscale: 2 })).toEqual({
      block_size: 11,
      semi_global: true,
      downscale: 2,
    });
  });

  it("only sends a window the matcher accepts: odd, at least 3", () => {
    expect(
      matchParams({ blockSize: 10, semiGlobal: false, downscale: 1 }).block_size,
    ).toBe(11);
    expect(
      matchParams({ blockSize: 0, semiGlobal: false, downscale: 1 }).block_size,
    ).toBe(3);
  });

  it("never sends a downscale below 1", () => {
    expect(matchParams({ blockSize: 5, semiGlobal: true, downscale: 0 }).downscale).toBe(
      1,
    );
  });

  it("offers odd windows and integer downscales, with defaults among them", () => {
    expect(BLOCK_SIZES.every((b) => b % 2 === 1)).toBe(true);
    expect(BLOCK_SIZES).toContain(DEFAULT_BLOCK_SIZE);
    expect(DOWNSCALES).toContain(DEFAULT_DOWNSCALE);
    expect(DEFAULT_DOWNSCALE).toBe(2);
  });
});

describe("matched-at words", () => {
  it("names the matched size and its share of the source", () => {
    expect(matchedAtLabel(320, 240, 2)).toBe("matched at 320×240 (½)");
    expect(matchedAtLabel(320, 200, 4)).toBe("matched at 320×200 (¼)");
    expect(matchedAtLabel(1280, 800, 1)).toBe("matched at 1280×800 (full resolution)");
    expect(matchedAtLabel(160, 100, 8)).toBe("matched at 160×100 (1/8)");
  });

  it("words the select's options", () => {
    expect(DOWNSCALES.map(downscaleLabel)).toEqual(["1 (full)", "2 (½)", "4 (¼)"]);
  });
});

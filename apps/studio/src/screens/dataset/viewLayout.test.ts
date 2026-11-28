// @vitest-environment jsdom
import { beforeEach, describe, expect, it } from "vitest";
import {
  cellHeight,
  clamp,
  DEFAULT_CELL,
  gridColumns,
  MAX_CELL,
  MIN_CELL,
  readCell,
  thumbSize,
  useDatasetLayout,
  viewsLayout,
  writeCell,
} from "./viewLayout";

beforeEach(() => {
  localStorage.clear();
  useDatasetLayout.setState({ dir: null, cell: DEFAULT_CELL });
});

describe("the images' layout", () => {
  it("is a grid for one camera and the matrix for several", () => {
    expect(viewsLayout(0)).toBe("grid");
    expect(viewsLayout(1)).toBe("grid");
    expect(viewsLayout(2)).toBe("matrix");
    expect(viewsLayout(4)).toBe("matrix");
  });

  it("keeps a cell 4:3 and the thumbnail sharp for its width", () => {
    expect(cellHeight(112)).toBe(84);
    expect(cellHeight(320)).toBe(240);
    expect(thumbSize(64)).toBe(160);
    expect(thumbSize(112)).toBe(320);
    expect(thumbSize(300)).toBe(640);
  });

  it("fits at least one tile a row", () => {
    expect(gridColumns(500, 112, 8)).toBe(4);
    expect(gridColumns(50, 112, 8)).toBe(1);
  });
});

describe("what is remembered", () => {
  it("keeps the cell width per project, inside its range", () => {
    useDatasetLayout.getState().open("/work/a");
    useDatasetLayout.getState().setCell(200);
    useDatasetLayout.getState().open("/work/b");
    expect(useDatasetLayout.getState().cell).toBe(DEFAULT_CELL);
    useDatasetLayout.getState().setCell(9999);
    expect(readCell("/work/a")).toBe(200);
    expect(readCell("/work/b")).toBe(MAX_CELL);
    useDatasetLayout.getState().open("/work/a");
    expect(useDatasetLayout.getState().cell).toBe(200);
  });

  it("forgets quietly when the storage holds nonsense", () => {
    writeCell("/x", 100);
    localStorage.setItem("calib-dataset-views:/x", "{not json");
    expect(readCell("/x")).toBe(DEFAULT_CELL);
    expect(clamp(1, MIN_CELL, MAX_CELL)).toBe(MIN_CELL);
  });
});

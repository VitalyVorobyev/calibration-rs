// The built package, called from JavaScript:
//
//   wasm-pack build crates/vision-calibration-wasm --target web --profile wasm
//   node --test crates/vision-calibration-wasm/tests/package.test.mjs
//
// The package is read from the crate's `pkg/`, or from the folder in WASM_PKG.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { test } from "node:test";
import { pathToFileURL } from "node:url";

const crate = resolve(import.meta.dirname, "..");
const pkg = resolve(process.env.WASM_PKG ?? `${crate}/pkg`);
const { initSync, version, detectTarget, calibratePlanarIntrinsics } = await import(
  pathToFileURL(`${pkg}/vision_calibration_wasm.js`)
);
initSync({ module: readFileSync(`${pkg}/vision_calibration_wasm_bg.wasm`) });

const regression = (path) =>
  JSON.parse(readFileSync(resolve(crate, "../../regression", path), "utf8"));
const planar = regression("observations/synth_planar.json").input;
const reference = regression("results/synth_planar/calibration-rs.json").export;

test("version is the workspace's", () => {
  const manifest = readFileSync(resolve(crate, "../../Cargo.toml"), "utf8");
  assert.equal(version(), manifest.match(/^version = "(.+)"$/m)[1]);
});

// The reference is a native result of the other solver backend. Each solve
// stops within 0.01 sigma of the minimum.
test("a planar calibration reaches the native reference", () => {
  const found = JSON.parse(calibratePlanarIntrinsics(JSON.stringify(planar)));
  const { labels, covariance, status } = found.uncertainty;
  assert.equal(status, "available");
  assert.deepEqual(labels, reference.uncertainty.labels);
  const value = ({ camera }, label) => ({ ...camera.intrinsics, ...camera.distortion })[label];
  labels.forEach((label, i) => {
    const sigma = Math.sqrt(covariance[i][i]);
    const change = (value(found, label) - value(reference, label)) / sigma;
    assert.ok(Math.abs(change) < 0.02, `${label} is off by ${change} sigma`);
    const expected = Math.sqrt(reference.uncertainty.covariance[i][i]);
    assert.ok(Math.abs(sigma / expected - 1) < 1e-3, `sigma of ${label}: ${sigma}`);
  });
  assert.ok(Math.abs(found.mean_reproj_error - reference.mean_reproj_error) < 1e-6);
});

test("the config in the book is applied", () => {
  const page = readFileSync(resolve(crate, "../../book/src/browser.md"), "utf8");
  const config = JSON.parse(page.match(/```json\n([^]*?)```/)[1]);
  const dataset = JSON.stringify(planar);
  const found = JSON.parse(calibratePlanarIntrinsics(dataset, JSON.stringify(config)));
  assert.deepEqual(found.uncertainty.labels, ["fx", "fy", "cx", "cy", "k1", "p1", "p2"]);

  config.solver.backend = "tiny_solver";
  assert.throws(() => calibratePlanarIntrinsics(dataset, JSON.stringify(config)), /WebAssembly/);
});

// 9 x 7 squares of 40 px, in exact pixel steps.
function chessboard() {
  const [width, height, square, margin] = [480, 400, 40, 60];
  const pixels = new Uint8Array(width * height).fill(230);
  for (let y = 0; y < 7 * square; y++) {
    for (let x = 0; x < 9 * square; x++) {
      const dark = (Math.floor(x / square) + Math.floor(y / square)) % 2 === 0;
      if (dark) pixels[(y + margin) * width + x + margin] = 25;
    }
  }
  return { pixels, width, height };
}
const target = { kind: "chessboard", rows: 6, cols: 8, square_size_m: 0.03 };

test("a chessboard is detected", () => {
  const { pixels, width, height } = chessboard();
  const detect = (p, detector) =>
    JSON.parse(detectTarget(p, width, height, JSON.stringify(target), detector));
  const corners = detect(pixels);
  assert.equal(corners.length, 48);
  for (const { image_xy, world_xyz } of corners) {
    assert.equal(image_xy.length, 2);
    assert.equal(world_xyz.length, 3);
  }
  assert.deepEqual(detect(pixels, '{"chess_corners":{"min_corner_strength":1e9}}'), []);
  assert.deepEqual(detect(new Uint8Array(width * height)), []);
});

// Bad input throws an `Error` with the library's message. A panic would be a
// `WebAssembly.RuntimeError` ("unreachable") instead.
test("bad input is an error, not a panic", () => {
  const view = planar.views[0];
  const oneSpot = { ...view, obs: { ...view.obs, points_2d: view.obs.points_2d.map(() => [5, 5]) } };
  const unequal = { ...view, obs: { ...view.obs, points_2d: [[1, 2]] } };
  const json = JSON.stringify(target);
  const calls = [
    [/expected/, () => calibratePlanarIntrinsics("not JSON")],
    [/missing field `views`/, () => calibratePlanarIntrinsics("{}")],
    [/need 3, got 0/, () => calibratePlanarIntrinsics('{"views":[]}')],
    [/./, () => calibratePlanarIntrinsics(JSON.stringify({ views: [view] }))],
    [/./, () => calibratePlanarIntrinsics(JSON.stringify({ views: [oneSpot, oneSpot, oneSpot] }))],
    [/./, () => calibratePlanarIntrinsics(JSON.stringify({ views: [unequal, view, view] }))],
    [/unknown field `sovler`/, () => calibratePlanarIntrinsics(JSON.stringify(planar), '{"sovler":{}}')],
    [/needs 12 bytes, got 3/, () => detectTarget(new Uint8Array(3), 4, 3, json)],
    [/./, () => detectTarget(new Uint8Array(3), -1, -1, json)],
    [/unknown variant `cube`/, () => detectTarget(new Uint8Array(12), 4, 3, '{"kind":"cube"}')],
    [/./, () => detectTarget(new Uint8Array(12), 4, 3, JSON.stringify({ ...target, rows: 0 }))],
    [/unknown field/, () => detectTarget(new Uint8Array(12), 4, 3, json, '{"nothing":1}')],
  ];
  for (const [message, call] of calls) {
    assert.throws(call, (error) => {
      assert.ok(!(error instanceof WebAssembly.RuntimeError), `${call}: a panic`);
      assert.ok(error instanceof Error, `${call}: ${error}`);
      assert.match(error.message, message);
      return true;
    });
  }
  // Images too small for a detector are images without the target.
  assert.equal(detectTarget(new Uint8Array(0), 0, 0, json), "[]");
  assert.equal(detectTarget(new Uint8Array(1), 1, 1, json), "[]");
});

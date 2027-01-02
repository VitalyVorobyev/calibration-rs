// The built package, called from JavaScript:
//
//   wasm-pack build crates/vision-calibration-wasm --target web --profile wasm
//   node --test crates/vision-calibration-wasm/tests/package.test.mjs
//
// The package is read from the crate's `pkg/`, or from the folder in WASM_PKG:
// `scripts/build_npm.sh` writes the npm package, which has no `detectTarget`,
// to `pkg-npm/`.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { test } from "node:test";
import { pathToFileURL } from "node:url";

const crate = resolve(import.meta.dirname, "..");
const pkg = resolve(process.env.WASM_PKG ?? `${crate}/pkg`);
const {
  initSync,
  version,
  detectTarget,
  defaultPlanarIntrinsicsConfig,
  calibratePlanarIntrinsics,
  exportCalibration,
} = await import(pathToFileURL(`${pkg}/vision_calibration_wasm.js`));
initSync({ module: readFileSync(`${pkg}/vision_calibration_wasm_bg.wasm`) });

const regression = (path) =>
  JSON.parse(readFileSync(resolve(crate, "../../regression", path), "utf8"));
const planar = regression("observations/synth_planar.json").input;
const reference = regression("results/synth_planar/calibration-rs.json").export;

const manifest = JSON.parse(readFileSync(`${pkg}/package.json`, "utf8"));
const onNpm = manifest.name === "@vitavision/calibration";

test("version is the workspace's", () => {
  const workspace = readFileSync(resolve(crate, "../../Cargo.toml"), "utf8");
  assert.equal(version(), workspace.match(/^version = "(.+)"$/m)[1]);
  assert.equal(manifest.version, version());
});

test("only the npm package has no target detection", () => {
  assert.equal(detectTarget === undefined, onNpm);
});

// The reference is a native result of the native default backend. Each solve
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

  // The backend that a config saved by a native build names.
  config.solver.backend = "tiny_solver";
  const native = JSON.parse(calibratePlanarIntrinsics(dataset, JSON.stringify(config)));
  assert.deepEqual(native.uncertainty.labels, found.uncertainty.labels);
  native.uncertainty.covariance.forEach((row, i) => {
    const sigma = Math.sqrt(row[i]);
    const change = sigma / Math.sqrt(found.uncertainty.covariance[i][i]) - 1;
    assert.ok(Math.abs(change) < 1e-3, `sigma of ${found.uncertainty.labels[i]}: ${sigma}`);
  });
});

test("the default config is the one used without a config", () => {
  const json = defaultPlanarIntrinsicsConfig();
  assert.equal(JSON.parse(json).solver.backend, "factrs");
  const dataset = JSON.stringify(planar);
  assert.equal(calibratePlanarIntrinsics(dataset, json), calibratePlanarIntrinsics(dataset));
});

// One `key: !!opencv-matrix` entry of a `FileStorage` file, as OpenCV reads it.
function opencvMatrix(text, key) {
  const entry = text.match(
    new RegExp(`^${key}: !!opencv-matrix\\n +rows: (\\d+)\\n +cols: (\\d+)\\n +dt: d\\n +data: \\[(.*)\\]$`, "m"),
  );
  assert.ok(entry, `no matrix ${key} in\n${text}`);
  const data = entry[3].split(",").map(Number);
  assert.equal(data.length, entry[1] * entry[2]);
  return data;
}

test("a calibration becomes an OpenCV file with the same camera", () => {
  const calibration = calibratePlanarIntrinsics(JSON.stringify(planar));
  const { files, omitted } = JSON.parse(exportCalibration(calibration, "opencv", "left", 1280, 960));
  assert.deepEqual(files.map((f) => f.file_name), ["left.yml"]);
  assert.deepEqual(omitted, ["uncertainty"]);

  const { text } = files[0];
  const { fx, fy, cx, cy } = JSON.parse(calibration).camera.intrinsics;
  const { k1, k2, k3, p1, p2 } = JSON.parse(calibration).camera.distortion;
  assert.ok(text.startsWith("%YAML:1.0\n"));
  assert.match(text, /^image_width: 1280$/m);
  assert.match(text, /^image_height: 960$/m);
  // Every digit: the numbers are written as they are read back.
  assert.deepEqual(opencvMatrix(text, "camera_matrix"), [fx, 0, cx, 0, fy, cy, 0, 0, 1]);
  assert.deepEqual(opencvMatrix(text, "distortion_coefficients"), [k1, k2, p1, p2, k3]);
});

test("the other formats, and what they refuse", () => {
  const dataset = JSON.stringify(planar);
  const calibration = calibratePlanarIntrinsics(dataset);
  const file = (format) => JSON.parse(exportCalibration(calibration, format, "left", 1280, 960)).files[0];
  assert.equal(file("ros").file_name, "left.yaml");
  assert.match(file("ros").text, /^distortion_model: plumb_bob$/m);
  assert.equal(file("kalibr").file_name, "camchain.yaml");
  assert.match(file("kalibr").text, /radtan/);

  const config = JSON.parse(defaultPlanarIntrinsicsConfig());
  config.camera.fix.distortion = [];
  config.intrinsics_init.fix_k3 = false;
  const withK3 = calibratePlanarIntrinsics(dataset, JSON.stringify(config));
  assert.throws(() => exportCalibration(withK3, "kalibr", "left", 1280, 960), /no place for its k3/);
  assert.throws(
    () => exportCalibration(calibration, "matlab", "left", 1280, 960),
    /unknown variant `matlab`, expected one of `opencv`, `ros`, `kalibr`/,
  );
  assert.throws(() => exportCalibration(calibration, "opencv", "a/b", 1280, 960), /cannot name a file/);
  assert.throws(() => exportCalibration("{}", "opencv", "left", 1280, 960), /missing field/);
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

test("a chessboard is detected", { skip: onNpm }, () => {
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
  ];
  if (!onNpm) {
    calls.push(
      [/needs 12 bytes, got 3/, () => detectTarget(new Uint8Array(3), 4, 3, json)],
      [/./, () => detectTarget(new Uint8Array(3), -1, -1, json)],
      [/unknown variant `cube`/, () => detectTarget(new Uint8Array(12), 4, 3, '{"kind":"cube"}')],
      [/./, () => detectTarget(new Uint8Array(12), 4, 3, JSON.stringify({ ...target, rows: 0 }))],
      [/unknown field/, () => detectTarget(new Uint8Array(12), 4, 3, json, '{"nothing":1}')],
      [
        /threshold_value must be finite and positive/,
        () => detectTarget(new Uint8Array(12), 4, 3, json, '{"chess_corners":{"threshold_value":-1}}'),
      ],
      [
        /`detector.chess_corners.strategy` was removed/,
        () => detectTarget(new Uint8Array(12), 4, 3, json, '{"chess_corners":{"strategy":"radon"}}'),
      ],
    );
  }
  for (const [message, call] of calls) {
    assert.throws(call, (error) => {
      assert.ok(!(error instanceof WebAssembly.RuntimeError), `${call}: a panic`);
      assert.ok(error instanceof Error, `${call}: ${error}`);
      assert.match(error.message, message);
      return true;
    });
  }
  if (onNpm) return;
  // Images too small for a detector are images without the target.
  assert.equal(detectTarget(new Uint8Array(0), 0, 0, json), "[]");
  assert.equal(detectTarget(new Uint8Array(1), 1, 1, json), "[]");
});

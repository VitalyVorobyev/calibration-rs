// The package's TypeScript declarations against what the module returns:
//
//   (cd apps/studio && bun install)     # for its TypeScript
//   node --test crates/vision-calibration-wasm/tests/types.test.mjs
//
// The module's real JSON is written into a program as literals of the declared
// types. The compiler then refuses a key the declarations lack, a key they
// require and the module leaves out, and a value of another type.
//
// The package is read as in `package.test.mjs`.

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { test } from "node:test";
import { pathToFileURL } from "node:url";

const crate = resolve(import.meta.dirname, "..");
const root = resolve(crate, "../..");
const pkg = resolve(process.env.WASM_PKG ?? `${crate}/pkg`);
const tsc = resolve(root, "apps/studio/node_modules/.bin/tsc");
const library = await import(pathToFileURL(`${pkg}/vision_calibration_wasm.js`));
library.initSync({ module: readFileSync(`${pkg}/vision_calibration_wasm_bg.wasm`) });

const planar = JSON.parse(
  readFileSync(resolve(root, "regression/observations/synth_planar.json"), "utf8"),
).input;
const defaults = JSON.parse(library.defaultPlanarIntrinsicsConfig());
const calibrate = (input, config = defaults) =>
  library.calibratePlanarIntrinsics(JSON.stringify(input), JSON.stringify(config));

/** The compiler's errors on `program`, which imports the package's types. */
function errorsOf(program) {
  assert.ok(existsSync(tsc), "no TypeScript: run `bun install` in apps/studio");
  const folder = mkdtempSync(join(tmpdir(), "calibration-types-"));
  try {
    writeFileSync(join(folder, "package.json"), '{"type":"module"}');
    writeFileSync(
      join(folder, "check.ts"),
      `import type * as T from ${JSON.stringify(`${pkg}/vision_calibration_wasm.js`)};\n${program}`,
    );
    const { stdout, stderr, status, error } = spawnSync(
      tsc,
      [
        ...["--noEmit", "--strict", "--exactOptionalPropertyTypes"],
        ...["--target", "esnext", "--module", "esnext", "--moduleResolution", "bundler"],
        ...["--types", "", "--pretty", "false", "check.ts"],
      ],
      { cwd: folder, encoding: "utf8" },
    );
    assert.ifError(error);
    assert.equal(status === 0, stdout === "", `${stdout}${stderr}`);
    return stdout;
  } finally {
    rmSync(folder, { recursive: true });
  }
}
const literal = (type, value) => `({ v: ${JSON.stringify(value)} }) satisfies { v: T.${type} };\n`;

test("the declarations describe the module's JSON", () => {
  const input = { views: planar.views.slice(0, 6) };
  const withCovariances = {
    views: input.views.map(({ obs, meta }) => ({
      obs: { ...obs, cov_px: obs.points_2d.map(() => ({ xx: 0.25, xy: 0, yy: 0.25 })) },
      meta,
    })),
  };
  const config = (change) => {
    const changed = structuredClone(defaults);
    change(changed);
    return changed;
  };
  const rational = config((c) => {
    c.camera.model.distortion = "rational8";
    c.camera.fix = { distortion: ["k3", "k4", "k5", "k6"], intrinsics: ["cx"] };
    c.optimize.reprojection_loss = { kind: "huber", scale: 1.5 };
  });
  const calibrations = [calibrate(input), calibrate(withCovariances), calibrate(input, rational)];
  const files = library.exportCalibration(calibrations[0], "opencv", "left", 1280, 960);

  const [first, whitened, other] = calibrations.map((json) => JSON.parse(json));
  // The values are the ones the types tell apart.
  assert.ok("sigma" in first.uncertainty.noise[0] && "sigma0" in whitened.uncertainty.noise[0]);
  assert.equal(other.camera.distortion.type, "rational");
  assert.ok(first.diagnostics.per_feature_residuals.target.length > 0);

  const program = [
    literal("PlanarIntrinsicsInput", input),
    literal("PlanarIntrinsicsInput", withCovariances),
    literal("PlanarIntrinsicsConfig", defaults),
    literal("PlanarIntrinsicsConfig", rational),
    ...[first, whitened, other].map((value) => literal("PlanarIntrinsicsExport", value)),
    literal("InterchangeFiles", JSON.parse(files)),
  ].join("");
  assert.equal(errorsOf(program), "");
});

test("the declarations refuse what the module does", () => {
  const wrong = [
    ["PlanarIntrinsicsConfig", { ...defaults, sovler: {} }],
    ["PlanarIntrinsicsConfig", { ...defaults, solver: { ...defaults.solver, backend: "ceres" } }],
    ["PlanarIntrinsicsConfig", { solver: defaults.solver }],
  ];
  for (const [type, value] of wrong) {
    assert.throws(() => calibrate(planar, value), /unknown|missing|removed/);
    assert.match(errorsOf(literal(type, value)), /error TS/);
  }
});

// The declared functions, and the union that a page reads the σ through.
test("the README's program compiles", () => {
  const readme = readFileSync(`${crate}/README.md`, "utf8");
  const program = readme
    .match(/```ts\n([^]*?)```/)[1]
    .replace('"@vitavision/calibration"', JSON.stringify(`${pkg}/vision_calibration_wasm.js`));
  const images =
    "declare const images: { board: [number, number, number][]; corners: [number, number][] }[];\n";
  assert.equal(errorsOf(images + program), "");
});

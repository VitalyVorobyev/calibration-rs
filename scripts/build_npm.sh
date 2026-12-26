#!/usr/bin/env bash
# Builds the npm package `@vitavision/calibration` from
# `crates/vision-calibration-wasm`, without target detection, in the crate's
# folder `pkg-npm/`: wasm-pack's output with the package's name, keywords,
# README and licence. Its version is the workspace's.
#
#   scripts/build_npm.sh
#   WASM_PKG=crates/vision-calibration-wasm/pkg-npm \
#     node --test crates/vision-calibration-wasm/tests/*.test.mjs
#
# Needs wasm-pack, node and npm. The type test also needs `bun install` in
# `apps/studio`, whose TypeScript it uses.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

crate=crates/vision-calibration-wasm
rm -rf "$crate/pkg-npm"
wasm-pack build "$crate" --target web --profile wasm --out-dir pkg-npm \
  --locked --no-default-features
cp LICENSE "$crate/README.md" "$crate/pkg-npm/"

cd "$crate/pkg-npm"
node - <<'JS'
const fs = require("node:fs");
const pkg = JSON.parse(fs.readFileSync("package.json", "utf8"));
pkg.name = "@vitavision/calibration";
pkg.description =
  "Camera calibration in the browser: intrinsics, distortion, poses and their uncertainty (WebAssembly)";
pkg.keywords = [
  "camera-calibration", "computer-vision", "machine-vision", "lens-distortion",
  "opencv", "ros", "kalibr", "wasm",
];
pkg.publishConfig = { access: "public" };
// npm's own form of the address; provenance compares it with the repository.
pkg.repository.url = `git+${pkg.repository.url}.git`;
pkg.files.push("LICENSE");
fs.writeFileSync("package.json", JSON.stringify(pkg, null, 2) + "\n");
JS

# What npm would publish, whole.
npm pack --dry-run --json | node -e '
const [{ id, files, size }] = JSON.parse(require("node:fs").readFileSync(0, "utf8"));
const found = files.map((f) => f.path);
const module = "vision_calibration_wasm";
const needed = [`${module}_bg.wasm`, `${module}.js`, `${module}.d.ts`,
  "package.json", "README.md", "LICENSE"];
const missing = needed.filter((name) => !found.includes(name));
if (missing.length) throw new Error(`the package lacks ${missing.join(", ")}`);
console.log(`${id}: ${found.length} files, ${size} bytes packed`);
'

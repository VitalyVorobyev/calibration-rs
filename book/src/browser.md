# Calibrating in the Browser

The library runs in a web page. This page loads it as WebAssembly and calibrates a camera on your machine: nothing is sent anywhere.

## Try It

The camera below is known. The program draws what it sees of a board of 9×6 corners (40 mm apart) in 12 poses, moves every corner by Gaussian noise of 0.3 px, and gives only the corners to the library.

<div id="wasm-demo">
<p><button type="button" disabled>Calibrate</button> <span role="status">This part of the page needs JavaScript.</span></p>
<table hidden>
<thead><tr><th>Parameter</th><th>True</th><th>Estimate</th><th>σ</th><th>Error</th></tr></thead>
<tbody></tbody>
</table>
</div>
<script src="wasm_demo.js"></script>

The first press loads the library, a few megabytes. Each press draws new noise. The estimates move, and the last column shows by how much of their own standard deviation: about two errors in three stay below 1σ and one in twenty exceeds 2σ. [Parameter Uncertainty](uncertainty.md) explains what the σ covers.

## In Your Own Page

The library is on npm as [`@vitavision/calibration`](https://www.npmjs.com/package/@vitavision/calibration):

```bash
npm install @vitavision/calibration
```

It takes the corners of a target, from the detector of your choice, and has TypeScript types for everything below:

```js
import init, {
  calibratePlanarIntrinsics,
  defaultPlanarIntrinsicsConfig,
  exportCalibration,
} from "@vitavision/calibration";

await init();

// One view per image; at least three. The points on the target in metres, and
// where the camera sees them in pixels, in the same order.
const views = images.map(({ board, corners }) => ({
  obs: { points_3d: board, points_2d: corners },
  meta: null,
}));

const calibration = calibratePlanarIntrinsics(JSON.stringify({ views }));
const result = JSON.parse(calibration);
console.log(result.camera.intrinsics, result.mean_reproj_error);

// The camera as OpenCV's YAML, for images of 1280×960 pixels.
const { files } = JSON.parse(exportCalibration(calibration, "opencv", "left", 1280, 960));
console.log(files[0].file_name, files[0].text); // left.yml
```

| Function | Arguments | Returns |
|---|---|---|
| `version()` | | the library's version |
| `defaultPlanarIntrinsicsConfig()` | | the default `PlanarIntrinsicsConfig` |
| `calibratePlanarIntrinsics(dataset, config?)` | a `PlanarIntrinsicsInput` and, if needed, a whole `PlanarIntrinsicsConfig` | the `PlanarIntrinsicsExport` |
| `exportCalibration(export, format, camera_id, width, height)` | a `PlanarIntrinsicsExport`; `"opencv"`, `"ros"` or `"kalibr"`; the camera's name, which names the file; the size of its images in pixels | the `InterchangeFiles`: the file's name and text, and in `omitted` what of the calibration the format does not hold |

Everything except the version, the format, the name and the size is a string of JSON, the same JSON that the Rust types serialize to. The export is described by a [JSON Schema](https://github.com/VitalyVorobyev/calibration-rs/blob/main/schemas/planar_intrinsics_export.json), and so is the [config](https://github.com/VitalyVorobyev/calibration-rs/blob/main/schemas/planar_intrinsics_config.json). A config is given whole: change what you need in the default one. This is the default with `k2` held at its initial value too:

```json
{
  "camera": {
    "model": { "projection": "pinhole", "distortion": "brown_conrady5", "sensor": "identity" },
    "fix": { "distortion": ["k2", "k3"] }
  },
  "intrinsics_init": { "iterations": 2, "fix_k3": true },
  "optimize": { "reprojection_loss": { "kind": "none" }, "fix_poses": [] },
  "solver": { "backend": "factrs", "max_iters": 120, "verbosity": 0 }
}
```

The σ of a parameter is the square root of its diagonal entry in the covariance:

```js
const { status, labels, covariance } = result.uncertainty;
if (status === "available") {
  labels.forEach((label, i) => console.log(label, Math.sqrt(covariance[i][i])));
}
```

Input that the library refuses is thrown as an `Error` with the library's message, and so is a camera that a format [cannot hold exactly](interchange.md#the-camera-is-exactly-the-calibrations). A call blocks until it returns, so run a long one in a [web worker](https://developer.mozilla.org/docs/Web/API/Web_Workers_API). [Getting Started](getting_started.md#webassembly) lists what differs from a native build.

## With Target Detection

The npm package leaves the library's target detectors out: without them it is a quarter smaller to download. A build from a checkout of the [repository](https://github.com/VitalyVorobyev/calibration-rs) with [wasm-pack](https://github.com/wasm-bindgen/wasm-pack) has them, as the one this page uses does:

```bash
wasm-pack build crates/vision-calibration-wasm --target web --profile wasm
```

This writes `crates/vision-calibration-wasm/pkg/`: a JavaScript module, the WebAssembly file it loads and TypeScript declarations. Serve the folder over HTTP and import it. It has the functions above and `detectTarget`:

```js
import init, { detectTarget } from "./pkg/vision_calibration_wasm.js";

await init();

// The pixels of a canvas, as 8-bit grey.
const { data, width, height } = context.getImageData(0, 0, canvas.width, canvas.height);
const grey = new Uint8Array(width * height);
for (let i = 0; i < grey.length; i++) {
  grey[i] = 0.299 * data[4 * i] + 0.587 * data[4 * i + 1] + 0.114 * data[4 * i + 2];
}

const target = { kind: "chessboard", rows: 6, cols: 9, square_size_m: 0.04 };
const features = JSON.parse(detectTarget(grey, width, height, JSON.stringify(target)));

// One view of the dataset.
views.push({
  obs: {
    points_3d: features.map((f) => f.world_xyz),
    points_2d: features.map((f) => f.image_xy),
  },
  meta: null,
});
```

| Function | Arguments | Returns |
|---|---|---|
| `detectTarget(pixels, width, height, target, detector?)` | a `Uint8Array` of `width * height` grey values, row by row; the [`target`](manifest_reference.md#targetspec) and, if needed, the [`detector`](manifest_reference.md#detectorspec) section of a dataset manifest, as JSON | an array of features, each with `image_xy` in pixels and `world_xyz` in metres; empty when the target is not in the image |

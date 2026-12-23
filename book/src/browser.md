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

The module is the crate `crates/vision-calibration-wasm` of the [repository](https://github.com/VitalyVorobyev/calibration-rs). It is not on npm; build it from a checkout with [wasm-pack](https://github.com/wasm-bindgen/wasm-pack):

```bash
wasm-pack build crates/vision-calibration-wasm --target web --profile wasm
```

This writes `crates/vision-calibration-wasm/pkg/`: a JavaScript module, the WebAssembly file it loads and TypeScript declarations. Serve the folder over HTTP and import it:

```js
import init, {
  calibratePlanarIntrinsics,
  detectTarget,
  version,
} from "./pkg/vision_calibration_wasm.js";

await init();
console.log(version());

// The pixels of a canvas, as 8-bit grey.
const { data, width, height } = context.getImageData(0, 0, canvas.width, canvas.height);
const grey = new Uint8Array(width * height);
for (let i = 0; i < grey.length; i++) {
  grey[i] = 0.299 * data[4 * i] + 0.587 * data[4 * i + 1] + 0.114 * data[4 * i + 2];
}

const target = { kind: "chessboard", rows: 6, cols: 9, square_size_m: 0.04 };
const features = JSON.parse(detectTarget(grey, width, height, JSON.stringify(target)));

// One view per image; at least three.
views.push({
  obs: {
    points_3d: features.map((f) => f.world_xyz),
    points_2d: features.map((f) => f.image_xy),
  },
  meta: null,
});

const result = JSON.parse(calibratePlanarIntrinsics(JSON.stringify({ views })));
console.log(result.camera.intrinsics, result.mean_reproj_error);
```

| Function | Arguments | Returns |
|---|---|---|
| `version()` | | the library's version |
| `detectTarget(pixels, width, height, target, detector?)` | a `Uint8Array` of `width * height` grey values, row by row; the [`target`](manifest_reference.md#targetspec) and, if needed, the [`detector`](manifest_reference.md#detectorspec) section of a dataset manifest | an array of features, each with `image_xy` in pixels and `world_xyz` in metres; empty when the target is not in the image |
| `calibratePlanarIntrinsics(dataset, config?)` | a `PlanarIntrinsicsInput` and, if needed, a whole `PlanarIntrinsicsConfig` | the `PlanarIntrinsicsExport` |

Everything except the pixels and the version is a string of JSON, the same JSON that the Rust types serialize to. The export is described by a [JSON Schema](https://github.com/VitalyVorobyev/calibration-rs/blob/main/schemas/planar_intrinsics_export.json), and so is the [config](https://github.com/VitalyVorobyev/calibration-rs/blob/main/schemas/planar_intrinsics_config.json). A config is given whole. This one is the default with `k2` held at its initial value too:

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

Input that the library refuses is thrown as an `Error` with the library's message. A call blocks until it returns, so run a long one in a [web worker](https://developer.mozilla.org/docs/Web/API/Web_Workers_API). [Getting Started](getting_started.md#webassembly) lists what differs from a native build.

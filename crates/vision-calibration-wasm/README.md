# @vitavision/calibration

Camera calibration in the browser or Node: the planar solver of
[calibration-rs](https://github.com/VitalyVorobyev/calibration-rs), compiled
to WebAssembly. From views of a flat target it finds the camera's intrinsics
and distortion, the target's pose in every view and the covariance of the
parameters, and it writes the camera as an OpenCV, ROS or Kalibr file. Nothing
is sent anywhere.

```bash
npm install @vitavision/calibration
```

The package takes corners, not images: **it has no target detection.** Find
the corners with a detector, for example
[`@vitavision/calib-targets`](https://www.npmjs.com/package/@vitavision/calib-targets)
(chessboard, ChArUco, PuzzleBoard) or
[`@vitavision/ringgrid`](https://www.npmjs.com/package/@vitavision/ringgrid).

```ts
import init, {
  calibratePlanarIntrinsics,
  defaultPlanarIntrinsicsConfig,
  exportCalibration,
  type InterchangeFiles,
  type PlanarIntrinsicsConfig,
  type PlanarIntrinsicsExport,
  type PlanarIntrinsicsInput,
} from "@vitavision/calibration";

await init();

// At least three views. Points on the target in metres (z = 0), and where the
// camera sees them in pixels, in the same order.
const dataset: PlanarIntrinsicsInput = {
  views: images.map(({ board, corners }) => ({
    obs: { points_3d: board, points_2d: corners },
    meta: null,
  })),
};

// A config is read whole: change the default.
const config: PlanarIntrinsicsConfig = JSON.parse(defaultPlanarIntrinsicsConfig());
config.optimize.reprojection_loss = { kind: "huber", scale: 1 };

const exportJson = calibratePlanarIntrinsics(JSON.stringify(dataset), JSON.stringify(config));
const result: PlanarIntrinsicsExport = JSON.parse(exportJson);
console.log(result.camera.intrinsics, result.mean_reproj_error);

if (result.uncertainty.status === "available") {
  const { labels, covariance } = result.uncertainty;
  labels.forEach((label, i) => console.log(label, "σ", Math.sqrt(covariance[i][i])));
}

const { files }: InterchangeFiles = JSON.parse(
  exportCalibration(exportJson, "opencv", "left", 1280, 960),
);
console.log(files[0].file_name, files[0].text); // left.yml
```

## Functions

| Function | Arguments | Returns |
|---|---|---|
| `version()` | | the library's version, which is the package's |
| `defaultPlanarIntrinsicsConfig()` | | the default `PlanarIntrinsicsConfig` |
| `calibratePlanarIntrinsics(dataset, config?)` | a `PlanarIntrinsicsInput` and, if needed, a whole `PlanarIntrinsicsConfig` | the `PlanarIntrinsicsExport` |
| `exportCalibration(export, format, camera_id, width, height)` | a `PlanarIntrinsicsExport`; `"opencv"`, `"ros"` or `"kalibr"`; the camera's name, which names the file; the size of its images in pixels | the `InterchangeFiles`: the file's name and text, and in `omitted` what of the calibration the format does not hold |

Everything except the version, the format, the name and the size is a string of
JSON. The declarations have a type for each, generated from the library's JSON
Schemas.

- Input that the library refuses is thrown as an `Error` with the library's
  message. So is a camera that a format cannot hold exactly, such as one with
  `k3` for Kalibr.
- A calibration blocks until it returns: run it in a web worker.
- The default solver is `"factrs"`. `solver.backend` also takes
  `"tiny_solver"`, the default of a native build, so a config that a native
  build saved can be used as it is.
- `diagnostics.per_feature_residuals.target` has the residual of every corner.
  Its `view` and `feature` are the indices in the dataset.

The book has [an example that runs in the page](https://vitalyvorobyev.github.io/calibration-rs/book/browser.html)
and describes [the uncertainty](https://vitalyvorobyev.github.io/calibration-rs/book/uncertainty.html).

# Moving from 1.x to 2.0

Version 2.0 removes the corner settings that 1.10 deprecated and takes the corners from `chess-corners` 3.0 and `calib-targets` 0.20. Most projects need no change.

## Who has to do something

| If you | Then |
|---|---|
| set `strategy`, `covariance`, the Radon refiner or the limits of the saddle point for a corner detector | Remove the key as shown in [the next section](#removed-corner-settings). Reading the file fails until you do. |
| open a project with runs that were made with such a key | Their `export.json` still reads. The run list shows the message instead of the summary; [add the run again](#saved-projects-and-runs) to get it back. |
| use PuzzleBoards | Nothing. Corners move by a few hundredths of a pixel. With sharp squares of about 10 px or less, set the [fit radius](#corners-searched-at-twice-the-size) to 1. |
| use ChArUco boards with `upscale_2x` and the saddle point | The same, with sharp squares below about 18 px. |
| use ChArUco boards with `upscale_2x` and the centre of mass | Nothing. The corners are the same, but a board with squares of about 12 px or less can be lost. |
| use chessboards, or ChArUco boards without `upscale_2x` | Nothing. The corners are the same as in 1.10.1. |
| use ring grids, or pass observations of your own | Nothing. |
| name one of the removed types in Rust, or match on the detection detail in Python | See [Rust](#rust) and [Python](#python). |
| use the `vcal` command or the JavaScript package | No command, flag or function changed. The manifests and configurations you pass follow the first row. |

Cached detections are computed again once, because the cache belongs to the detector version.

## Removed corner settings

These keys are refused in a dataset manifest, a saved project and a detector configuration passed to `detect_target`. The error names the key and says what to write instead.

| Under `[detector.chess_corners]` | Instead |
|---|---|
| `strategy = "chess"` | Leave it out. |
| `strategy = "radon"` | Leave it out, together with its `threshold_value`, which was a fraction of the largest response. For a ChArUco board set `refiner = { saddle_point = {} }`, and `upscale_2x = true` for squares of about 35 px or smaller. |
| `refiner = { radon_locator = … }` | `refiner = { saddle_point = {} }`, and for a ChArUco board `upscale_2x` as above. |
| `max_offset`, `det_margin`, `min_abs_det` in `saddle_point` | Leave them out. They are constants. |
| `covariance` | Leave it out. Every corner counts alike, and the calibration estimates the noise from its residuals. |

For example, this ChArUco manifest of 1.x

```toml
[detector.chess_corners]
strategy = "radon"
threshold_value = 0.01
covariance = { image_noise = "estimate" }
```

becomes

```toml
[detector.chess_corners]
refiner = { saddle_point = {} }
upscale_2x = true
```

The covariances you state for your own observations (`cov_px`) and the ring grid's `covariance` stay.

## Corners searched at twice the size

The PuzzleBoard detector, and the ChArUco detector with `upscale_2x`, search the corners on the image at twice its size. In 1.x the saddle point was also fitted on that larger image. Now it is fitted on the image as given, so its patch of 5 × 5 pixels covers twice the distance. On small squares it can reach the marker or the pattern next to the corner, which pulls the fit.

RMS error on sharp rendered boards, in pixels:

| Board | Square | 1.x, radius 2 | 2.0, radius 2 (default) | 2.0, radius 1 |
|---|---|---|---|---|
| ChArUco, `upscale_2x` | 15 px | 0.021 | 0.075 | **0.015** |
| | 18 px | 0.010 | 0.017 | **0.014** |
| | 26 px | 0.007 | **0.008** | 0.013 |
| PuzzleBoard | 8 px | 0.101 | 0.120 | **0.020** |
| | 10 px | 0.022 | 0.023 | **0.013** |
| | 14 px | 0.008 | **0.008** | 0.013 |

So for sharp images with squares below about 18 px (ChArUco) or about 10 px (PuzzleBoard), set

```toml
[detector.chess_corners]
refiner = { saddle_point = { radius = 1 } }
```

and keep the default otherwise. Blur widens the corner itself, so compare both on your own images. No setting brings the fit of 1.x back. The positions with `refiner = { center_of_mass = {} }` did not change.

Corners closer than 3 px are merged into one (1.5 px before), which is why a board with squares of about 12 px or less can be lost. A view of an oblique board can also gain or lose a few corners at its far end.

## Errors

- A corner search that fails is an error, in a run, in `detect_target` and in the app. Only an image without a board gives no features.
- A removed key is `ManifestError::RemovedKey` in Rust, with the key and the replacement. In Python and JavaScript the message is the same.

## Saved projects and runs

- A **project file** or **manifest** with a removed key does not open until the key is deleted.
- A **run** keeps the manifest it was made with in its `run.json`. When that manifest has a removed key, the run is listed with the message instead of its summary. Its `export.json` is complete and reads as before. Import the run's folder to have it listed again: `Project::import_export` in Rust, `Project.import_export` in Python, or the import in the app.
- **Exports, sessions and calibration configurations** do not change.
- A **detection detail** no longer has `noise_sigma` and `median_sigma_px` in its quality, nor the rejection reason `unlocated`.

## Rust

| Module | Removed |
|---|---|
| `dataset` | `CornerStrategySpec`, `RadonLocatorSpec`, `UnmatchedCornerSpec`, `CornerCovarianceSpec`, `ImageNoiseSpec`, `CornerRefinerSpec::RadonLocator` |
| | `ChessCornersDetectorSpec::{strategy, covariance}`, `SaddlePointRefinerSpec::{max_offset, det_margin, min_abs_det}` |
| `detect` | `CornerStrategy`, `RadonLocator`, `UnmatchedCorner`, `CornerCovariance`, `ImageNoise`, `CornerRefiner::RadonLocator` |
| | `ChessCornersConfig::{strategy, covariance}`, `SaddlePointRefiner::{max_offset, det_margin, min_abs_det}` |
| | `SaddlePointRefiner::{DEFAULT_MAX_OFFSET, MAX_OFFSET_RANGE, DEFAULT_DET_MARGIN, DEFAULT_MIN_ABS_DET}` |
| | `CornerQuality::{noise_sigma, median_sigma_px}`, `PointRejection::Unlocated` |
| `dataset_runner` | `RunError::CovarianceUnsupported` |

`ManifestError::RemovedKey` is new.

## Python

No public name is removed. `RunError.kind` is never `"covariance_unsupported"` any more, and the payload types of the removed settings and of the detection detail lose the entries named above.

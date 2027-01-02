# Moving from 1.x to 2.0

Version 2.0 removes the corner settings that 1.10 deprecated, takes the corners from `chess-corners` 3.0 and `calib-targets` 0.20, places the corners of ChArUco boards with the saddle point (not with `upscale_2x`), holds a fixed `k1` or `k2` at the value you give, and has one solver instead of a choice of two. Most projects need no change.

## Who has to do something

| If you | Then |
|---|---|
| set `strategy`, `covariance`, the Radon refiner or the limits of the saddle point for a corner detector | Remove the key as shown in [the next section](#removed-corner-settings). Reading the file fails until you do. |
| open a project with runs that were made with such a key | Their `export.json` still reads. The run list shows the message instead of the summary, and a project that starts from such a run does not calibrate. [Delete the key from the run's `run.json`](#saved-projects-and-runs) to get it back. |
| choose the solver in Rust or Python (`SolverBackend`, `SolverConfig(backend=…)`) | Delete it, see [One solver](#one-solver). |
| have `solver.backend` in a saved config, session, project or run | Nothing. The files open as before and the key is ignored. |
| check configurations against the JSON Schemas, or type them with the TypeScript package | Delete `solver.backend`: the schemas and types no longer have it. |
| hold `k1` or `k2` in `camera.fix.distortion` | Give their values in a distortion seed. Without one they are now zero, see [Held radial terms](#held-radial-terms). |
| use PuzzleBoards | Nothing. Corners move by a few hundredths of a pixel, single ones by more, and corners 4 to 5 px from the image border are now found. With sharp squares of about 10 px or less, set the [fit radius](#corners-searched-at-twice-the-size) to 1. |
| use ChArUco boards without `upscale_2x` and leave `refiner` out | Nothing to edit, but the corners move and with them the calibration. They are now placed by the saddle point, see [ChArUco corners](#charuco-corners), which also has the line that brings the old default back. |
| use ChArUco boards with `upscale_2x` and set the saddle point | The corners move. Where the white gap between a corner and the nearest marker is below about 3 px, [change the setting](#corners-searched-at-twice-the-size). With squares up to about 24 px, some views lose the board and more gain it. |
| use ChArUco boards with `upscale_2x` and the centre of mass, set or by default | Nothing. A corner that both versions find has the same position, but with small squares some views gain or lose the board. |
| use chessboards | Nothing. The corners are the same as in 1.10.1. |
| use ChArUco boards without `upscale_2x` and set `refiner` | Nothing. A corner that both versions find has the same position. A strongly tilted view can gain or lose a few corners: on 1440 rendered views 6 did, up to 5 corners each. |
| use ring grids, or pass observations of your own | Nothing. |
| name one of the removed types in Rust, or match on the detection detail in Python | See [Rust](#rust) and [Python](#python). |
| use the `vcal` command or the JavaScript package | No command, flag or function changed. In JavaScript, results move within the solver's tolerance, [at most 0.005σ](#one-solver) in our tests. The manifests and configurations you pass follow the first row. |

Cached detections are computed again once, because the cache belongs to the detector version.

## Removed corner settings

These keys are refused in a dataset manifest, a saved project and a detector configuration passed to `detect_target`. The error names the key and says what to write instead.

| Under `[detector.chess_corners]` | Instead |
|---|---|
| `strategy = "chess"` | Leave it out. |
| `strategy = "radon"` | Leave it out, together with its `threshold_value`, which was a fraction of the largest response. For a ChArUco board set `upscale_2x = true` for squares of about 35 px or smaller. This is [not equal everywhere](#where-radon-found-more-boards). |
| `refiner = { radon_locator = … }` | Leave it out, and for a ChArUco board set `upscale_2x` as above. |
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
upscale_2x = true
```

The covariances you state for your own observations (`cov_px`) and the ring grid's `covariance` stay.

### Where Radon found more boards

For ChArUco boards the replacement does not find the same boards. Of 16 rendered views each, with markers of 0.75 of the square and 1 grey level of noise, which differ in where the corners fall within their pixels, `strategy = "radon"` in 1.x → the manifest above in 2.0 found the board in

| Blur σ | 10 px squares | 12 px | 14 px | 16 px | 18 px | 20 px | 22 px | 24 px | 28 px |
|---|---|---|---|---|---|---|---|---|---|
| 0.4 px | 0 → 0 | 0 → 16 | 0 → 16 | 0 → 16 | 16 → 13 | 16 → 7 | 16 → 14 | 16 → 16 | 16 → 16 |
| 0.7 px | 1 → 0 | 0 → 5 | 0 → 16 | 16 → 16 | 16 → 8 | 16 → 4 | 16 → 8 | 16 → 16 | 16 → 16 |
| 1.0 px | 16 → 0 | 0 → 0 | 0 → 10 | 16 → 12 | 16 → 10 | 16 → 14 | 16 → 10 | 16 → 14 | 16 → 16 |
| 1.5 px | 0 → 0 | 16 → 0 | 16 → 0 | 16 → 4 | 16 → 4 | 16 → 14 | 16 → 16 | 16 → 16 | 16 → 16 |

So it finds sharp boards with squares of 12 to 16 px that Radon missed, and loses some with squares below about 25 px. Replacing `radon_locator` can lose views in the same range. There, take images with more pixels per square or with better focus. With squares of about 22 px or more, also try without `upscale_2x`: at a blur of 0.7 and 1 px that found every board of 22 and 24 px squares.

## ChArUco corners

With `refiner` left out, the corners of a ChArUco board without `upscale_2x` are now placed by the saddle point with radius 2, as on chessboards and PuzzleBoards. In 1.x they were at the centre of mass of the detector's response, which is pulled toward the pixel grid. To get the old default back, write

```toml
[detector.chess_corners]
refiner = { center_of_mass = {} }
```

A project or manifest of 1.x with neither key takes the new default when it is run again. Results that are already saved do not change.

RMS corner error in pixels on rendered boards, centre of mass → saddle point, over the corners that both found. Each value is from up to 32 views, half of them frontal and half rotated and tilted:

| Blur σ | 22 px squares | 24 px | 28 px | 32 px | 40 px |
|---|---|---|---|---|---|
| 0.4 px | 0.341 → 0.017 | 0.242 → 0.015 | 0.170 → 0.015 | 0.133 → 0.015 | 0.110 → 0.015 |
| 0.7 px | 0.259 → 0.033 | 0.260 → 0.027 | 0.168 → 0.016 | 0.127 → 0.028 | 0.095 → 0.017 |
| 1.0 px | 0.228 → 0.140 | 0.209 → 0.089 | 0.172 → 0.030 | 0.135 → 0.068 | 0.083 → 0.019 |
| 1.5 px | 0.402 → 0.363 | 0.278 → 0.242 | 0.142 → 0.090 | 0.148 → 0.102 | 0.074 → 0.038 |

- **Noise, light and marker size.** The table is for markers of 0.75 of the square and noise of 1 grey level on a contrast of 190. On a second set of views, also with markers of 0.8, uneven light, a low contrast or 8 grey levels of noise, the saddle point was closer to the truth in every condition but one, where the two are about equal (0.103 against 0.098 px, strong noise and blur).
- **Blurred and tilted views** keep a few corners that are off by half a pixel or more with either method. They dominate the RMS in the last rows.
- **Boards found.** Of 1536 views with squares of 12 to 40 px, 797 → 808 gave a board. Single views can lose it, most of them with squares below about 25 px.

**With `upscale_2x` nothing changes here.** A `refiner` that is left out is the centre of mass, as in 1.x. The setting is for small squares, and there the patch of the saddle point can reach the markers. What decides is the white gap between a corner and the nearest marker: from about 3 px on, `refiner = { saddle_point = {} }` is the better choice. See [the gap between a corner and the markers](detection.md#the-gap-between-a-corner-and-the-markers).

## Corners searched at twice the size

The PuzzleBoard detector, and the ChArUco detector with `upscale_2x`, search the corners on the image at twice its size. In 1.x the saddle point was also fitted on that larger image, to 81 interpolated pixels. Now it is fitted to 25 pixels of the image as given, over about the same area. On sharp images with small squares that is less accurate, and a patch of 3 × 3 pixels (`radius = 1`) is the better one.

RMS error on sharp rendered boards, in pixels. They are frontal, with a blur σ of 0.4 px and noise of 1 grey level, and the markers are 0.75 of the square:

| Board | Square | 1.x, radius 2 | 2.0, radius 2 | 2.0, radius 1 |
|---|---|---|---|---|
| ChArUco, `upscale_2x` | 15 px (gap 1.9 px) | 0.021 | 0.075 | **0.015** |
| | 18 px (2.3 px) | 0.010 | 0.017 | **0.014** |
| | 26 px (3.3 px) | 0.007 | **0.008** | 0.013 |
| PuzzleBoard | 8 px | 0.101 | 0.120 | **0.020** |
| | 10 px | 0.022 | 0.023 | **0.013** |
| | 14 px | 0.008 | **0.008** | 0.013 |

So for sharp images of a PuzzleBoard with squares below about 10 px, or of a ChArUco board where the white [gap between a corner and the nearest marker](detection.md#the-gap-between-a-corner-and-the-markers) is below about 3 px, set

```toml
[detector.chess_corners]
refiner = { saddle_point = { radius = 1 } }
```

On a ChArUco board with a narrow gap and noisy or low-contrast images, delete `refiner` instead, which is the centre of mass. Otherwise keep radius 2. Blur widens the corner itself, so compare on your own images. No setting brings the fit of 1.x back. The positions with `refiner = { center_of_mass = {} }` did not change.

The corners that are found change too:

- **Near the border.** With the saddle point, corners 4 to 5 px from the border of the image are now found.
- **Single corners.** A corner whose saddle fit is rejected stays at its centre of mass. Where the fit on the image as given is rejected and the one on the larger image was not, this corner can be clearly less accurate than before.
- **Small squares.** Corners closer than 3 px are merged into one (1.5 px before), and a view can lose or gain the whole board. Of 640 rendered ChArUco views, with squares of 10 to 32 px and a blur of 0.4 to 1.5 px, 1.x found the board in 424 and 2.0 in 437: 28 were gained and 15 lost, these with squares of 12 to 24 px. With the centre of mass 31 were gained and 1 lost.
- **Oblique boards.** A view can gain or lose a few corners at the far end of the board.

## Held radial terms

A `k1` or `k2` that `camera.fix.distortion` holds now keeps the value of your distortion seed from the first step, and is zero without a seed. In 1.x the first, linear step estimated it even so, and without a seed the calibration kept that estimate. On noise-free synthetic views of a lens with `k1 = -0.2` and `k2 = 0.05`, holding both without a seed kept `k1 = 0.07` and `k2 = -2.06`. Now both are zero.

- **If you hold `k1` or `k2` and know the value**, [give it in a distortion seed](distortion_selection.md#hold-known-radial-terms), from Rust, Python or a project. The result keeps it exactly.
- **If you hold it without a value**, the result says that the lens has no such distortion. If it has some, the reprojection error can rise and the intrinsics can get worse, because the estimate of 1.x took up a part of it. On synthetic views of a lens with `k1 = -0.2`, `k2 = 0.05` and `fx = 900`, holding both gave `fx = 877` in 1.x and gives 954 now from a planar board, and 925 and 961 from a hand-eye calibration. Leave the term free, or give its value.
- **If you hold neither**, nothing changes. A camera without a distortion model starts from a linear step without `k1` and `k2`, and reaches the same solution.

The setting is `intrinsics_init.hold_fixed_k1_k2`, which is now `true` by default. To get the calibration of 1.x back, write

```json
"intrinsics_init": { "iterations": 2, "fix_k3": true, "hold_fixed_k1_k2": false }
```

**Saved configurations, sessions and projects.** 1.x wrote the key only when it was `true`. A file without it therefore takes the new default when you run it again, and a file with `true` or `false` keeps its value. Saved results do not change until then. The run list and the comparison know which default a run was made with: a run of 1.x that held `k1` or `k2` without the key is shown as made with another configuration than a new one.

## One solver

Version 1.x could solve with either of two engines, `"tiny_solver"` or `"factrs"`, chosen in `solver.backend`. Both reached the same minimum. Version 2.0 keeps the first one, which was the default of the library, the Python package and the command line, and the setting is gone. Results of these do not change.

- **Files of 1.x open.** Every configuration that 1.x saved names `solver.backend`. Reading a configuration, session, project or run accepts the two old values and ignores them; any other value is an error that names the key. The key is not written again. Version 1.x also reads files without it. A run that was made with `"factrs"` chosen is shown as made with another configuration than its project.
- **JavaScript, and Rust built for WebAssembly.** There the default was `"factrs"`. The results move within the solver's tolerance. On 54 synthetic planar calibrations the largest change of a parameter was 0.005 of its standard deviation, with 15 % outliers and no robust loss. In 43 of them it was below 0.0001. The module is also smaller: the npm package holds 1.1 MB of WebAssembly (0.43 MB compressed), 6.1 MB (1.6 MB) before, and a planar calibration of 20 views takes about half the time.
- **A problem of your own** (`optim::problem`) that asked for `Factrs` runs now, also with a residual of your own, which was an error before.

In Rust, delete `config.solver.backend = …` and `SolveOptions::backend`. In Python, delete the argument `backend` of `SolverConfig`, and `types.SolverBackend` where you name it; `SolverConfig.from_mapping` accepts a saved one.

## Errors

- A corner search that fails is an error, in a run, in `detect_target` and in the app. Only an image without a board gives no features.
- A removed key is `ManifestError::RemovedKey` in Rust, with the key and the replacement. In Python and JavaScript the message is the same.

## Saved projects and runs

- A **project file** or **manifest** with a removed key does not open until the key is deleted.
- A **run** keeps the manifest it was made with in its `run.json`. When that manifest has a removed key, the run is listed with the message instead of its summary and cannot be compared. Its `export.json` is complete and reads as before. To get the run back, delete the key from its `run.json`, under `source.inputs.dataset.detector.chess_corners`: the date, the label, the views and the comparison all return. For a run of the app's earlier format, without a `run.json`, delete it from `manifest.json`.
- You can also **import** the run's export: `vcal project import`, `Project::import_export` in Rust, `Project.import_export` in Python, or the import in the app. That adds a new run with today's date, without the label, the view counts and the configuration, and the old one stays listed.
- A **project that starts from such a run** (`run` under `[seed]`) does not check or calibrate until the run's `run.json` is corrected, or the seed names another run.
- **Exports, sessions and calibration configurations** of 1.x open. [The solver setting](#one-solver) is ignored, and a session or configuration that holds `k1` or `k2` takes [the new default](#held-radial-terms) when it is run again.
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
| `optim` | `SolverBackend`; `problem::SolveOptions::backend` |
| the workflows | `SolverConfig::backend` |

`ManifestError::RemovedKey` is new.

## Python

`types.SolverBackend` and the field `SolverConfig.backend` are removed. `RunError.kind` is never `"covariance_unsupported"` any more, and the payload types of the removed settings and of the detection detail lose the entries named above.

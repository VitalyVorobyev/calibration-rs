# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **A laser line that scatters on the pattern under a cover.**
  `LaserScatter` gains `Pattern` (`"pattern"` in JSON) beside `CoverTop`:
  the laser's sheet refracts entering a clear cover, scatters on the pattern
  (an e-ink pigment under a display's front glass), and the cameras see the
  line through the cover. The three laser workflows model both refractions
  exactly, in either laser residual and on both solvers, and an estimated
  thickness is informed by the laser lines as before. The model traces each
  laser ray from the apex of its fan, so the workflows take the apexes, in
  each camera's frame in metres: `LaserlineDeviceConfig::laser_apex` and
  `RigLaserlineDeviceConfig::laser_apexes_cam` (`laserline.laser_apexes_cam`
  in the joint rig hand-eye laser calibration). They are required with
  `pattern` (there is no default; values from the mechanical design serve,
  5 mm at 0.2 m moving a plane by 1 to 2 µm) and unused otherwise.
  `LaserlineParams::laser_apex` and
  `RigHandeyeLaserlineParams::laser_apexes_cam` carry them in the optimizer's
  parameters. Declaring the wrong surface biases the planes: on a synthetic
  rig with a 1.5 mm cover, a line on the pattern fitted as `cover_top` puts
  the planes 200 µm short of the light, and fitted with no cover 170 to
  210 µm beyond it. Python: `LaserScatter` accepts `"pattern"`, and the two
  configs carry the apexes. Configs and exports without `pattern` are
  unchanged, as are their results.
- **A cover in the single-camera hand-eye calibration.**
  `SingleCamHandeyeConfig` gains the `target` group with a stated cover
  thickness, applied in the intrinsics stage and the hand-eye bundle
  adjustment; the export carries `target_cover`, and the manifest accepts
  `target_cover` on the `single_cam_handeye` topology. One camera cannot
  estimate the thickness, so that is an error, as is a blur shift there.
  With the robot poses tying the views together the cover is not absorbed
  by the poses: on a synthetic camera with exact robot poses, leaving a
  1.5 mm cover out puts the target 0.67 mm off along its normal. Python:
  `SingleCamHandeyeConfig.target`, `SingleCamHandeyeExport.target_cover`.
  Without a cover every result is unchanged.
- **Book: a display is a stack of layers.** *A Target Behind Glass* now
  says why one cover with a stated index describes a stack of cover lens,
  light guide and adhesive (the fitted thickness is the total solid
  thickness; an air gap changes neither the corners nor a line on the
  pattern), and how to tell where a laser line scatters.

## [1.4.0] - 2026-12-14

### Changed defaults (results move)

This minor release changes calibration results. By the maintainer's
decision it ships in 1.x, as an exception to this project's rule that a
default which moves numbers waits for a major release. No API, schema or
file format breaks.

- **Chessboards and PuzzleBoards place their corners with the
  saddle-point refiner by default.** Under the ChESS strategy, an omitted
  `detector.chess_corners.refiner` now means `{ saddle_point = {} }` at
  its default tuning (a 5 × 5 px patch; for a PuzzleBoard, scaled for the
  detector's 2× upscaled copy as an explicit one is). Before, it meant
  ChESS's centre of mass.
- **Why.** The centre of mass pulls each corner toward the pixel grid by
  an amount that depends on where the corner sits within its pixel, a
  systematic error that shows on real captures without a ground truth
  and that the saddle fit removes. The saddle point also scatters the
  corners less, costs about the same time, and kept every board the
  centre of mass found.
- **What is not shown.** That calibrated parameters come out more
  accurate: a lower reprojection error is a closer fit, not a closer
  estimate, and no capture compared has a ground truth. A robot's
  prediction of views left out of the calibration, the one external
  check, was unchanged on one robot chessboard, 4 % worse on another, and
  unchanged on three robot PuzzleBoards.
- **What moves.** Corner positions move by about 0.1 px. On the regression
  suite's chessboards the reprojection error falls by 8–42 % and the
  intrinsics move by up to 4.9 px, each within 1.4 standard deviations of
  the earlier estimate. A view can gain a board it had none for, because
  the board is assembled from the refined positions (a suite dataset gains
  one view of 54 corners). On the bench's PuzzleBoards the reprojection
  error falls on every camera but one (by up to 24 %; one is 0.7 %
  higher), the intrinsics move within 1.8 standard deviations, and up to
  1.3 % of the corners are lost, all at the edge of the visible board.
- **Getting the old numbers back:** `refiner = { center_of_mass = {} }`
  under `[detector.chess_corners]` (JSON `{"center_of_mass": {}}`, Rust
  `CornerRefiner::CenterOfMass(CenterOfMassRefiner::new())`).
- **Caches re-key themselves.** The chessboard and PuzzleBoard
  detectors' output revisions are part of every detection-cache key, so
  nothing they cached in an earlier release is reused.
- ChArUco boards, the Radon strategy and ring grids are unchanged.

### Added

- `refiner = { center_of_mass = {} }` (`CornerRefinerSpec::CenterOfMass`,
  `CornerRefiner::CenterOfMass`, with the empty settings types
  `CenterOfMassRefinerSpec` and `CenterOfMassRefiner`): ChESS's own centre
  of mass with no refiner, the corner placement of ChESS when `refiner` is
  left out, named. It needs the ChESS strategy.

## [1.3.0] - 2026-12-13

### Added

- Corner refiners, opt-in: `detector.chess_corners.refiner` chooses how
  each corner is placed to sub-pixel accuracy, for chessboard, ChArUco and
  PuzzleBoard targets alike, its pixel quantities in pixels of the given
  image. `{ saddle_point = {} }` is the corner detector's saddle-point
  image refiner (a quadratic fit to the image around each corner, under
  either strategy; optional `radius` 1–16 px, `max_offset` 0–16.5 px,
  `det_margin`, `min_abs_det`); it never removes a corner: one it rejects
  keeps its ChESS centre-of-mass (or Radon peak-fit) position.
  `{ radon_locator = {} }` is ChESS located by Radon: ChESS finds the
  corners and each moves to the nearest corner of a whole-image Radon
  detection within `max_distance_px` (0.05–4 px, default 1), at a Radon
  response floor of `threshold_value` (default 0.05); it needs the ChESS
  strategy. A corner without a Radon corner is dropped and listed in the
  detection detail as an `unlocated` rejected point (`on_unmatched =
  "drop"`, the default), or kept at its ChESS position (`"keep_chess"`).
  A bare `refiner = "saddle_point"` is refused with the table spelling.
  Left out, every detection is the same as before, bit for bit. In Rust,
  `ChessCornersConfig::refiner` (`CornerRefiner`, `SaddlePointRefiner`,
  `RadonLocator`, `UnmatchedCorner`, with the defaults and ranges as
  associated constants) and the manifest's
  `ChessCornersDetectorSpec::refiner` (`CornerRefinerSpec`,
  `SaddlePointRefinerSpec`, `RadonLocatorSpec`, `UnmatchedCornerSpec`);
  `PointRejection::Unlocated` in the detail; in Python, the manifest
  payload and `types.CornerRefinerSpec`; in the app, the detector
  settings' Refiner, with the defaults read from the back end.
- PuzzleBoard targets honour `detector.chess_corners` (strategy,
  thresholds, refiner), which they used to refuse. `covariance` stays
  refused for them: the PuzzleBoard detector reports no corner covariance.
  Under the ChESS strategy its corner detector runs on the image upscaled
  2×, where `threshold_value` and `min_corner_strength` act.
- A PuzzleBoard cut from anywhere on the 501 × 501 master pattern:
  `origin_row` and `origin_col` in the target (`TargetSpec::Puzzleboard`,
  `TargetSpec::puzzleboard_with_origin`, `PuzzleboardConfig::with_origin`),
  both 0 when left out, the master's top-left corner as before. The board's
  target points stay in its own frame whatever the origin. An origin that
  puts the board past the master pattern is refused before detection. The
  app's target form shows them.

### Changed

- Documentation: the distortion-aware ring-grid detection measured on
  rendered images. On Blender-rendered replays of real calibration cells
  (real poses and lenses, rendered pixels with ground truth), the option
  brings the detections, the focal lengths and the hand-eye translation
  closer to the truth, as on the ideal images measured before, but the
  hand-eye rotation got worse on two of three runs: it follows the
  reference camera's principal-point error, which the option does not by
  itself improve. The detection chapter has the numbers.

## Older releases

Earlier releases are archived verbatim in the [repository](https://github.com/VitalyVorobyev/calibration-rs/tree/main/docs/changelog), one file per version:

- [`1.2.0`](https://github.com/VitalyVorobyev/calibration-rs/blob/main/docs/changelog/1.2.0.md) - 2026-12-12
- [`1.1.0`](https://github.com/VitalyVorobyev/calibration-rs/blob/main/docs/changelog/1.1.0.md) - 2026-12-10
- [`1.0.0`](https://github.com/VitalyVorobyev/calibration-rs/blob/main/docs/changelog/1.0.0.md) - 2026-12-08
- [`1.0.0-rc.4`](https://github.com/VitalyVorobyev/calibration-rs/blob/main/docs/changelog/1.0.0-rc.4.md) - 2026-12-07
- [`1.0.0-rc.3`](https://github.com/VitalyVorobyev/calibration-rs/blob/main/docs/changelog/1.0.0-rc.3.md) - 2026-12-03
- [`1.0.0-rc.2`](https://github.com/VitalyVorobyev/calibration-rs/blob/main/docs/changelog/1.0.0-rc.2.md) - 2026-12-01
- [`1.0.0-rc.1`](https://github.com/VitalyVorobyev/calibration-rs/blob/main/docs/changelog/1.0.0-rc.1.md) - 2026-11-18
- [`0.18.0`](https://github.com/VitalyVorobyev/calibration-rs/blob/main/docs/changelog/0.18.0.md) - 2026-11-06
- [`0.17.0`](https://github.com/VitalyVorobyev/calibration-rs/blob/main/docs/changelog/0.17.0.md) - 2026-11-06
- [`0.16.0`](https://github.com/VitalyVorobyev/calibration-rs/blob/main/docs/changelog/0.16.0.md) - 2026-11-04
- [`0.15.0`](https://github.com/VitalyVorobyev/calibration-rs/blob/main/docs/changelog/0.15.0.md) - 2026-11-03
- [`0.14.0`](https://github.com/VitalyVorobyev/calibration-rs/blob/main/docs/changelog/0.14.0.md) - 2026-11-03
- [`0.13.0`](https://github.com/VitalyVorobyev/calibration-rs/blob/main/docs/changelog/0.13.0.md) - 2026-11-03
- [`0.12.0`](https://github.com/VitalyVorobyev/calibration-rs/blob/main/docs/changelog/0.12.0.md) - 2026-11-02
- [`0.11.0`](https://github.com/VitalyVorobyev/calibration-rs/blob/main/docs/changelog/0.11.0.md) - 2026-11-01
- [`0.10.0`](https://github.com/VitalyVorobyev/calibration-rs/blob/main/docs/changelog/0.10.0.md) - 2026-10-31
- [`0.9.0`](https://github.com/VitalyVorobyev/calibration-rs/blob/main/docs/changelog/0.9.0.md) - 2026-09-29
- [`0.8.3`](https://github.com/VitalyVorobyev/calibration-rs/blob/main/docs/changelog/0.8.3.md) - 2026-09-28
- [`0.8.2`](https://github.com/VitalyVorobyev/calibration-rs/blob/main/docs/changelog/0.8.2.md) - 2026-09-27
- [`0.8.1`](https://github.com/VitalyVorobyev/calibration-rs/blob/main/docs/changelog/0.8.1.md) - 2026-09-07
- [`0.8.0`](https://github.com/VitalyVorobyev/calibration-rs/blob/main/docs/changelog/0.8.0.md) - 2026-08-16
- [`0.7.0`](https://github.com/VitalyVorobyev/calibration-rs/blob/main/docs/changelog/0.7.0.md) - 2026-07-10
- [`0.6.0`](https://github.com/VitalyVorobyev/calibration-rs/blob/main/docs/changelog/0.6.0.md) - 2026-06-17
- [`0.5.1`](https://github.com/VitalyVorobyev/calibration-rs/blob/main/docs/changelog/0.5.1.md) - 2026-05-23
- [`0.5.0`](https://github.com/VitalyVorobyev/calibration-rs/blob/main/docs/changelog/0.5.0.md) - 2026-05-21
- [`0.4.0`](https://github.com/VitalyVorobyev/calibration-rs/blob/main/docs/changelog/0.4.0.md) - 2026-04-29
- [`0.3.0`](https://github.com/VitalyVorobyev/calibration-rs/blob/main/docs/changelog/0.3.0.md) - 2026-04-12
- [`0.2.0`](https://github.com/VitalyVorobyev/calibration-rs/blob/main/docs/changelog/0.2.0.md) - 2026-03-07
- [`0.1.2`](https://github.com/VitalyVorobyev/calibration-rs/blob/main/docs/changelog/0.1.2.md)

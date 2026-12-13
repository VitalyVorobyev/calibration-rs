# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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

## [1.2.0] - 2026-12-12

### Added

- Distortion-aware ring-grid detection, opt-in:
  `detector.ringgrid.distortion_aware = {}` in a manifest makes a run
  calibrate once, detect every camera's rings again through its calibrated
  lens, and calibrate again; the second calibration is the result. Without
  a lens model a ring's centre is pulled towards the principal point on a
  strongly distorting lens, more for larger rings. On synthetic views with
  `k1 = −0.38`, photometric centres detected through the true lens went
  from 0.31 px to 0.10 px RMS (part of the pull remains: the photometric fit still
  works in the image), and the run's focal length from 1.75 px to 0.58 px off the
  truth. Against the truth of replayed real three- and six-camera rigs
  (real poses and lenses, ideal synthetic images, no noise), every
  calibrated quantity moved closer: the worst focal-length error, for
  example, from 0.90 to 0.17 px, 0.37 to 0.08 px and 0.44 to 0.06 px. On
  real captures the gain is not yet shown. A run takes about four
  times as long (six synthetic views of one camera, no detection cache).
  `DatasetRun`, `vcal calibrate`, project runs and Python's
  `calibrate_dataset` honour it; the result and a project run's record keep
  the first pass (`FirstPass`). A camera whose first calibration fails the
  run's quality checks, or whose lens cannot map its image one to one (a
  pixel it cannot map back, or a fold inside the image), keeps its plain
  detections (`LensFallback`); a second calibration that fails leaves the
  first as the result, with `FirstPass::second_pass_error` saying why.
  `vcal calibrate` prints each camera's first pass and writes it to
  `first_pass.json`. The input builders and `detect_target` refuse the key
  (`RunError::DistortionAware`). `detection_detail_through` and
  `cached_detection_through` (and a `lens` argument in Python) return the
  detection the second pass made through a lens, and
  `FirstPass::detection_lens` names the lens the result's detections of a
  camera went through; the app shows the latest run's. The dataset crate
  gains `RinggridDistortionAwareSpec`. The book states the ring-size limit
  for such lenses (at most 18–20 px outer radius in the image).
  Compatibility: a manifest that sets the key does not load in 1.1.x
  (`RinggridDetectorSpec` refuses unknown fields), and neither does the
  project run record of such a run, which carries its manifest (1.1.x lists
  the run as unreadable); the record's `first_pass` key itself is one that
  1.1.x readers ignore.

- `intrinsics_init.hold_fixed_k1_k2` now covers fisheye cameras: a
  Kannala-Brandt `k1`, `k2` the camera holds is held at the distortion
  seed's value in the bearing-based initializer, instead of at zero, so the
  initial focal length, principal point and poses are estimated under the
  lens's distortion. Off (the default) the fisheye initializer holds them at
  zero as before, and an unseeded camera starts as before either way.
- `init::estimate_equidistant_intrinsics_with_held` runs the fisheye
  initializer with the coefficients it does not fit held at given values
  (`k3`, `k4` always, `k1`, `k2` where the options do not fit them); a
  non-finite value is refused with an invalid-input error.
- The target cover reaches the laser workflows. The laser line scatters on
  the cover's top surface and is seen directly, so both laser residuals
  intersect each laser pixel's ray with the plane the cover's thickness
  above the pattern, on the camera's side; the corners are still seen
  through the cover. The joint rig hand-eye laser calibration takes the
  cover from `handeye.target` (an estimated thickness is refined in the
  joint stage, where the laser lines inform it too);
  `LaserlineDeviceConfig` gains a `target` group taking a stated thickness;
  a rig laserline device takes the cover of its upstream calibration,
  `RigUpstreamCalibration::target_cover` (filled from a rig hand-eye
  export, its thickness σ entering the planes' covariance). The laser
  exports carry `target_cover`. The manifest accepts `target_cover` on the
  `laserline_device` (stated) and `rig_handeye_laserline` topologies.
  Where the laser line scatters is declared on the cover,
  `TargetCoverSpec::laser_scatter` (`LaserScatter::CoverTop`, the cover's
  top surface), with no default: a laser workflow with a cover and no
  `laser_scatter` is refused before any work, and a rig hand-eye export
  carries the declaration to its laser fits. On
  the factrs solver, a cover together with refined robot poses in the joint
  laser calibration is refused when the config is set; the default solver
  runs it. Without a cover every result is unchanged.

### Changed

- **Detectors.** `calib-targets` 0.18 (with `chess-corners` 2.1.1) and
  `ringgrid` 0.19.3. Chessboard and PuzzleBoard corners are unchanged on
  the public datasets; on the stereo ChArUco set 0.4 % more corners are
  kept, at the same residuals. Ring grids keep a slightly different
  set of markers: on fifteen real ring-grid calibrations the point count
  changes by −0.8 % to +10.5 % and the mean and RMS reprojection errors by
  at most 1.5 %, in both directions. The detection cache is rebuilt on the
  next run.

### Fixed

- A rig of tilted (Scheimpflug) cameras initialized from scratch now keeps
  every parameter a camera's fix lists hold at its initial value through
  the per-camera stage. The wide multi-start over linear tilt seeds replaced
  held intrinsics, tilt and distortion with each seed's values (a held `k1`
  restarted at zero), and the re-solve of a badly fitting camera from the
  rig's well-fitted ones started held parameters at those cameras' values
  and freed held intrinsics. Configs that hold no parameter beyond the
  defaults run as before.
- Single-camera hand-eye now starts the intrinsics solve of a Scheimpflug
  camera from a seeded tilt, bounded around it, as planar intrinsics does.
  Before, it ran the unseeded tilt search, which keeps the tilt within
  ±0.30 rad of zero, so a seed beyond that window could not be reached.
  Runs without a tilt seed are unchanged.

## Older releases

Earlier releases are archived verbatim in the [repository](https://github.com/VitalyVorobyev/calibration-rs/tree/main/docs/changelog), one file per version:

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

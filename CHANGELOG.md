# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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

## [1.1.0] - 2026-12-10

### Added

- `optim::problem::SolveOptions` gains `verbosity`, `min_abs_decrease`,
  `min_rel_decrease` and `min_error`, so a solve of your own residuals can
  tune the Levenberg–Marquardt cost-decrease and cost-floor stops and print
  its progress. The defaults are the solver's (quiet, both decrease stops
  off, a floor of 10⁻¹⁰), so existing solves are unchanged; a negative or
  non-finite threshold is refused with an invalid-input error. The
  documentation of `SolveTermination::NoAcceptedStep` now says what it
  means: no damped step was accepted, the solution is the last accepted
  state, and the stop counts as convergence without by itself certifying
  a minimum.
- Robust rig initialization for target poses with outliers:
  `init::estimate_extrinsics_from_cam_target_poses_robust` averages each
  camera link and each view's target pose with Huber weights and an optional
  rejection cutoff, starting from the medoid. `init::average_isometries_robust`
  exposes the robust pose average on its own, and `init::RobustMeanOptions`
  (rotation and translation scales required, JSON-serializable) controls
  both; `RobustMeanOptions::validate` checks a configuration up front. The
  existing `estimate_extrinsics_from_cam_target_poses` is unchanged.
- The linear distortion fit can hold `k1` and `k2` at known values:
  `DistortionFitOptions` gains `fixed_k1` and `fixed_k2` (default `None`,
  estimated, as before; a JSON options object without them reads as
  before). The iterative pinhole and Scheimpflug initializers honour them
  through their `distortion_opts`, and the returned camera carries the held
  values exactly.
- `init::estimate_intrinsics_iterative_with_seed` starts the iterative
  pinhole initializer from a known camera instead of Zhang's estimate.
- The tilt-aware Scheimpflug initializer is now in the facade's `init`
  module (`estimate_scheimpflug_intrinsics_iterative`, its options and
  result), with `estimate_scheimpflug_intrinsics_iterative_with_seed`, which
  adds a known camera and sensor tilt to the tilt search.
- Robust rig initialization in the rig workflows: the rig extrinsics, rig
  hand-eye and joint rig laser configs take `rig.pose_averaging`
  (`common::config::PoseAveraging`), `{"kind": "mean"}` by default or
  `{"kind": "robust", "rotation_scale": …, "translation_scale": …}`, so a few
  bad per-camera target poses do not pull the initial rig. `step_rig_init`
  takes the same field in `RigInitOptions` to override the config for one
  call. Invalid scales fail config validation before any step runs. The
  default and its results are unchanged, and a config with the mean leaves
  the key out of its JSON. In Python: `RigConfig.pose_averaging` and
  `RigInitOptions.pose_averaging`, a `MeanPoseAveraging` or a
  `RobustMeanOptions`.
- `intrinsics_init.hold_fixed_k1_k2` (default `false`, off as before; a
  config without the key reads as before and the default does not write
  it): every workflow's linear stage holds `k1` and `k2` wherever the
  camera does not estimate them, at the distortion seed's value of that
  name, else zero, so Zhang's method estimates the intrinsics under the
  distortion the non-linear solves keep. Off, those terms are fitted
  linearly and a held one stays at that fit. Python:
  `IntrinsicsInitConfig(hold_fixed_k1_k2=True)`.

### Fixed

- A Scheimpflug camera's held parameters keep their initial values through
  the tilted solve's starting sweeps. With a seeded tilt, planar intrinsics
  swept and pre-fitted the low-order radial terms whatever `camera.fix` held,
  so a held `k1`, `k2` or division `lambda` ended at the sweep's value
  instead of its seed; a held leading term is now not swept and held terms
  stay out of the pre-fit. The staged tilt multi-start (the planar cold start
  and the tilted camera solve of the laserline device, the single-camera
  hand-eye and the rigs) replaced a held `tilt_x` or `tilt_y` with its sweep
  values; a held component is now not swept. Configurations that hold none
  of these parameters give the same results as before.

## Older releases

Earlier releases are archived verbatim in the [repository](https://github.com/VitalyVorobyev/calibration-rs/tree/main/docs/changelog), one file per version:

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

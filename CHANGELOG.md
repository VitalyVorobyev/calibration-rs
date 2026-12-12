# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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

## [1.0.0] - 2026-12-08

The first stable release. From 1.0.0 on, the public API of the
`vision-calibration` facade and its sibling crates, the Python package, the
JSON schemas of configs, manifests, saved sessions and exports, and the
meaning of every result follow Semantic Versioning: a release that breaks
any of them is a new major version. 1.0.0 has no API change from
1.0.0-rc.4; this section sums up everything since 0.18.0.

```toml
vision-calibration = "1"
```

```bash
pip install vision-calibration
cargo install vision-calibration-cli
```

### Migration from 0.18

A session saved by 0.18 does not load (every problem type's session
`schema_version` moved): rerun it. Saved configs, manifests and exports need
the edits below; a key that moved is refused with an error, never read
without its setting.

#### Rust: paths and names

- `vision_calibration::prelude` is gone; import from the modules
  (`core::{PlanarDataset, View, …}`, `planar_intrinsics::PlanarIntrinsicsProblem`,
  `session::CalibrationSession`). Every type has one path.
- The seeds and results of stages that several workflows run live in
  `common`:

  | 0.18 | 1.0 |
  |---|---|
  | `planar_intrinsics::IntrinsicsManualInit`, `single_cam_handeye::IntrinsicsManualInit` | `common::IntrinsicsManualInit` |
  | `rig_extrinsics::IntrinsicsManualInit`, `rig_handeye::IntrinsicsManualInit` | `common::RigIntrinsicsManualInit` |
  | `planar_intrinsics::IntrinsicsInitResult`, `single_cam_handeye::IntrinsicsInitResult` | `common::IntrinsicsInitResult` |
  | `rig_extrinsics::IntrinsicsInitResult`, `rig_handeye::IntrinsicsInitResult` | `common::RigIntrinsicsInitResult` |
  | `planar_intrinsics::IntrinsicsOptimizeResult`, `single_cam_handeye::IntrinsicsOptimizeResult` | `common::IntrinsicsOptimizeResult` |
  | `rig_extrinsics::IntrinsicsOptimizeResult`, `rig_handeye::IntrinsicsOptimizeResult` | `common::RigIntrinsicsOptimizeResult` |
  | `rig_extrinsics::RigOptimizeResult`, `rig_handeye::RigOptimizeResult` | `common::RigOptimizeResult` |
  | `rig_extrinsics::{RigManualInit, RigPoses, RigInitResult}` (and the `rig_handeye` copies) | `common::{RigManualInit, RigPoses, RigInitResult}` |
  | `single_cam_handeye::HandeyeOptimizeResult`, `rig_handeye::HandeyeOptimizeResult` | `common::HandeyeOptimizeResult` |
  | `dataset::Topology`, `common::ExportKind` | `dataset::ProblemKind` (same JSON values) |
  | `mvg::MvgError` | `mvg::Error` |
  | `mvg::solvers::dlt_homography_ransac` | `mvg::robust::estimate_homography` (over `Correspondence2D`, returns `HomographyEstimate`) |

- Results that were tuples are named types: `fundamental_8point_ransac`
  returns `FundamentalEstimate`, `init::pnp::dlt_ransac` returns
  `PoseEstimate { cam_se3_world, inliers }`, `decompose_essential` returns
  `Vec<PoseCandidate>` and `epipolar_line_distance` returns
  `EpipolarLineDistance`.
- `dataset_runner::calibrate_dataset` is the builder `DatasetRun`:

  ```rust
  // 0.18
  let run = calibrate_dataset(&spec, dir, Some(config), Detection::Cached(&cache), None, &RunControl::default())?;
  // 1.0
  let run = DatasetRun::from_manifest(dir.join("dataset.toml"))?
      .config(config)
      .cache_dir(".detections")
      .calibrate()?;
  ```

#### Rust: building and matching types

- Public structs and enums are `#[non_exhaustive]`: outside the library
  build them with `Type::new(..)` or from `Default` with the fields assigned
  after, end a pattern over their fields with `..`, and give a `match` a
  wildcard arm. `CameraParams` has `with_projection`, `with_distortion`,
  `with_sensor` and `with_intrinsics`; `RansacOptions::new(thresh)` takes
  `with_max_iters`, `with_min_inliers`, `with_confidence`, `with_seed` and
  `with_refit_on_inliers`.

  ```rust
  // 0.18
  let config = ChessboardConfig { rows: 17, cols: 28, square_size_m: 0.02, chess_corners: None };
  // 1.0
  let config = ChessboardConfig::new(17, 28, 0.02);
  ```

- `CalibrationSession` keeps its fields behind methods: `config()`,
  `exports()`, and `set_config` / `update_config`, which validate. The
  step-function plumbing and the mutable accessors are no longer public.
- Signatures name only the library's own types and `nalgebra`:
  `Error::Serde`, `RunError::BadGlob` and the like carry a `String`, and
  `common::read_export`, `calibrated_cameras` and `check_export_version`
  take the export's JSON text (`&str`).
- `mvg::dense::GrayImage::new`, `DisparityMap::new` and
  `StereoRectification::rectify_image` return a `Result` instead of
  panicking; read the images through `width()`, `height()` and `data()`.

#### Session outputs and seeds

- Session outputs name poses as the exports do. A camera's extrinsics are
  `cam_se3_rig`, rig frame to camera frame, **the inverse** of 0.18's
  `cam_to_rig`; a hand-eye result is one mode-tagged
  `common::HandeyeSolution` (`handeye_pose()`, `target_pose()`, `mode()`;
  a `HandeyeEstimate`'s mode is `params.handeye.mode()`):

  | 0.18 | 1.0 |
  |---|---|
  | `RigExtrinsicsParams.cam_to_rig`, `.rig_from_target` | `cam_se3_rig` (inverted), `rig_se3_target` |
  | `HandeyeParams.cam_to_rig`, `RigHandeyeLaserlineParams.cam_to_rig` | `cam_se3_rig` (inverted) |
  | `HandeyeParams.handeye` and `.target_poses`; `RigHandeyeLaserlineParams.handeye` and `.target_ref` | `.handeye: HandeyeSolution` |
  | `LaserlineParams.poses`, `.plane` | `cam_se3_target`, `laser_plane` |
  | `poses` / `target_poses` of the intrinsics seeds and results; rig `per_cam_target_poses` | `cam_se3_target` |
  | `planes_cam` (`RigHandeyeLaserlineParams`, `PlaneManualInit`, `JointManualInit`) | `laser_planes_cam` |
  | `RigHandeyeLaserlineEstimate.planes_rig`, `.mean_reproj_error_px` | `laser_planes_rig`, `mean_reproj_error` |

- A hand-eye seed is one value per mode: `HandeyeManualInit::EyeInHand {
  gripper_se3_rig, base_se3_target }` or `EyeToHand { … }` in a rig,
  `gripper_se3_cam` / `cam_se3_base` for one camera, each pose optional;
  `HandeyeManualInit::unseeded(mode)` replaces `Default`. A seed of the
  other mode than the config's is an error. `HandeyeInitResult.handeye`
  holds the initial solution.
- `RigManualInit` seeds the rig poses as one `poses:
  Option<RigPoses>` (`RigPoses::new(cam_se3_rig, rig_se3_target)`).
- `RigHandeyeConfig` has no `manual_init`: seed a run with
  `rig_handeye::step_intrinsics_init_all_with_seed`, or give a dataset or
  project run a seed.
- `RigLaserlineDeviceInput` has no `initial_planes_cam`: seed the planes
  with `step_init_with_seed(PlaneManualInit { laser_planes_cam })`.
- The laserline device input (`LaserlineDeviceInput`) is a dataset,
  `LaserlineDataset::new(views)?`, in JSON `{"views": [...]}` instead of a
  bare array.
- `planar_intrinsics::step_filter` and the `rig_laserline_device` steps
  return their results (`IntrinsicsFilterResult`, `PlaneInitResult`,
  `PlaneOptimizeResult`) instead of `()`.

#### Configs

- Every config is grouped by stage, with the same group names everywhere:
  `camera`, `intrinsics_init`, the refinement stages (`optimize`,
  `intrinsics_optimize`, `rig`, `handeye_optimize`, `joint_optimize`) and
  `solver`, which holds only `max_iters`, `verbosity` and `backend`. Each
  refinement stage has its own robust loss, `reprojection_loss` for target
  features and `laser_loss` for laser residuals; to keep a 0.18 config's
  results, copy its `solver.robust_loss` into each stage's loss.

  | Problem | 0.18 | 1.0 |
  |---|---|---|
  | all | `init` or `intrinsics` | `intrinsics_init` |
  | all | `solver.robust_loss` | the stages' `reprojection_loss` / `laser_loss` |
  | `planar_intrinsics` | `fix_poses` | `optimize.fix_poses` |
  | `laserline_device`, `rig_handeye_laserline` | `calib_loss`, `calib_weight` | `reprojection_loss`, `reprojection_weight` |
  | `single_cam_handeye` | `robot_poses` | `handeye_optimize.robot_poses` |
  | `rig_laserline_device` | `laser_residual_type` | `optimize.laser_residual_type` (with `optimize.laser_loss`) |
  | `rig_handeye_laserline` | `laserline_init` | `laserline` (`optimize`, `solver`) |
  | `rig_handeye_laserline` | `joint_optimize.solver` | `solver` |
  | `rig_handeye_laserline` | `joint_optimize.fix_target_ref` | `joint_optimize.fix_target_pose` |

- `robot_poses` is tagged: `{"kind": "exact"}` or `{"kind": "refine",
  "rot_sigma": …, "trans_sigma": …, "estimate_sigma": …}` in place of a
  `refine` flag beside the sigmas (`RobotPoseConfig::Exact`,
  `RobotPoseConfig::Refine(RobotPosePrior::new(..))`).
- Every enum value is snake_case, and `RobustLoss` is tagged by `kind`:

  ```json
  // 0.18
  { "handeye_mode": "EyeToHand", "laser_loss": { "Huber": { "scale": 1.0 } },
    "laser_residual_type": "PointToPlane" }
  // 1.0
  { "handeye_mode": "eye_to_hand", "laser_loss": { "kind": "huber", "scale": 1.0 },
    "laser_residual_type": "point_to_plane" }
  ```

#### Manifests and exports

- A manifest's `version = 1` is required, and every export carries
  `"schema_version": 1` after `kind`; add them to saved files. An export of
  another version is refused with an error naming both.
- `image_noise = { known = σ }` is `{ stated = σ }`, and a hand-eye view's
  robot pose is read only as `base_se3_gripper` (not `robot_pose`).
- The `planar_intrinsics` and `laserline_device` exports are flat, like the
  others: `camera`, `cam_se3_target` and `laser_plane` sit at the top
  level instead of under `params`.
- Pose and statistic names follow one spelling:

  | 0.18 | 1.0 |
  |---|---|
  | `camera_se3_target` | `cam_se3_target` |
  | `gripper_se3_camera`, `camera_se3_base` | `gripper_se3_cam`, `cam_se3_base` |
  | `robot_deltas` and `robot_pose_sigma` | `robot_refinement { deltas, sigma }` |
  | `per_camera_stats` | `per_cam_stats` |
  | `mean_reproj_error_px`, `max_reproj_error_px`, `reproj_histogram_px` (rig laser) | `mean_reproj_error`, `max_reproj_error`, `reproj_histogram` |
  | `mean_laser_err_m`, `mean_laser_err_px` (and `max_…`, rig laser) | `mean_laser_error_m`, `mean_laser_error_px` (and `max_…`) |
  | `target_hist_per_camera`, `laser_hist_per_camera` | `target_hist_per_cam`, `laser_hist_per_cam` |
  | residual records' `pose` | `view` |

#### Python

- Names follow Rust: `vc.ParameterUncertainty` → `vc.ParameterCovariance`,
  `vc.Camera` → `vc.CameraParams`, `vc.RigHandeyeSolution` →
  `vc.HandeyeSolution`, `dataset_runner.CalibrationResult` →
  `CalibrationExport`, and `vc.run_<problem>(...)` →
  `vc.<problem>.run_calibration(...)` (for example
  `vc.planar_intrinsics.run_calibration(input, config)`).
- The shared seeds and results are in `vision_calibration.common` and the
  package root, under the Rust names above (`vc.RigIntrinsicsManualInit`,
  `RigIntrinsicsInitResult`, `RigIntrinsicsOptimizeResult`, …). A hand-eye
  seed is `EyeInHandManualInit(gripper_se3_rig=…)` or
  `EyeToHandManualInit(…)`, and robot poses are
  `RobotPoseConfig.exact()` or `RobotPoseConfig.refine(rot_sigma=…,
  trans_sigma=…, estimate_sigma=…)`.
- `calibrate_dataset` returns a `DatasetCalibration`: the export is
  `run.export`, beside `image_sizes`, `usable_views` and the rejected
  detections.
- `vision_calibration.types` holds only the generated payload types and
  `ProgressCallback`: `Transform` is `Iso3`, `IntrinsicsPayload` is
  `FxFyCxCy`, `DistortionPayload` is `DistortionParams`, and so on.
- Invalid input raises `ValueError`, also from the solver (it was
  `RuntimeError`).

### Added

- **Calibration projects.** A calibration is a folder: a dataset manifest,
  the runs made from it with their exports, quality reports and the images
  they used, and a detection cache (`project`, `Project::calibrate`, in
  Python and `vcal check` / `vcal run` / `vcal project`). A run can start
  from a device seed (`device_seed::DeviceSeed`, from a device spec or an
  earlier run; `vcal seed from-runs`), and the runs of one device can be
  listed and compared across projects (`project::scan_library`).
- **Analysis of a calibration.** `analysis::compare_camera_models` scores
  candidate camera models on held-out views; `compare_runs` and
  `projection_difference` compare calibrations against their stated
  uncertainty; `residual_map` estimates the systematic part of the
  residuals over the image and `distortion_map` shows what the lens and
  sensor do to each ray; `fit_focus` fits the plane of sharp focus to the
  measured blur and, given the pixel pitch and pupil magnification
  (`FocusLens`), the sensor tilt it implies, with its covariance. The
  quality report checks parameter conditioning, and an export whose solve
  did not converge carries `diagnostics.last_iterate_covariance`.
- **Target models.** Opt-in, each leaving results unchanged when off: a
  transparent cover over the target (`target.cover`, thickness stated or
  estimated in a rig), feature centres that shift with measured blur
  (`target.blur_shift`), ring-centre covariance weighting
  (`[detector.ringgrid] covariance`), and measured blur per corner and per
  photometric ring centre (`measure_blur`, `Feature::blur`).
- **Detectors.** Ring grids on a rectangular lattice and plain ring grids
  anchored by origin dots; photometric ring centres
  (`center_method = "photometric"`) and a confidence floor
  (`min_confidence`), all under the manifest's `[detector]`.
- **Solver reports and the optimization builder.** `SolveReport` says why a
  solve stopped (`SolveTermination`); `optim::problem` takes laser planes
  and the laser residual, so a rig without robot poses can solve its
  boards, cameras and planes in one problem.
- **Robust estimation.** A RANSAC laser-plane fit
  (`LaserlinePlaneSolver::from_views_ransac`), `RansacOptions` with a
  minimum inlier fraction, and the fisheye and distortion initializers in
  `init`.
- **Robot error.** An opt-in correction of the estimated robot error for
  corner noise correlated within views (`discount_view_scatter` on the
  `refine` prior), with `robot_refinement.unresolved` naming the parts that
  are upper bounds.
- **Calibration Studio**, the desktop and browser app: from a folder of
  images to compared runs (Library, Dataset, Detect, Calibrate, Inspect,
  Compare and Device screens), with installers for macOS, Windows and Linux
  on every release, `calibration-studio-server` for the browser, and a
  read-only browser demo.
- **Documentation.** Every Rust block of the book compiles as a test; new
  chapters on writing a dataset manifest and on a rig without a robot; one
  bibliography; a Performance page measured on the public regression
  suite.

### Changed

- **Results move with the Levenberg–Marquardt stopping rule.** A solve
  stops when it is within a hundredth of a standard deviation of its
  minimum (`SolveTermination::SigmaStep`), on both backends; a solve that
  makes no headway stops as `StalledStep` and, like one that runs out of
  iterations, has no covariance. Results move by up to about 0.1σ (1σ in
  the single-camera hand-eye with estimated robot-pose priors), and a
  weakly determined parameter now reaches its minimum and agrees with its
  stated σ.
- **A Scheimpflug tilt needs lens distortion.** A camera that frees the
  sensor tilt with no distortion, or with every distortion term held at
  zero, is refused before the solve: free `k1` or hold the tilt.
- **Hand-eye workflows state fuller uncertainty.** The rig hand-eye's final
  stage refines the camera extrinsics (`handeye_optimize.refine_cam_se3_rig`
  defaults to `true`), and the joint rig hand-eye laser stage refines every
  camera parameter its warm start estimated; their stated σ now agrees with
  the Monte-Carlo scatter within 12 %. A hand-eye seed of one pose derives
  the other through the first view.
- **Detectors.** `calib-targets` 0.17 (chessboard, ChArUco, PuzzleBoard)
  keeps more corners on partly occluded boards and gives no features from
  frames it cannot label reliably; `ringgrid` 0.19 gives features only from
  views whose board position is corroborated and keeps markers in blurred
  rows. Both change detections, and the detection cache is rebuilt on the
  next run.
- **Speed.** The default solver backend runs on `tiny-solver` 0.19: solves
  are 1.5–2.9× faster with all cores and 3.0–3.7× on one thread, with the
  same results. The Python package is built on PyO3 0.30.
- Config validation errors name the full path of the field they reject
  (`solver.max_iters`, `intrinsics_init.iterations`).

### Fixed

- PuzzleBoard corners were 0.25 px too far right and down; a calibration
  from PuzzleBoard images moves its principal point by −0.25 px.
- A solve with held parameters no longer stops before its minimum, so rig
  laser planes reach the least-squares fit, and a residual with a
  non-finite Jacobian is an `Error::Numerical` instead of a reported
  convergence.
- The 5-point and 7-point solvers can no longer hang on an ill-conditioned
  sample; `mvg::decompose_homography` returns the plane normal and handles
  a homography of either sign; the Daniilidis hand-eye initialization keeps
  its accuracy when a robot motion comes near a half turn.
- A rig laser run matches its views to the upstream rig run's by their
  images instead of by position.
- Invalid inputs are errors raised before any work instead of panics or
  silently corrected values: robot poses with a non-unit quaternion or a
  reflected rotation, a region of interest past the image, non-finite
  coordinates in the closed-form solvers, coplanar points in the DLT pose
  solver, a manifest without its pose pairing.
- Python: `RigHandeyeExport.from_payload(export.to_payload())` round-trips.

The notes of 1.0.0-rc.1 to rc.4, linked under "Older releases", list every
change in full.

## [0.18.0] - 2026-11-06

### Migration

- **`vision-mvg` is module-first** (breaking). The flat re-exports at its
  crate root are gone; only `MvgError` remains there. Reach each item through
  its module: `vision_mvg::bundle_adjust::bundle_adjust`,
  `vision_mvg::pose_recovery::recover_relative_pose`,
  `vision_mvg::types::PixelMatch`, `vision_mvg::robust::estimate_essential`,
  and so on. The closed-form solvers that were re-exported from
  `vision-geometry` (`dlt_homography`, `essential_5point`, ...) are imported
  from `vision_geometry` itself. Through the facade, `mvg::bundle_adjust` is
  now only the module.

- **`mvg::error` and `mvg::degeneracy` are gone** (breaking). `mvg::MvgError`
  stays; write `Result<T, MvgError>` where you used `mvg::error::Result<T>`.
  `SceneDiagnostics` moved to `mvg::pose_recovery::SceneDiagnostics`, next to
  `RelativePose`, which holds it in `scene`.

- **`vision_mvg::types::{EssentialMatrix, FundamentalMatrix, HomographyMatrix}`
  are removed** (breaking). They were aliases of `Mat3`; use `core::Mat3`.

- **The closed-form solvers moved to `mvg::solvers`** (breaking):
  `mvg::dlt_homography` becomes `mvg::solvers::dlt_homography`, and likewise
  `dlt_camera_matrix`, `decompose_camera_matrix`, `CameraMatrixDecomposition`,
  `Mat34`, `essential_5point`, `fundamental_7point`, `fundamental_8point`,
  `decompose_essential` and `triangulate_point_linear`. The module also
  holds the RANSAC wrappers `dlt_homography_ransac` and
  `fundamental_8point_ransac` and the RQ decomposition `rq_decompose`, which
  the facade did not reach before.

- **`analysis` lists what it exports** (breaking for the items removed). It no
  longer re-exports the multi-level reprojection reports (`ReprojLevel`,
  `ReprojReport`, `LevelReport`, `LevelStats`, `RigStageReprojection` and the
  `*_report` builders) nor the helpers that build an export's per-feature
  residuals (`compute_*_residuals`, `compute_*_feature_residuals`,
  `build_feature_histogram`, `handeye_observer_se3_target`,
  `LaserResidualRecords`). They stay in `vision-calibration-pipeline`,
  `vision-calibration-core` and `vision-calibration-optim`. The quality,
  report and next-view items and the residual types that the exports hold
  are unchanged.

- **`optim::problem::Noise::Known` is now `Noise::Stated`** (breaking), the
  word `PixelNoise::Stated` already uses for a noise the caller gives.

## Older releases

Earlier releases are archived verbatim in the [repository](https://github.com/VitalyVorobyev/calibration-rs/tree/main/docs/changelog), one file per version:

- [`1.0.0-rc.4`](https://github.com/VitalyVorobyev/calibration-rs/blob/main/docs/changelog/1.0.0-rc.4.md) - 2026-12-07
- [`1.0.0-rc.3`](https://github.com/VitalyVorobyev/calibration-rs/blob/main/docs/changelog/1.0.0-rc.3.md) - 2026-12-03
- [`1.0.0-rc.2`](https://github.com/VitalyVorobyev/calibration-rs/blob/main/docs/changelog/1.0.0-rc.2.md) - 2026-12-01
- [`1.0.0-rc.1`](https://github.com/VitalyVorobyev/calibration-rs/blob/main/docs/changelog/1.0.0-rc.1.md) - 2026-11-18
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

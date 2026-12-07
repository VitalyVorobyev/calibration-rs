# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.0.0-rc.4] - 2026-12-07

The fourth release candidate, with no breaking API change from rc.3. It adds
four opt-in features, each leaving results unchanged when off: a
transparent cover over the target, a blur-coupled shift of feature
centres, ring-centre covariance weighting, and the sensor tilt implied by
the plane of sharp focus. Ring-grid detection moves to ringgrid 0.19,
which changes ring-grid results (see "Changed"). The chess corner
covariance is documented as a report, not a recommended weight.

### Added

- **A target behind glass.** The rig extrinsics, rig hand-eye and planar
  intrinsics calibrations can model a transparent plane-parallel cover over
  the target (a display's front glass, a protective plate): a `target`
  group in their configs (`TargetConfig { cover: Option<TargetCoverSpec> }`)
  or `target_cover` in the dataset manifest. The thickness is stated (held
  fixed, `{"kind": "stated", "thickness_m": …}`, `TargetCoverSpec::stated`)
  or estimated from an initial value; the refractive index is given
  (default 1.5). `TargetConfig::default().with_cover(..)` builds the group. Each camera's view of every feature is refracted at the
  cover's top surface from that camera's centre. A rig estimates the
  thickness when two or more cameras see the target in one view, and the
  export carries the cover it modelled (`target_cover`) with the standard
  deviation of an estimated thickness (`target.cover_thickness`); a planar
  calibration takes a stated thickness only, and the laser and
  single-camera hand-eye workflows refuse a cover. Without a cover,
  results are unchanged.
- **Feature centres that move with blur.** The planar intrinsics, rig
  extrinsics and rig hand-eye calibrations can model a blur shift: each
  feature's observed centre moves by `σ·c` px with its measured blur width
  `σ`, `c = (u, v)` estimated per camera (`target.blur_shift = {}`,
  `TargetConfig::blur_shift` with `BlurShiftConfig`; `BlurShift` in core).
  Each camera's solve adds the shift last, from its converged camera; a rig
  or hand-eye bundle adjustment refines the shifts when it refines the
  intrinsics. The planar export carries `blur_shift` and the rig exports
  `blur_shifts`, one per camera, with standard deviations under
  `blur_shift.u` / `blur_shift.v` (`cam<i>.blur_shift.u` / `.v` in a rig); residuals are against the
  shifted prediction. Features without a blur, or blur widths that vary by
  less than 5 % of their mean (where the shift is a principal-point shift),
  are refused before any work (`Error::MissingBlur`,
  `Error::BlurShiftUnobservable`); the joint laser calibration refuses the
  shift. Without it, results are unchanged.
- **Ring-centre covariance.** With photometric centres, the ring-grid
  detector can state each centre's error covariance and the calibration
  weights each marker by it: `covariance = {}` under `[detector.ringgrid]`
  (`RinggridDetectorSpec::covariance`; `RinggridConfig::covariance` with
  `RinggridCovariance` on the detector). The covariance is the photometric
  fit's statistical covariance plus the displacement a blur gradient
  across the marker predicts, so defocused markers count less. Positions
  and the set of markers are the same with or without it; the report gives
  σ̂₀ instead of an RMS in pixels, and a robust loss's scale is in units of
  each marker's σ. It needs `center_method = "photometric"`: with ellipse
  centres it is an error raised before detection. Off by default.
- **Sensor tilt from focus.** Given the pixel pitch and the lens's pupil
  magnification, optionally with its σ (`FocusOptions::lens`, a
  `FocusLens::new(pixel_pitch_m, pupil_magnification)` with
  `with_pupil_magnification_sigma`; `lens=vc.FocusLens(pixel_pitch_m=…,
  pupil_magnification=…)` in Python, keyword arguments only), `fit_focus` reports the sensor tilt
  the plane of sharp focus implies, in the camera model's Scheimpflug
  angles with its covariance (`FocusFit::sensor_tilt`, a `FocusTilt`; the
  view jackknife carries it again with its own covariance). It is an
  estimate independent of the lens distortion through which a calibration
  determines its tilt, so comparing the two checks the calibration. Without
  the lens data the result is unchanged.
- **Ring-marker blur.** Every photometric ring centre carries the blur its
  fit measured in `Feature::blur` (and `Features.blur_psf_px`,
  `Features.blur_cov` in Python), in the same form as a corner's measured
  blur.

### Changed

- **ringgrid 0.19.** Ring-grid detection moves to ringgrid 0.19, which
  changes ring-grid results; the detection cache is keyed by the new
  version. Markers in defocused rows that 0.16 left out are now kept, so a
  tilted or defocused capture yields more markers (on tilted-sensor
  captures 1.3 to 2.4 times as many with photometric centres, about 1.6
  times with ellipse centres) and a larger mean residual, since the added
  markers are the blurred ones; with photometric centres a marker blurred
  beyond a quarter of its outer radius is dropped. On sharp captures the
  counts rise by 5 to 64 % on the untilted ones measured, and the mean
  residual moves by less than 0.01 px. Plain boards are anchored by their origin dots in
  more blurred views, so views that yielded no features before can now be
  used. A photometric centre's confidence (and so `min_confidence`) is now
  its predicted precision rather than the edge sharpness.

### Fixed

- Python: `RigHandeyeExport.to_payload()` writes the library's whole
  export shape, so `RigHandeyeExport.from_payload(export.to_payload())`
  reads it back instead of failing on a missing `schema_version`. A result
  read from an export returns a copy of its export JSON (`.export`), every
  key included; one built from its fields writes `kind`, `schema_version`,
  `uncertainty` and empty `diagnostics` beside the keys it wrote before.

### Documentation

- The chess corner covariance (`detector.chess_corners.covariance`,
  `CornerCovariance`) is documented as a report, not a recommended weight:
  on real images weighting by it does not improve held-out accuracy, and it
  ranks corners in the wrong order
  ([chess-corners-rs issue 136](https://github.com/vitalyvorobyev/chess-corners-rs/issues/136)). The
  ring-centre covariance is not affected.

## [1.0.0-rc.3] - 2026-12-03

The third release candidate. It takes the two breaks left open after rc.2,
each listed under "Breaking" with its migration: a rig hand-eye seed now
comes only from a run, and the Python analysis result classes follow one
naming rule. The project site gains a Performance page.

### Breaking

- **`RigHandeyeConfig` has no `manual_init`.** A seed belongs to a run, not
  to a configuration: seed the per-camera intrinsics stage of a rig
  hand-eye with `rig_handeye::step_intrinsics_init_all_with_seed`, or give
  a dataset or project run a seed. `step_intrinsics_init_all` and
  `run_calibration` start unseeded: Zhang's method per camera, with the tilt
  sweep for a Scheimpflug camera. A config (JSON, or a project's `[config]`)
  that still names `manual_init` is refused as an unknown field. The saved
  sessions of `rig_handeye` and `rig_handeye_laserline` have their
  `schema_version` bumped (5), so a session saved before this release is
  refused with a version error.

  ```rust
  // before
  config.manual_init = Some(seed);
  session.set_config(config)?;
  rig_handeye::run_calibration(&mut session)?;
  // after
  session.set_config(config)?;
  rig_handeye::step_intrinsics_init_all_with_seed(&mut session, seed, None)?;
  // ...then the remaining steps, from step_intrinsics_optimize_all on
  ```

- **Python: the variant classes of the analysis results are named
  `<Variant><Noun>`**, as the distortion and relation classes already were.
  The unions, their tags and every field are unchanged. Rename on import:

  | Before | After |
  |---|---|
  | `ModelFailed` | `FailedModel` |
  | `CovarianceAvailable` | `AvailableCovariance` |
  | `CovarianceUnavailable` | `UnavailableCovariance` |
  | `NoProjectionComparison` | `UnavailableProjection` |
  | `FocusFitted` | `FittedFocus` |
  | `FocusNotCrossed` | `NotCrossedFocus` |
  | `FocusNoBlur` | `NoBlurFocus` |
  | `FocusTooFewPoints` | `TooFewPointsFocus` |
  | `FocusUndetermined` | `UndeterminedFocus` |
  | `FocusJackknifeTooFewViews` | `TooFewViewsJackknife` |
  | `FocusJackknifeUndetermined` | `UndeterminedJackknife` |

### Documentation

- The project site has a Performance page, measured on the public
  regression suite: accuracy against ground truth in units of the stated σ,
  a Monte-Carlo check of the stated σ, real-data fits with their quality
  verdict, and calibration times on both solver backends. The book's
  regression-suite chapter gives the command that regenerates it.

## [1.0.0-rc.2] - 2026-12-01

The second release candidate, and the first release with Calibration Studio
installers. It takes the breaking changes meant to land before the API
freezes at 1.0.0; each is listed under "Breaking" with its migration.

- **Projects.** A calibration is a folder: a dataset manifest, the runs made
  from it and their results, in Rust, Python and `vcal`. A run can start
  from a device seed, and the runs of a device can be compared.
- **Analysis.** Camera-model comparison on held-out views, comparison of
  calibrations against their stated uncertainty, residual and distortion
  maps, a focus fit from measured blur, and parameter conditioning in the
  quality report.
- **Calibration Studio.** The desktop and browser app covers the workflow
  from a folder of images to compared runs (Detect, Calibrate, Diagnose,
  Compare and Device screens), with a read-only demo that needs no install.
- **One vocabulary.** Session outputs name poses as the exports do, a stage
  that several workflows run returns one result type, detection settings
  live in the manifest's `[detector]`, and one builder runs a manifest.
- **Results move.** The Levenberg–Marquardt stopping rule changed, and a
  Scheimpflug tilt is no longer fitted without lens distortion; see
  "Changed".

### Breaking

- **Python: `compare_camera_models`, `fit_focus`, `compare_runs` and
  `Project.compare_runs` return typed dataclasses instead of dicts**, as
  `assess`, `residual_map` and `distortion_map` already do. Each class is
  named as the Rust result it mirrors (`ModelComparison`, `RunComparison`,
  `FocusFit`, …); a Rust enum with data is one class per variant
  (`HeldOutScore` or `ModelFailed`, `FocusFitted` or `FocusNoBlur`,
  `NestedDifferenceTest` or `NoDifferenceTest`, …), its JSON tag readable as
  `status` or `kind`, and every class's `to_payload()` returns the dict the
  functions returned before. Fixed-size vectors and matrices are tuples. A
  run to compare can now be a `vc.ComparedRun` as well as a mapping, and its
  `relation` a `vc.IndependentRelation()` or `vc.NestedRelation(smaller=…)`
  as well as the dict; `run_projection_difference` takes the same runs and
  returns as before.

  ```python
  # Before
  comparison = vc.compare_camera_models(dataset, [rational])
  best = comparison["candidates"][comparison["ranking"][0]]
  # After
  comparison = vc.compare_camera_models(dataset, [rational])
  best = comparison.candidates[comparison.ranking[0]]
  ```

  ```python
  # Before
  focus = vc.fit_focus(dataset, camera, poses, blur_limit_px=1.5)
  if focus["status"] == "fitted":
      print(focus["plane_inv_m"], focus["depth_of_field"]["near_plane_inv_m"])
  # After
  focus = vc.fit_focus(dataset, camera, poses, blur_limit_px=1.5)
  if isinstance(focus, vc.FocusFitted):
      print(focus.plane_inv_m, focus.depth_of_field.near_plane_inv_m)
  ```

  ```python
  # Before
  comparison = vc.compare_runs([first, second])
  for p in comparison["differences"][0]["cameras"][0]["parameters"]["parameters"]:
      print(p["label"], p["delta"], p["test"]["kind"])
  # After
  comparison = vc.compare_runs([first, second])
  for p in comparison.differences[0].cameras[0].parameters.parameters:
      print(p.label, p.delta, p.test.kind)
  # or, for the old dicts:
  payload = comparison.to_payload()
  ```

  ```python
  # Before and after: the runs may stay mappings
  d = vc.run_projection_difference(first, second, "cam0")  # ProjectionDifference or a reason string
  # New: the same runs as classes
  first = vc.ComparedRun(name="monday", export=monday, camera_ids=["cam0"], image_sizes=[(1280, 960)])
  second = vc.ComparedRun(name="friday", export=friday, camera_ids=["cam0"],
                          image_sizes=[(1280, 960)], relation=vc.IndependentRelation())
  d = vc.run_projection_difference(first, second, "cam0")
  ```

- **The session outputs name their poses as the exports do.** A camera's
  extrinsics are `cam_se3_rig` (rig frame → camera frame) in every session
  output, as in the exports and seeds, and the hand-eye with the static
  target's pose is one mode-tagged value, `common::HandeyeSolution` (the
  type the rig hand-eye exports already carry, its path unchanged), so an
  output can no longer pair a pose with the wrong mode, and every hand-eye
  output carries its mode:

  | Before | After |
  |---|---|
  | `RigExtrinsicsParams.rig_se3_cam` (camera → rig) | `RigExtrinsicsParams.cam_se3_rig` (rig → camera, the inverse) |
  | `HandeyeParams.rig_se3_cam` | `HandeyeParams.cam_se3_rig` (the inverse) |
  | `HandeyeParams.handeye: Iso3` and `HandeyeParams.target_poses: Vec<Iso3>` | `HandeyeParams.handeye: HandeyeSolution` (`handeye_pose()`, `target_pose()`, `mode()`) |
  | `HandeyeEstimate.mode` | `HandeyeEstimate.params.handeye.mode()` |
  | `RigHandeyeLaserlineParams.rig_se3_cam` | `RigHandeyeLaserlineParams.cam_se3_rig` (the inverse) |
  | `RigHandeyeLaserlineParams.handeye: Iso3` and `.target_ref: Iso3` | `RigHandeyeLaserlineParams.handeye: HandeyeSolution` |
  | (no mode on `RigHandeyeLaserlineEstimate`) | `RigHandeyeLaserlineEstimate.params.handeye.mode()` |
  | `HandeyeParams::new(cameras, rig_se3_cam, handeye, target_poses)` | `HandeyeParams::new(cameras, cam_se3_rig, HandeyeSolution::new(mode, handeye, target))` |
  | `HandeyeEstimate::new(mode, params, …)` | `HandeyeEstimate::new(params, …)` |
  | `RigExtrinsicsParams::new(cameras, rig_se3_cam, rig_se3_target)` | `RigExtrinsicsParams::new(cameras, cam_se3_rig, rig_se3_target)` |
  | `RigHandeyeLaserlineParams::new(cameras, rig_se3_cam, handeye, target_ref, planes)` | `RigHandeyeLaserlineParams::new(cameras, cam_se3_rig, handeye_solution, planes)` |
  | config `joint_optimize.fix_target_ref` (joint rig laser) | `joint_optimize.fix_target_pose` |

  ```rust
  // Before
  let cam_se3_rig: Vec<Iso3> = output.params.rig_se3_cam.iter().map(|t| t.inverse()).collect();
  let gripper_se3_rig = output.params.handeye; // eye-in-hand only
  // After
  let cam_se3_rig = &output.params.cam_se3_rig;
  if let HandeyeSolution::EyeInHand { gripper_se3_rig, base_se3_target } = output.params.handeye {
      // …
  }
  ```

  `RigExtrinsicsParams::new` keeps its signature, so code that passes
  camera-to-rig poses still compiles: invert them. A single-camera hand-eye
  output is a rig of one camera whose frame is the rig frame
  (`cam_se3_rig = [identity]`, `gripper_se3_rig` is the camera's
  `gripper_se3_cam`). The exports and their schemas are unchanged, and so
  are the numbers: the inversion that each export did now happens once
  where the solve returns. The session files of the rig extrinsics, rig
  hand-eye, single-camera hand-eye and joint rig laser problems change
  shape and version (3, 4, 5 and 3), so a saved session of an earlier
  version is refused on load; rerun it. A config or run record that sets
  `fix_target_ref` is refused until the key is renamed. Python: the joint
  rig laser `JointOptimizeConfig.fix_target_ref` is `fix_target_pose`.

- **A robot pose is read only as `base_se3_gripper`.** The old key
  `robot_pose` of a hand-eye view's robot metadata is no longer accepted
  on input:

  ```json
  // Before
  { "robot_pose": { "rotation": [0, 0, 0, 1], "translation": [0, 0, 0] } }
  // After
  { "base_se3_gripper": { "rotation": [0, 0, 0, 1], "translation": [0, 0, 0] } }
  ```

  The Scheimpflug tilt keeps accepting OpenCV's spelling `tau_x` / `tau_y`
  for `tilt_x` / `tilt_y` on input.

- **The joint rig laser config names its laser stage `laserline`.** The
  group holds the laser-plane stage's `optimize` and `solver` settings,
  not an initialization, beside its sibling `handeye`:

  | Before | After |
  |---|---|
  | config key `laserline_init` | `laserline` |
  | `RigHandeyeLaserlineConfig.laserline_init` (Rust and Python) | `RigHandeyeLaserlineConfig.laserline` |

  ```json
  // Before
  { "handeye": { … }, "laserline_init": { "optimize": { … }, "solver": { … } }, … }
  // After
  { "handeye": { … }, "laserline": { "optimize": { … }, "solver": { … } }, … }
  ```

  A config or run record that sets `laserline_init` is refused until the
  key is renamed. The joint rig laser session file's version moves to 4,
  so a saved session of an earlier version is refused on load; rerun it.

- **The closed-form rig initializer states camera extrinsics as
  `cam_se3_rig`.** `init::estimate_extrinsics_from_cam_target_poses`
  returns each camera's extrinsics in the direction every other result,
  export and seed uses:

  | Before | After |
  |---|---|
  | `ExtrinsicPoses.rig_se3_cam` (camera → rig) | `ExtrinsicPoses.cam_se3_rig` (rig → camera, the inverse) |

  ```rust
  // Before
  let cam_se3_rig: Vec<Iso3> = poses.rig_se3_cam.iter().map(|t| t.inverse()).collect();
  // After
  let cam_se3_rig = &poses.cam_se3_rig;
  ```

  `ExtrinsicPoses.rig_se3_target` is unchanged.

- **A stage several workflows run returns one result type.** The
  intrinsics and rig step results were redefined per workflow with
  different fields; each is now one type in `common`, carrying the
  estimate, its poses and the solve's cost, iterations and termination.
  The per-camera results of a rig take the `Rig` prefix:

  | Before | After |
  |---|---|
  | `planar_intrinsics::IntrinsicsInitResult`, `single_cam_handeye::IntrinsicsInitResult` | `common::IntrinsicsInitResult` (same fields) |
  | `planar_intrinsics::IntrinsicsOptimizeResult` (`final_cost`, `iterations`, no camera) | `common::IntrinsicsOptimizeResult`: `camera`, `cam_se3_target`, `mean_reproj_error`, `final_cost`, `iterations`, `termination` |
  | `single_cam_handeye::IntrinsicsOptimizeResult` (camera and poses, no cost) | `common::IntrinsicsOptimizeResult` |
  | `rig_extrinsics::IntrinsicsOptimizeResult` (no target poses), `rig_handeye::IntrinsicsOptimizeResult` | `common::RigIntrinsicsOptimizeResult`: `cameras`, `cam_se3_target`, `per_cam_reproj_errors`, `per_cam_terminations` |
  | `rig_extrinsics::RigOptimizeResult` (cameras, no poses), `rig_handeye::RigOptimizeResult` (poses, no cameras) | `common::RigOptimizeResult`: `cameras`, `cam_se3_rig`, `rig_se3_target`, `mean_reproj_error`, `per_cam_reproj_errors`, `final_cost`, `iterations`, `termination` |
  | `planar_intrinsics::step_filter` returns `()` | returns `planar_intrinsics::IntrinsicsFilterResult` (`points_removed`, `points_kept`, `views_removed`, `views_kept`) |

  ```rust
  // Before
  use vision_calibration::rig_extrinsics::{IntrinsicsOptimizeResult, RigOptimizeResult};
  // After
  use vision_calibration::common::{RigIntrinsicsOptimizeResult, RigOptimizeResult};
  ```

  Python mirrors this: the shared results are importable from the package
  root and `vision_calibration.common` (and still from each workflow's
  module), `rig_extrinsics.IntrinsicsOptimizeResult` and
  `rig_handeye.IntrinsicsOptimizeResult` are `RigIntrinsicsOptimizeResult`,
  and `PlanarIntrinsicsSession.step_filter` returns an
  `IntrinsicsFilterResult`.

- **Detection settings moved from the manifest's `[target]` to its
  `[detector]`.** `[target]` describes the board only; how it is detected
  is `[detector]`:

  | Before | After |
  |---|---|
  | `target.center_method` (ring grid) | `detector.ringgrid.center_method` |
  | `target.min_confidence` (ring grid) | `detector.ringgrid.min_confidence` |
  | `target.measure_blur` (chessboard, PuzzleBoard) | `detector.measure_blur` |

  ```toml
  # Before
  [target]
  kind = "ringgrid"
  pitch_m = 0.008
  rows = 15
  long_row_cols = 14
  marker_outer_radius_m = 0.0048
  marker_inner_radius_m = 0.0032
  marker_ring_width_m = 0.001152
  center_method = "photometric"
  min_confidence = 0.17

  # After
  [target]
  kind = "ringgrid"
  pitch_m = 0.008
  rows = 15
  long_row_cols = 14
  marker_outer_radius_m = 0.0048
  marker_inner_radius_m = 0.0032
  marker_ring_width_m = 0.001152

  [detector.ringgrid]
  center_method = "photometric"
  min_confidence = 0.17
  ```

  and `measure_blur = true` moves from `[target]` to `[detector]`. A
  manifest that still sets one of these keys under `[target]` is refused,
  never read without the setting: `vcal check`, `vcal run`, a project file
  that embeds the manifest, the Python bindings and Calibration Studio all
  report its new place, e.g. `` `target.min_confidence` moved to
  `detector.ringgrid.min_confidence` ``, and `DatasetSpec::from_path`
  returns the typed `ManifestError::MovedKey` (its `field()` is the old
  key). Any other unknown key under `[target]` is now an error too. A run
  record whose manifest sets one of these keys is unreadable until the key
  is moved the same way in its `inputs.dataset`. The manifest format
  version stays `1`: only optional keys moved, a manifest that never set
  them reads as before, and one that did fails loudly instead of being
  misread. The detection cache is keyed by the detector the settings make,
  so unchanged values keep their cached detections.

  Rust: `TargetSpec::Ringgrid` loses `center_method` and `min_confidence`,
  `TargetSpec::Chessboard` and `TargetSpec::Puzzleboard` lose
  `measure_blur`; `DetectorSpec` gains `ringgrid`
  (`dataset::RinggridDetectorSpec`) and `measure_blur`. `measure_blur =
  true` with a ChArUco or ring-grid target, and ring-grid settings that
  change anything with another target, are validation errors. The detector
  configs of `vision_calibration::detect` are unchanged. Python:
  `detect_target(image, target, {"ringgrid": {"min_confidence": 0.17}})`
  and `detect_target(image, target, {"measure_blur": True})`. Calibration
  Studio edits these settings on the Detect screen's Detector tab, grouped
  by target family (the Dataset screen's Detector tab is gone; its Target
  tab holds the board's geometry, lists any detector problem and links to
  the settings), and the Features tab's histogram gains a draggable
  confidence floor for ring grids, like the corner-strength floor.

- **One builder runs a dataset manifest in Rust.**
  `dataset_runner::DatasetRun` replaces `dataset_runner::calibrate_dataset`
  and `dataset_runner::calibrate_dataset_with_seed`, whose six and seven
  positional arguments were mostly `None` and defaults. A run is built from
  the manifest file (`DatasetRun::from_manifest(path)`, TOML or JSON, its
  relative paths resolved against the manifest's folder) or from a spec in
  memory (`DatasetRun::new(spec, base_dir)`), takes only the settings it
  needs (`config`, `cache` or `cache_dir`, `force_redetect`, `seed`,
  `laser_extractor`, `control`, `base_dir`) and runs with `calibrate()`,
  which returns the same `DatasetCalibration` and checks the same things
  before any image is read. A relative `cache_dir` resolves against the
  dataset's folder. A manifest file that cannot be read or parsed is the
  new `CalibrateDatasetError::Manifest`. Python's `calibrate_dataset` and
  `vcal run` are unchanged.

  ```rust
  // Before
  let spec = DatasetSpec::from_path(dir.join("dataset.toml"))?;
  let cache = FsDetectionCache::new(dir.join(".detections"));
  let run = calibrate_dataset(&spec, dir, Some(config), Detection::Cached(&cache), None, &RunControl::default())?;
  let run = calibrate_dataset_with_seed(&spec, dir, None, &seed, Detection::Refresh(&cache), Some(&extractor), &control)?;

  // After
  let run = DatasetRun::from_manifest(dir.join("dataset.toml"))?
      .config(config)
      .cache_dir(".detections")
      .calibrate()?;
  let run = DatasetRun::new(spec, dir)
      .seed(&seed)
      .cache(&cache)
      .force_redetect()
      .laser_extractor(&extractor)
      .control(&control)
      .calibrate()?;
  ```

### Added

- The laser exports name the laser residual their statistics are in:
  `laser_residual_type` on the laserline device and rig laserline device
  exports (and `LaserlineDeviceExport.laser_residual_type`,
  `RigLaserlineDeviceExport.laser_residual_type` in Python), as the config
  names it. It sets the unit of `mean_laser_error` and the per-view laser
  errors: metres for `point_to_plane`, pixels for `line_dist_normalized`.
  The field is optional; an export written without it still reads, with
  the field absent (`None`).
- Calibration Studio splits a camera's image into equal tiles, side by side
  or stacked, for a capture that puts several cameras in one image file:
  in the New project dialog's Layout step and on the Dataset screen's
  cameras. Tile `k` of camera `cam0` becomes camera `cam0_k`, reading the
  same files with its own `roi_xywh`; the tiles cover the image exactly and
  their regions stay editable, and one tile restores the single camera. In
  the Layout step a split from one camera to several (or back) asks the
  workflow again instead of guessing it, and the tiles pair by order when
  no pairing was given.
- The single-camera hand-eye export carries its per-view target poses,
  `cam_se3_target`, as every other export does: each view's camera-from-
  target pose through the hand-eye chain and the view's robot pose (with
  its correction when robot poses are refined). An export written without
  it reads with the list empty. Python: `SingleCamHandeyeExport.cam_se3_target`.

- A read-only demo of Calibration Studio that runs in a browser with no
  back end: a calibration of OpenCV's stereo sample to browse (its dataset,
  detections, every Inspect tab, the epipolar lines, the report), built with
  `bun run build:demo` from replies recorded off the real server
  (`bun run record:demo`). Running, editing and detecting are disabled and
  say so.
- The sample catalogue gives each sample an optional `title`, read through
  `dataset::samples::Sample::title` (the id when absent) and in Python as
  `samples.Sample.title`, and the five samples have one. Calibration Studio shows the Quick start samples as cards, names a
  sample's project after its title, and opens a sample on the Dataset screen
  once it is fetched.
- `dataset::sniff_folder_report` drafts a manifest from a folder's file
  names and returns a `SniffReport`: the draft (`spec`, the same as
  `sniff_folder`), the other readings the names allow (`alternatives`, each
  a `SniffAlternative` with a `summary` and a complete `spec`) and `notes`
  (images left out, why a pairing is open, readings the pose file ruled
  out). When there are alternatives, every reading has `cameras` in its
  `_unresolved`. `vcal init` and `vcal project init` list the readings and
  draft the one `--reading N` names; Calibration Studio's new-project
  dialog asks `cameras` as a choice of the readings and shows the notes.
  Python: `vc.sniff_folder_report(folder)` (the `SniffReport` payload);
  schema `schemas/sniff_report.json`.

- An export's `diagnostics.last_iterate_covariance` holds, when the final
  solve stopped on its iteration budget or stalled, the first-order
  covariance at its last iterate: not an uncertainty (the result's
  `uncertainty` stays unavailable, not converged) but a diagnostic of which
  parameters the data separates there. The quality report's
  parameter-conditioning check reads it and says so, and the convergence
  check, still failing, points at it. Recorded by planar intrinsics; empty
  in the other workflows. The Rust planar estimate carries it as
  `PlanarIntrinsicsEstimate::last_iterate_covariance`.

- A project can start every run from a seed: the project file's optional
  `[seed]` (`project::SeedSource`) names a calibrated run (`run`), a
  device spec (`device_spec`) or a seed file (`file`), relative to the
  project folder. `Project::calibrate` and `vcal run <project>` resolve it
  and check it against the dataset and the configuration before any image
  is read: a seed that is missing or does not fit is an error
  (`ProjectError::SeedUnresolved`, field `seed`, or a `Calibrate` error),
  never a run without it. `ProjectRunOptions::seed` starts one run from
  another seed. The run's record keeps the seed it used
  (`RunInputs::seed`, a `RunSeed`: the source, the values, and what the
  workflow applied and ignored), and the input digest gains `seed`, the
  digest of its values, present only for a seeded run: an unseeded run's
  digests are unchanged. `Project::input_digest` includes the project
  seed's. Each camera of a run's summary records its image size
  (`CameraSummary::image_size`). All new fields are optional; the project
  and record versions are unchanged. Python: `Project.calibrate(seed=...)`,
  the `seed` key of `Project.spec`, `ProjectError.kind ==
  "seed_unresolved"`.

- `DeviceSeed::from_run` makes the seed of a project's run (its folder or
  its `export.json`) from its export and the cameras' ids and image sizes
  its record states. `DeviceSeed::aggregate` makes a device type's seed
  from several units' seeds: every value the median across them (each unit
  first expressed in the frame of its camera with the smallest id;
  rotations by the chordal mean corrected by the median rotation vector;
  laser planes signed to a positive distance), with each value's spread
  (`SeedSpread`: the values, median, `1.4826·MAD`, min, max) and the
  quantities only some units have, left out (`SeedAggregate`). The result
  does not depend on the order of the units; a median lens that folds where
  every unit's is valid is refused (`DeviceSeedError::AggregateFolds`). The
  type's seed is a starting point, not a calibration or a prior.
  `DeviceHistory::representative_run` picks the run that stands for a
  device: its latest starred run, else its latest calibrated run that
  passed. Python: `DeviceSeed.from_run`, `DeviceSeed.aggregate`
  (`SeedAggregate`), `project.representative_run`.

- `vcal seed from-runs <run>...` writes the seed of a run, or of a device
  type from several units' runs with each value's spread printed (`--json`
  prints the aggregate; `--camera-ids` and `--image-sizes` take exports
  outside a project); `vcal seed from-spec` writes a device spec's seed.
  `vcal project init --seed-run | --seed-file | --seed-spec` writes the
  project's `[seed]`, and `vcal project runs` shows the seed each run
  started from.

- `analysis::ReprojectionStats` carries the `median` and the 95th
  percentile `p95` of the errors, interpolated linearly between order
  statistics (the numpy and pandas default). `from_errors` and the rig
  reprojection statistics compute them; statistics built from aggregates
  (`from_summary`) have none, and they are optional in JSON, so a
  statistics value without them reads and writes as before. The
  model-comparison schema gains the two optional keys.

- `dataset_runner::cached_detection` tells what the detection cache holds
  for one image of a manifest without detecting or decoding it: `None` when
  a run would detect the image, else the cached features' count and the
  outcome of a stored detection detail (`CachedDetection`). It reads the
  image file for the cache key a run uses (its bytes with the detector, its
  configuration and the camera's region of interest), and the cache.
  Python: `dataset_runner.cached_detection`.

- The errors of checking a manifest or project name the field they are
  about: `field()` on `dataset::ValidationError`, `dataset::ManifestError`,
  `dataset_runner::RunError`, `dataset_runner::CalibrateDatasetError` and
  `project::ProjectError` returns it as a dotted path (`target`,
  `robot_poses.columns.rotation`, `pose_pairing.regex`,
  `cameras[cam0].images` with the camera named by its id, `device.id`,
  `exclude.images[0]`), or `None` for an error about the images, the
  detections, a file as a whole or the run. Messages are unchanged. Python:
  `RunError.field` and `ProjectError.field`, and the `field` of a pose or
  laser listing's error in `Project.views()`.

- `project::Project::view_poses` and `Project::view_laser_frames` pair the
  views `Project::views` lists with the manifest's robot poses and each
  camera's laser frames: a pose is named by its position in the pose file
  and its `pose_id` (`dataset_runner::PoseRow`, `ViewPoses`,
  `ViewLaserFrames`). What the pairing leaves unmatched is data rather than
  a later error: a view without a pose or laser frame, and the pose rows
  and laser frames that pair with no view (`ViewPoses::unpaired`,
  `ViewLaserFrames::unpaired`, `UnpairedLaserFrame`). The robot pose file
  is read and the laser folders listed; no image is read. Python:
  `Project.views()` returns them as `robot_poses` and `laser_frames`, with
  the error in place of a listing that cannot be made.
- `analysis::compare_runs` puts calibrations of one rig side by side against
  the first, the reference, and returns evidence, not a score
  (`RunComparison`): each run's quality verdict, covariance status and
  per-camera fit (`RunEvidence`), and for each later run, cameras matched by
  id, every camera parameter with its σ in both runs, `delta` and
  `delta_over_reference_sigma` (materiality, not a test), the projection
  difference over the image fitted on the covered region, the rig poses
  relative to the reference's rig camera (so they do not depend on which
  camera each run held fixed), the hand-eye, the laser planes, the camera
  models and configuration settings that differ (`RunDifference`). Each run
  states its relation to the reference (`ComparedRun::with_relation`,
  `DataRelation`), and a test is reported only where the relation makes one
  valid: independent captures (`σ_Δ² = σ_ref² + σ_other²`, a 6-dof χ² for a
  pose, and a joint χ² of each camera's parameters) and nested observations
  under one configuration (the Hausman form on the smaller run's noise
  level, from each export's variance factor); otherwise `not_available`
  with the reason (`NoTest`). A stated relation the exports contradict
  (independent runs sharing features, a nested run that is not a subset or
  has another configuration) is refused and the pair compared as
  overlapping (`RelationRefusal`). The nested test does not apply to
  observations left out because of their residuals. Python:
  `vision_calibration.compare_runs`.
- `analysis::run_projection_difference` returns one camera's projection
  difference between two runs with its planes (a `ProjectionDifference`:
  the `dx`/`dy` displacement and the fitted nodes over the reference's
  image), computed the way `compare_runs` computes the camera's
  `projection` summary: with the same options each summary number is a
  field of the result, and a difference that cannot be made is the same
  `ProjectionUnavailable` reason. Python:
  `vision_calibration.run_projection_difference`.
- `ParameterCovariance::variance_factor`: the a-posteriori variance factor
  of a covariance from one residual family with an estimated noise level
  and no prior (`covariance = view_scatter · c · (JᵀJ)⁻¹`), so two solves of
  nested data can be put on one noise level. An optional export field,
  absent for covariances of several families, priors or several solves;
  the covariance's numbers are unchanged. Python
  `ParameterCovariance.variance_factor`.
- `Project::compare_runs` and `project::compare_recorded_runs` compare a
  project's runs (or runs of several projects) with the data relation read
  from their records: independent captures when they used no image of the
  same content; identical, the same data, nested (one run's features a
  strict subset under one estimator: one configuration, dataset and seed)
  or overlapping otherwise, at the level of each feature's image content
  and detected pixel; unknown for an imported or earlier run. Runs started
  from different seeds list the seed among their configuration changes
  (`seed.source`, `seed.values`). Each difference also carries the images and
  features the runs share (`DataOverlap`) and the exclusions only one of
  them made (`ExclusionChanges`). `vcal project compare <project> <run>...`
  prints the comparison as a table (`--json` for the `RunComparison`);
  Python `Project.compare_runs` and `project.compare_recorded_runs`.
- A calibrated run's `run.json` records each image it used with the hash of
  its content (`CalibratedRun::images`, `UsedImage`). An optional field: the
  record version and every digest are unchanged.
- `common::CalibratedCameras::kind`, the workflow that produced an export.
- `analysis::Compensation` serializes (`"rotation"`, `"none"`); `ReprojectionStats` compares with `==`.

- `analysis::projection_difference` compares two calibrations of one camera,
  of the same model or of different ones, through where they put the same
  ray: at each node of the first camera's `ImageGrid`, the second camera's
  pixel minus the first's (`b − a`), after fitting the rotation of the
  second camera's frame that brings the two closest (`Compensation::Rotation`,
  the default; `Compensation::None` compares the frames as calibrated). The
  rotation is fitted in pixels on the grid blocks the observed features
  cover (`FitRegion::Covered`) or on every node (`FitRegion::WholeImage`).
  `ProjectionDifference` holds the plane, the fitted rotation
  (`camb_so3_cama`), the fitted nodes, and the RMS and largest difference
  over the fitted nodes and over the image; nodes where either camera has no
  ray or projection are NaN and take no part in the fit. Python:
  `vision_calibration.projection_difference` (numpy planes).
- Calibration Studio's Calibrate screen: a parameter editor generated from
  the workflow's configuration schema (the camera model and per-camera
  overrides, what is fixed, the robust losses, the solver, the
  initialization, and every other field folded behind them; every field that
  differs from the library default, the project or a past run is marked, with
  a reset), a check by the library after each edit with its message on the
  field, and a run that takes the edits as a one-off change recorded with the
  run. Saving them as the project's configuration is a separate action. The
  run list is the project's history: a card per run with its verdict, RMS,
  views, features, the settings it changed and whether the project moved on,
  a star, a label and notes, a tick for comparison, **Rerun from this run**
  and deletion with a confirmation. A failed run says what failed, where and
  what to try. This replaces the Run workspace.

- Calibration Studio's Detect screen: a camera × view matrix of the features
  found in each image (with why the last run left one out, and filters for
  problems, exclusions and a low count), **Detect all** as a job with progress
  and cancel, the image with the detection drawn over it for every target
  (chessboard, ChArUco with marker quads and ids, PuzzleBoard with cell ids
  and edge bits, ring grids with their ellipses) and the candidates the
  detector rejected with the reason in words, the detector's settings as a
  form with a preview on one image that writes nothing and **Apply to
  project**, and exclusions of features (click or box), of one camera's image
  or of a whole view, written to the project's `[exclude]` with undo.

- Calibration Studio shows a rig's and a hand-eye's poses and the laser
  planes with their values: Inspect → Parameters lists each camera's pose in
  the rig and the hand-eye (translation, axis-angle rotation, and the σ of the
  small rotation and translation the covariance is over) and the camera's
  laser plane (normal and distance with their σ), where before they had a σ
  and no value. The Dataset screen names the robot pose row and the laser
  frame each view pairs with, and a view no pose pairs with. The residual
  statistics table adds the median and the 95th percentile. A problem with
  the dataset is placed on the field the library names for it.

- Calibration Studio's back end serves devices and seeds: a device's calibration history across every project under
  the library folders (or each device of a type), with each run's verdict,
  per-camera RMS, star, the seed it started from and which run stands for
  the device; each camera parameter, rig mount, hand-eye and laser plane
  over that history with its σ, a gap where a run lacks it, and its spread
  across the runs (median, 1.4826·MAD, min, max); the seed of a run or of
  several runs or devices aggregated, previewed or written to a JSON or TOML
  file; and a project's seed set or cleared, refused with the library's
  error when it does not fit the project. A project's seed path is checked
  like every other path the project names: one outside the library folders
  is refused.

- Calibration Studio's Device screen: the history of one physical device
  across every project that names it (each run's verdict, per-camera RMS,
  star, when, the seed it started from with what it applied and ignored, the
  representative run named, runs that cannot be read listed with their
  reason), every parameter over those runs as small charts with a ±1σ band,
  a gap where a run lacks the value, ticks for the representative, starred
  and on-a-bound runs, a run-order or recorded-time axis, groups and a camera
  selector, a run hovered in a chart or the list marked in all of them, and
  the library's spread (median, robust σ, min, max) beside each, or the
  reason there is none; a device type's units side by side with a line per
  unit; and the seed for the next calibration: choose a run, several runs or
  the type's units, preview its values and their spread, write it to a JSON
  or TOML file (asking before replacing one), and set or clear it as the
  open project's seed, with the library's message when it does not fit. The
  Library opens a device or a type with **Device history**. The address
  keeps a screen's own parameters when the project or run it names changes.

- Calibration Studio's back end compares runs: two or more runs of a project
  side by side against the first, as the library's run comparison reports
  them (each run's verdict, covariance and per-camera fit; each later run's
  data relation to the first, its configuration and exclusion changes, each
  parameter's change in the first run's σ and the test the relation
  supports, or why there is none), and for one camera of two runs the
  projection difference over the image as a map on the camera's map grid:
  where the second run's calibration puts each ray the first one sees, in
  pixels after the best compensating rotation, with the region the rotation
  is fitted on marked, or why the difference cannot be made.

- Calibration Studio's Compare screen: the runs ticked in the run list (or
  added from the screen) set side by side against a reference that can be
  changed, with how each relates to the reference in words before any number,
  a table per camera of every parameter's value with its σ, its change, the
  change in the reference's σ and the test where the data relation supports
  one (with the reason in words where it does not) and the camera's joint
  test, the rig poses, hand-eye and laser planes, each run's verdict,
  covariance and per-camera residuals side by side, and the projection
  difference of any run and camera as a map with its direction, the region
  the features cover and the choice of alignment. It states what the data
  supports and does not rank the runs; a run is starred and labelled from it,
  and **Keep** stars one and unstars the others. The runs and the tab are in
  the address.

- Detection detail, for finding wrong detections: `detect::DetectorConfig::detect_detailed`
  returns a `DetectionDetail` with the features `detect` returns (bit for
  bit), the image's outcome (detected; not found, with the detector's
  reason; dropped as ambiguous; or every feature filtered out), the overlay
  data of each feature for every target kind (corner labels, ids, scores
  and grid-line directions; ChArUco markers and the marker cells that read
  as another marker; PuzzleBoard code bits with whether each matches the
  master pattern, and the decode summary; ring-grid ellipses, centre
  estimators and photometric centre covariances, and a plain board's
  predicted origin dots) and the candidates left out with their reasons.
  `dataset_runner::detect_target_detail` runs it from a manifest target and
  `dataset_runner::detection_detail` returns the detail of a manifest run's
  detection of one image, through the run's cache key and region of
  interest; `FsDetectionCache` stores it beside the features as
  `<key>.detail.json` (`DetectionCache::get_detail`/`put_detail`, defaulted,
  so an existing cache keeps compiling), and a calibration never reads it.
  `RunError::ImageNotInDataset` and `RunError::DetailMismatch` are its
  errors. Published schema `schemas/detection_detail.json`; Python
  `dataset_runner.detect_target_detail`, `dataset_runner.detection_detail`
  and `DetectionDetail`. Enabling it turns on `calib-targets`' `diagnostics`
  feature under the `charuco` and `puzzleboard` features; detection results
  and speed are unchanged.

- `device_seed::DeviceSeed`: the device quantities a calibration starts
  from, by camera id — each camera's lens, its mount in the rig, its laser
  plane and the rig's hand-eye — from a device spec
  (`DeviceSeed::from_spec`) or from any calibration export
  (`DeviceSeed::from_calibration`, the camera ids and image sizes given).
  A calibrated lens is the camera whole; `nominal()` keeps its intrinsics
  and tilt for a session of another camera model, and `select()` takes some
  of the cameras. Its derivations give the manual-init seeds of every stage
  (`intrinsics_init`, `rig_intrinsics_init`, `cam_se3_rig`, `rig_init`,
  `handeye_init`, `single_cam_handeye_init`, `device_init`, `plane_init`),
  with the mounts and the hand-eye re-expressed in the frame of the
  configured reference camera. A seed is an initial value, never a prior,
  and carries no uncertainty. It has a JSON form and a published schema
  (`schemas/device_seed.json`); `DeviceSeedError` gains the variants of its
  checks; a spec that fails validation is `DeviceSeedError::InvalidSpec`,
  whose `InvalidDeviceSpec::reason()` is the `DeviceSpecError`. Python: `vision_calibration.DeviceSeed` (`from_export`,
  `from_spec`, `from_payload`, `nominal`, `select`). The existing
  device-spec functions return the same values as before.
- Seeded dataset runs: `dataset_runner::calibrate_dataset_with_seed` runs a
  manifest like `calibrate_dataset` with every initialization from a
  `DeviceSeed` — a previous calibration of the device or of another unit of
  its type, or a datasheet. Every topology takes one: the lenses, mounts,
  hand-eye and laser planes where the workflow initializes them (a rig
  laserline device takes only the planes). The seed is an initial value: a
  good one ends where the unseeded run ends. Before any image is read, a
  seed that does not fit is a `CalibrateDatasetError::Seed`: its cameras
  are not the manifest's (`DeviceSeedError::CameraIdsDiffer`), a calibrated
  lens is of another model than the configured one, projection included
  (`ModelMismatch`), a nominal tilt is given for an untilted model
  (`TiltForUntiltedModel`), a camera's images are of another size
  (`ImageSizeMismatch`, after reading the image headers only) or nothing in
  it applies (`NothingToSeed`). `vcal run --seed <file>` and
  `--device-spec <spec.json>` start a manifest's run from a seed file or a
  device spec; Python `calibrate_dataset(..., seed=...)`. A laserline
  device's init log notes a tilt held at the seed. Unseeded runs are
  unchanged, bit for bit.
- Facade re-exports under `vision_calibration`:
  `core::{CameraProject, DistortionModel, IntrinsicsModel, NoDistortion, ProjectionModel}`,
  `dataset::validate`, `mvg::refine`, and `mvg::solvers::essential_linear`.
- Documented `new()` constructors across user-constructible `#[non_exhaustive]`
  manifest, specification, option, and manual-initialization types in `core`,
  `dataset`, `detect`, `init`, `optim`, `mvg`, `analysis`, `common`, and the
  calibration workflow modules.
- `RigLaserlineDeviceExport::per_cam_reproj_errors`: the per-camera mean
  target reprojection error over every target view of the camera, as the
  other calibration exports carry it (`per_cam_stats[i].mean_reproj_error`
  averages only the views that also have laser pixels). Optional on the wire.
- Desktop app hardening: an error fallback for workspace and application
  errors, rejection of duplicate in-flight calibration runs, atomic staging
  for `save_run`, and accurate cache-hit reporting (`cache_used`).

- `analysis::fit_focus` fits the plane of sharp focus to the per-point blur
  of a calibrated planar dataset (chessboard or PuzzleBoard corners measured
  with `measure_blur`), with the camera and target poses held: the
  blur `σ` is predicted as `√(σ0² + 1/12 + (κ·s·d)²)` plus one offset per
  image (the offsets summing to zero), `d` the defocus from the plane
  `π·X = 1` along the sensor normal and `s` the spot's local scale (the
  entrance pupil in the lens plane: distortion's change of magnification and
  a tilted sensor's oblique view of the pupil). `FocusDiagnostic` is the
  `FocusFit` (the plane, the blur scale and the in-focus blur with their
  covariance; the image line where the focus reaches infinity with its
  covariance; the depth-of-field wedge for a blur limit set in
  `FocusOptions`, its near and far planes with their covariances; the
  noise scale, per-image residuals and offsets, and the blur points left
  out because they do not project); the same fit as `NotCrossed` when no
  image crosses the plane (its direction is determined, its position along
  the sensor normal rests on the images' common blur level); or why there
  is none: no blur, too few points, or views that do not determine it.
  `FocusOptions::view_jackknife` adds the delete-one-view jackknife
  covariance (`FocusJackknife`), which covers blur errors correlated
  within an image; the stated covariance assumes them independent, and on
  real detectors has been measured up to 3× short. Points are weighted by
  their stated blur variance, or all equally when none states one; a mix
  is the error `Error::MixedBlurCovariance`. A pinhole projection is
  required; a lens tilt is not derived (it needs the pixel pitch and the
  pupil magnification). Nothing reads the result: it is asked for. Python:
  `vision_calibration.fit_focus`. The JSON schemas are
  `schemas/focus_options.json` and `schemas/focus_diagnostic.json`.
- `analysis::compare_camera_models` compares candidate camera
  configurations of a planar intrinsics calibration on views each fit did
  not see. The views are split into folds (`CrossValidationOptions`:
  five by default, assigned by a seeded shuffle that gives the same folds
  on every platform); each candidate is calibrated on all folds but one,
  and every held-out view is scored with that fit's camera held fixed. The
  `ModelComparison` gives each candidate's training and held-out
  reprojection error, per fold and per view, its free parameter count, its
  difference from the best with a fold-paired standard error, and a
  ranking by held-out error; a candidate that cannot be fitted is reported
  as failed without stopping the others. Python:
  `vision_calibration.compare_camera_models`. The JSON schemas are
  `schemas/cross_validation_options.json` and
  `schemas/model_comparison.json`. `ReprojectionStats` gains a JSON
  schema.
- The quality report has a `parameter_conditioning` check per camera
  (`CheckKind::ParameterConditioning`). It measures how many times each
  camera parameter's σ is inflated by its correlations with the camera's
  other parameters, `1/√(1 − R²)` (a focal length without the other one, a
  radial coefficient without the other radial coefficients), and warns above
  `QualityThresholds::max_sigma_inflation` (default 7, about a pair at the
  0.99 correlation limit), naming each such parameter with the parameters
  it trades off against. It catches trade-offs among three or more
  parameters that the pairwise `parameter_correlation` check misses. A
  flagged Scheimpflug tilt gets its cause: free tangential or thin-prism
  terms (with how much holding them would cut its σ), or distortion too weak
  or too little observed to tell the tilt from the principal point. The
  check warns, never fails; thresholds written without the new field read
  its default. Python: `QualityThresholds.max_sigma_inflation`.
- **A confidence floor for ring-grid detection.** `RinggridConfig::min_confidence`
  and the manifest's `target.min_confidence` (optional, in `[0, 1]`) raise
  the detector's floor on a reported marker's confidence; left out, the
  detector's own floor of 0.03 applies and nothing changes. The confidence
  is a product of factors in `[0, 1]` (decode and outer-fit quality, rim
  coverage, inner-edge agreement, edge sharpness, distance to the border),
  so a floor `c` also keeps only markers whose outer edge is at most
  `3 · √(1/c − 1)` px wide (0.17: 6.6 px). An out-of-range value is
  rejected before detection.
- **Measured blur per corner.** Chessboard and PuzzleBoard targets measure
  the blur at each corner on request: `measure_blur` on `ChessboardConfig`
  and `PuzzleboardConfig` and on the manifest's chessboard and PuzzleBoard
  targets (off by default: it costs a few milliseconds per corner). Each
  corner then carries `Feature::blur` (`detect::FeatureBlur`), the
  covariance `Σ` of the Gaussian point-spread function in px² as
  `[xx, xy, yy]`, including the pixel's area integration
  (`Σ = Σ_lens + I/12`), with the 3×3 covariance of those elements; a
  corner the estimate declines has none. The blur travels through the
  detection cache and into the observations (`CorrespondenceView::with_blur`,
  `blur`, `blurs`; `core::PointBlur`, with `sigma_px() = √(tr Σ / 2)`; its
  covariance must be symmetric and positive semi-definite, all zeros
  stating no precision), and in JSON as the view's optional `blur` list.
  Python: the target's `measure_blur`, `Features.blur_psf_px` and
  `Features.blur_cov`, `Observation.blur` and `PointBlur`. Corner positions
  are the same with or without it, and no calibration reads it yet: results
  are unchanged. The detector drops an estimate that would not be valid; a
  cached feature whose blur is not valid (not finite, `Σ` not positive
  definite, its covariance not semi-definite) fails its image with a
  detection error.
- Every export from `dataset_runner::calibrate_dataset` (and so from
  `vcal run` and Python's `calibrate_dataset`) carries
  `diagnostics.image_manifest`: the image of each `(view, camera)` the
  calibration used, and of each laser frame, in the input's view order. Its
  root is `.`, the dataset folder, and each frame's path is relative to it.
  `vcal run` restates the root from the folder it writes `calibration.json`
  to: relative when that lies inside the dataset folder, the absolute
  folder otherwise. An optional field: the schemas are unchanged.
- `core::ImageManifest::rebased` restates a manifest's root for an export
  moved to another folder, relative when both lie inside a folder that
  moves as one; `dataset_runner::CalibrationExport::diagnostics_mut` gives
  the export's diagnostics to change before writing it.
- `dataset_runner::ConfigPatch`: changes to a workflow's default
  configuration, keyed like its config, read from TOML or JSON
  (`from_toml_str`, `from_json_str`); what it names replaces the default
  and what it leaves out keeps it. `CalibrationConfig::patched` applies one
  to a topology's defaults and checks the result, `ConfigPatch::from_config`
  gives the smallest patch that makes a configuration, and `then` layers one
  patch over another. `vcal run -c` reads its file as one, with the same
  results as before. Python: `dataset_runner.patched_config` (a patch is a
  mapping, `dataset_runner.ConfigPatch`).
- `dataset_runner::RejectReason::Excluded`: a detection the run was told to
  leave out, unread (Python `"excluded"`). `RejectReason` serializes in
  `snake_case`. The dataset runner can now leave out whole views, one
  camera's image of a view, or single features named by their target
  point, the groundwork of project exclusions; every converter and
  `calibrate_dataset` give the same results as before when nothing is left
  out.
- `analysis::distortion_map` shows what a camera's lens and sensor model do
  to each ray over its image, on an `analysis::ImageGrid` (block centres,
  row-major): three layers in pixels, `distortion` (the lens without a sensor
  tilt), `sensor` (what a tilted sensor adds) and `total` (their exact sum),
  each `actual − reference` at the same ray, so barrel distortion points
  inward. A fisheye's reference is its `f·θ` image. Nodes past a fold of the
  distortion, outside a fisheye polynomial's invertible range, or sent to
  infinity by the sensor are NaN. Python: `vision_calibration.distortion_map`
  (numpy planes).
- `analysis::residual_map` estimates the systematic part of a camera's
  reprojection residuals over its image: a local-linear mean of
  `observed − projected` (each record at its projection), the local RMS,
  a standard error clustered by view and a pointwise significance, with the
  kernel's bandwidth cross-validated over views (`ResidualMapOptions`,
  `Bandwidth`, `BandwidthSelection`). Gross errors are left out and listed.
  The significance is calibrated for the number of views (Hotelling's `T²`
  reported as a two-degree-of-freedom `χ`, so `χ > 3.03` is `p < 0.01` with
  few views as with many); it and the standard error are conditional on the
  fitted camera and poses. Python:
  `vision_calibration.residual_map`.
- `TargetFeatureResidual::residual_px` returns a record's residual vector,
  `observed_px − projected_px`, the sign the solver minimizes.
- Calibration projects (`project`): a folder holding
  `calibration-project.toml` (`ProjectSpec`), the runs calibrated from it
  and its detection cache. The project file names its dataset, written in
  it (with the folder its paths resolve against) or kept as a manifest file
  of its own that the library never writes (`DatasetSource`); the device it
  calibrates (`DeviceIdentity`: `product`, `id`, `label`); changes to the
  workflow's default configuration (`ConfigPatch`); the quality thresholds;
  and what to leave out (`Exclusions`: views by pairing token or image,
  one camera's image, single features by target point). An unknown field is
  an error. `Project::open`, `create`, `save` (atomic; refused with
  `ProjectError::ChangedOnDisk` when the file changed since it was read)
  and `reload`; `revision` names the content read, for a caller that keeps
  no `Project` between an edit and its save; `check` runs every check a run
  makes before it reads an image, a stale exclusion included
  (`ProjectError::Exclusion`). A project of the desktop app's earlier format
  (`calibration-project.json` version 1 with `dataset.json`) opens as is and
  is written as version 2 on its first save. The schema is
  `schemas/project_spec.json`.
- Project runs. `Project::calibrate` checks the project, detects through
  its cache (`<project>/.detections`), calibrates and writes
  `runs/run-NNN/`: `export.json`, `quality.json` and `run.json`, with
  `notes.json` and `report.html` when asked for (`ProjectRunOptions`: the
  run's own configuration changes over the project's, redetection, the
  page, the notes, the tool's name). A run is written whole or not at all,
  a cancelled one writes nothing, and run numbers are claimed so that
  several programs can write into one project at once. `run.json`
  (`RunRecord`) is written once: the tool and library version, the inputs
  as resolved (manifest, exclusions, configuration changes and the
  configuration they made, quality thresholds), what detection left out
  and why (excluded images included), feature exclusions that matched
  nothing, and a summary (verdict, each camera's RMS error, features and
  views). Its `InputDigest` hashes the manifest (with its robot pose and
  upstream calibration files), the exclusions, the configuration, the
  thresholds and the detection-cache keys read: equal digests and library
  versions give byte-identical `export.json` and `quality.json`; the
  record's time stamp and duration are never hashed, and moving the data
  changes no digest. The export's image root is restated for the run
  folder, so a moved project still finds its images. `Project::runs`
  (`RunInfo`, with the desktop app's earlier runs listed as `Unrecorded`),
  `run`, `set_run_notes` (`RunNotes`, the only file of a run that changes),
  `delete_run`, and `import_export`, which adds an export calibrated
  elsewhere (a file, a `vcal run -o` folder) after checking its workflow
  and camera count. Schemas `schemas/run_record.json`,
  `schemas/run_notes.json`, `schemas/run_info.json`.
- `project::scan_library` finds the projects under a set of folders (no
  symbolic links or hidden folders, no search inside a project, a depth
  limit in `LibraryScanOptions`, default 8) and reads each with its runs;
  a project or folder that cannot be read is listed as a `ScanFailure`,
  never an error. `LibraryScan::devices` groups the runs of every device by
  the project file's `[device]` `product` and `id` (`DeviceHistory`),
  oldest first. Nothing is indexed: the folders are the library. Schema
  `schemas/library_scan.json`.
- The project types and functions are `vision_calibration::project` in the
  facade. Python: `vision_calibration.project` with the `Project` class
  (`open`, `create`, `save`, `reload`, `spec`, `check`, `calibrate`,
  `import_export`, `runs`, `run`, `set_run_notes`, `delete_run`, ...),
  `scan_library` (with each device's history) and `ProjectError`, whose
  `kind` names the failure; the payloads are the generated
  `types.ProjectSpec`, `types.RunInfo`, `types.RunRecord`,
  `types.RunNotes` and `types.LibraryScan`. The book has a new chapter,
  Projects.
- `vcal` runs projects. `vcal check` and `vcal run` take a project when the
  path is a project folder or its project file (a manifest otherwise, with
  the same files, output and exit statuses as before); a project's run goes
  to its next `runs/run-NNN/`, `-c` changing the configuration for that run
  only and `--label` naming it (`-o` with a project, or `--label` with a
  manifest, is a command-line error, status 2). `vcal project init`
  references a manifest (`--manifest`, `--embed` to copy it in) or drafts
  one from the file names, and refuses a folder that already holds a
  manifest; `vcal project runs` (`--json`), `import`, `note` (`--label`,
  `--notes`, `--star`, `--unstar`) and `scan` (`--json`, `--max-depth`).
  A folder passed to `vcal run` or `vcal check` without a project file is
  still read as a manifest, and the error now names `vcal project init`.
- The repository's datasets (`data/kuka_1`, `data/DS8`,
  `data/opencv_stereo`, and the left, right and rig manifests of
  `data/stereo`) have calibration projects referencing their manifests, so
  `vcal run data/kuka_1` keeps its runs in `data/kuka_1/runs/`.
- `dataset_runner::input_files` lists every file a run of a manifest reads
  (images, laser frames, the robot pose file, the upstream calibration)
  without reading any. Python: `dataset_runner.input_files`.
- `Project::input_digest` (`ProjectDigest`; Python
  `Project.input_digest()`) gives the digests of a project's dataset,
  exclusions, configuration and quality thresholds as they stand, as a run
  records them, without reading an image: a run whose digest differs in one
  of them was made from other inputs than the project now states.
- Calibration Studio installers on every release: a `.dmg` for macOS on
  Apple Silicon, an `.msi` and a `-setup.exe` for Windows, a `.deb`, an `.rpm`
  and an AppImage for Linux, and `calibration-studio-server` for x86_64 and
  aarch64 Linux, with a `SHA256SUMS.txt`. They are unsigned; the README says
  how to open them the first time.

### Changed

- A linear laser-plane fit that fails is `Error::Numerical` in both laser
  workflows: the rig laser workflow reported it as `Error::InvalidInput`,
  and the single-camera laser device reported an invalid fitted plane as a
  core error. A rig camera with no laser pixels, or whose model does not
  build, stays `Error::InvalidInput`.
- The second-order check of a covariance (the residual probe behind
  `covariance_linearity`) evaluates on the rayon pool it is called from, so
  it follows `RAYON_NUM_THREADS` and `ThreadPool::install` like the rest of a
  solve. Results are unchanged.
- The joint stage of the rig hand-eye laser calibration
  (`rig_handeye_laserline`) refines by default every camera parameter its
  warm start estimated: with `joint_optimize.fix` empty, each camera holds
  what its `fix` in `handeye.camera` (or `handeye.camera_overrides`) holds,
  the model's default where a slot is unset. The joint stage used to hold
  the tangential and higher-order distortion terms (Brown-Conrady `p1`,
  `p2`; Kannala-Brandt `k3`, `k4`; the rational and thin-prism terms) at
  their warm-start values, so its stated σ left out their error and read
  short. On a synthetic two-camera rig with 0.5 px noise (200 noise
  redraws), the stated σ grows about 2× for the principal points, the
  second camera's extrinsic rotation, the hand-eye rotation and the laser
  plane normals of a Brown-Conrady camera, and about 10× for `k1`, `k2`
  (1.25× for the focal lengths) of a Kannala-Brandt camera; every group of
  parameters now has its σ within 12 % of the Monte-Carlo scatter, where
  they were short by up to 2.5× (Brown-Conrady) and 15× (Kannala-Brandt).
  The estimates are essentially unchanged (their RMS error moves by 0–5 %,
  never up). Set `joint_optimize.fix` to hold terms in the joint stage.
- The final stage of the rig hand-eye calibration (`rig_handeye`) refines
  the camera extrinsics by default (`handeye_optimize.refine_cam_se3_rig`
  is now `true`), holding only the reference camera's, which defines the
  rig frame. It used to hold them at the rig stage's estimate, so the
  export's covariance left their error out: the extrinsics had no stated
  σ, and the σ of the hand-eye, the focal lengths and the principal points
  read short. On a synthetic two-camera rig with 0.5 px noise (200 noise
  redraws), the ratio of the error to the stated σ moves from 1.47 to 1.02
  (hand-eye rotation), 1.30 to 0.93 (focal lengths) and 1.33 to 0.99
  (principal points) for a pinhole camera, and from 1.38 to 1.01 (hand-eye
  rotation) and 1.44 to 0.98 (principal points) for a fisheye; every group
  of parameters, the extrinsics included, now has its σ within 12 % of the
  Monte-Carlo scatter. The estimates are as accurate as before (their RMS
  error within 4 %, eye-in-hand and eye-to-hand, with robot pose errors up
  to 0.2° and 1 mm per axis), and on the public three-camera arm dataset
  they move by at most 0.02σ while the stated σ of the hand-eye and the
  intrinsics grows 1.2–2.3×. The joint rig hand-eye laser calibration
  starts from this result. Set `refine_cam_se3_rig` to `false` for the previous behaviour.
- Calibration Studio's version is the library's, from this release on.
- Calibration Studio switches cameras with one click: the Inspect tabs, the
  Scene's reference camera, the Epipolar and Depth pairs, the Dataset matrix
  (with an "All" segment), Detect and the Device trends show the cameras as
  one strip of segments (a list from seven cameras on). In a pair, picking
  the camera the other side holds swaps the two.
- Calibration Studio's map viewer has no colour-map choice: a magnitude is
  viridis (inferno over the image) and a signed quantity diverging. Its range
  is an "Auto" checkbox beside the top value, which shows the automatic top
  while checked and becomes editable, starting from it, when unchecked.
- The folder sniffer reads a tabular pose file's header. A CSV header or
  the keys of a JSON file's rows that name a translation (`x, y, z`,
  `tx, ty, tz`, …), a rotation (KUKA's `a, b, c`, a quaternion
  `qw, qx, qy, qz`, UR's `rx, ry, rz`, or `roll, pitch, yaw`) and optionally
  a pose id (`id`, `frame`, `image`, …) are drafted as `robot_poses.columns`,
  with a unit suffix such as `x [mm]` ignored, and `pose_convention` is
  pre-filled: the rotation format the names suggest, `t_base_tcp`, and
  millimetres when a translation exceeds 10 (else metres). Each pre-fill
  stays in `_unresolved` as its own field (`pose_convention.transform`,
  `pose_convention.translation_units`, and `pose_convention.rotation_format`
  unless the columns are a quaternion's) for a person to confirm. A JSON
  file whose rows hold one 4×4 matrix under one key gets it as
  `matrix_field`. A pose-id column pairs views only when its ids are the
  file names' view tokens: ids that number the rows beside a time stamp in
  the file names pair by order (`by_index`) instead of a filename token the
  ids would never match. A header that maps to nothing leaves
  `robot_poses.columns` and `pose_convention` open as before, with a note
  naming it.
- The folder sniffer (`vcal init`, `sniff_folder_report`, Calibration
  Studio's new project) reads more folders:
  - A robot-pose file is found by its content, not only when its name
    contains `pose`: a file of matrices or a table whose header names a
    pose, with one pose per view, is drafted under any name, with
    `robot_poses.path` left in `_unresolved` for you to confirm. A file
    named `pose` still comes first. Manifests, exports, single transforms
    and other numeric tables are not taken for poses; two files that read
    as poses equally well leave `robot_poses.path` open with a note naming
    both. The format comes from the content too, so a JSON array or JSON
    lines are read whatever the file's extension.
  - View numbers compare by value: cameras that write `image7.png` and
    `frame_00007.png` share view 7 and pair `by_index` over a complete grid.
  - Signed and decimal numbers in file names are one number (`-2.5`,
    `1700000000.25`), so stage positions and time stamps with fractions
    read as one view token. Pose rows without ids are paired by the images'
    order only when the images list in the order of their numbers, which
    signed numbers do not.
  - A CSV whose first line is numbers has no header: every line is a pose,
    and the columns are left open with a note.
  - A JSON pose file's `matrix_field` is the one key that holds a 4×4
    matrix (16 numbers, flat or four rows of four) in every row.
- Calibration Studio's new-project dialog answers every open field of a
  drafted manifest in the dialog: a field that is a structure (the pose
  columns, the whole pose convention, the pairing) is a small form of its
  own with a Confirm, a pre-filled choice is confirmed with one click, and
  the rotation formats and transform directions say what they mean. The
  path picker offers "Add folder…" on the desktop wherever it is open (the
  new folder opens in it), and says in the browser that the server reads
  only the folders it was started with. The ring-grid target's coding reads
  "Coded rings" or "Plain + origin dots", and the plain board's origin-dot
  switch, which has one supported value, is no longer shown.
- The folder sniffer (`sniff_folder`, `vcal init`, `vcal project init`, the
  app's new-project dialog) reads a layout by its structure instead of one
  camera per folder: a folder per capture holding one file per camera
  (`captures/0003/cam1.png`), flat files with a camera prefix or suffix
  (`Cam1_<time>.png`, `0003_cam1.png`), and a folder holding a second
  stream of frames (`target_*.png` beside `laser_*.png`, drafted as one
  camera with `laser_images` or as two cameras, `cameras` left open). Each
  camera's images are the narrowest glob that matches exactly them, else an
  explicit list; an image that fits no stream of its folder is left out
  with a note, and a glob is narrowed (`[0-9]*.png`) where `*.png` would
  also list another stream or a dot-file. A pose file's pose count rules
  out readings with another view count. Drafts that change: a flat folder
  of two named streams (`left01.jpg`, `right01.jpg`), drafted before as one
  camera with every image, is two cameras with `cameras` open; a grid that
  also reads the other way round (6 camera folders of 8 images, or 8
  cameras of 6) leaves `cameras` open with the other reading, unless a
  pose file's count settles it.

- Calibration Studio's Calibrate screen shows the project's seed (its source
  and what it starts from), sets one of the project's runs as the seed or
  clears it, and links to the Device screen; a run's details say which seed
  it started from. `fix_poses` is a field of view numbers (`0, 3, 5-7`), not
  JSON. The top bar's device type and device lists open the Device screen,
  and the Library table keeps its name, verdict, RMS and actions in a narrow
  window instead of scrolling sideways.

- **Results move.** A Levenberg–Marquardt solve stops when it is within a
  hundredth of a standard deviation of its minimum, on both backends: the
  Gauss–Newton step still to make, in the Mahalanobis norm of the
  solution's covariance, is at most 0.01, so no parameter is further than
  0.01 of its σ (corrected by the step's gain ratio under a robust loss).
  The new reason is `SolveTermination::SigmaStep` (`"sigma_step"`). The
  rules on the last step's decrease, below 10⁻⁵ of the cost or 10⁻⁵ in
  absolute terms (`min_rel_decrease`, `min_abs_decrease`), no longer stop
  a solve: they allowed a last step of `√(10⁻⁵ (m − n))` σ, half a σ with
  28 000 residuals, and a step shortened by the damping or by a robust
  loss's reweighting left more. On the regression suite 39 of 102 solves
  ended more than 0.01σ from their minimum, 9 more than 0.1σ, the farthest
  0.85σ; now none ends more than 0.0015σ away, and a solve restarted from
  its result moves less than 0.002σ. Results change from the previous
  release by up to 0.093σ (rig hand-eye, rig bundle adjustment), and by
  1.03σ in the single-camera hand-eye with estimated robot-pose priors,
  whose re-weighting iteration had stopped on a stalled solve. Solves take
  about 45 % more iterations. Where a weakly determined parameter lies
  along a long valley (a Scheimpflug tilt under weak distortion), a solve
  no longer stops short of the minimum (up to 0.66σ before), and the
  stated σ there now agrees with the scatter of repeated calibrations
  (ratio 1.03–1.15, was 0.69–0.82). A coordinate held on its bound is held
  out of the measure, so such a solve still converges. A solve that makes
  no headway, a step moving it less than 0.001σ short of the minimum, stops
  as `SolveTermination::StalledStep` (`"stalled_step"`), which is not
  convergence: the result has no covariance, as at the iteration budget.
  Where a parameter is weakly determined or undetermined (a Scheimpflug
  tilt under distortion below about −0.05 % at the image corner) a solve
  now ends on its budget or a stall and reports its covariance unavailable,
  where it used to stop early in the valley and report one; the quality
  report still names the parameters that trade (see the export's
  `diagnostics.last_iterate_covariance`).

- **A Scheimpflug tilt is no longer fitted without lens distortion.** A
  camera configuration that frees the sensor tilt with no distortion model
  is an error in every workflow (`CameraConfig::validate`, a rig's
  `camera_overrides` alike), and so is a free tilt with every distortion
  term held at zero, refused before the solve: without distortion a tilted
  camera is exactly a pinhole with a shifted principal point and rotated
  poses, from any views, so the tilt is not determined. Free a radial term
  (`k1`), or hold the tilt (`fix.sensor = ["tilt_x", "tilt_y"]`).
  Distortion held at known non-zero values still determines a free tilt
  and is accepted. In Python the error is a `ValueError`, as is now every
  input error the solver raises (it was a `RuntimeError`).

- The HTML report's "mean error by image region" figure (errors binned at
  the observed pixel) is replaced by two figures from one residual map: the
  systematic error `observed − projected`, greyed where it is not
  significant, and the local RMS error.
- The desktop app is named Calibration Studio and lives in `apps/studio/`.
- Calibration Studio reads a picked or Quick Start manifest (TOML or JSON)
  with the library's manifest reader, as `vcal` does: a file that is not a
  manifest is refused when it is loaded, with the reason, rather than when
  the run starts.
- Calibration Studio's manifest and config forms, and the defaults they
  start from, come from the calibration library the app runs on, so they
  always match it; a preset's config changes apply by the library's rule,
  as `vcal run --config` applies a file.
- Calibration Studio shows TIFF, PNM and 16-bit frames (as the detectors
  see them) besides the formats a browser reads, caches what it derives from
  them, and computes a dense disparity map as a background job; the Depth
  view colours disparity and depth with the viridis colour map.
- Calibration Studio runs in a browser too: `calibration-studio-server`
  serves the whole app (projects and calibration runs included) from one
  binary with the page inside it, for a calibration station or a device on
  the network. It serves only its `--root` folders; off the machine itself
  it requires its token (printed in the start-up address, kept as an
  HttpOnly session cookie), answers only its own Host and page, and sends no
  cross-origin headers. It replaces the single-run browser viewer
  (`calib-viewer`). Recent projects are the back end's.
- Calibration Studio works on the library's calibration projects, the same
  folders `vcal` and Python use: a run always belongs to a project and is
  written by the library (record, export, quality report, report page), the
  Run workspace edits and saves the project's manifest and configuration
  (refusing to overwrite a project file changed on disk since it was opened),
  and every viewer names the run it shows. Runs take a label and a star, open
  their report, can be deleted, and say when they were made from other
  inputs than the project now states. Quick Start samples open as projects
  of their own; a dataset folder (its manifest drafted from its files) or a
  manifest file becomes a project from the Project menu; an export
  calibrated elsewhere is imported into a project as its next run; projects
  of the app's earlier format open and are written in the current format
  when first saved. The built-in preset list is gone.
- Calibration Studio has a new frame: a rail of seven screens (Library,
  Dataset, Detect, Calibrate, Inspect, Compare, Device; `⌘1` to `⌘7`) and a
  context bar that names the project and the current run with what that
  run is (the state of its files, its verdict in words, and whether the
  project changed since). The diagnose, 3D, epipolar and depth workspaces
  are the tabs of Inspect (Frames, Scene, Epipolar, Depth) and the Run
  workspace is Calibrate; the project, run and tab are in the address, so a
  link reopens the same place. A job indicator and tray follow every job
  (including another tab's) with its stage, a Cancel and the solver's cost;
  a change another tab or program makes to the open project arrives without
  a reload; a dropped connection says so and pauses what writes until it is
  back. `⌘K` opens a palette, `[` `]` `,` `.` step views and cameras, `?`
  lists the shortcuts; the server's sign-in is a page of its own. The old
  addresses still open. The screens beyond Inspect and Calibrate are not
  built yet and say so.
- Calibration Studio's back end serves what the Inspect, Detect and Compare
  screens show: a run's distortion map (lens and sensor layers), residual
  map (systematic error, RMS, standard error, significance and support,
  for all views or a subset) and projection σ, all on one grid per camera;
  every camera parameter with its σ or the reason it has none; the
  per-feature residuals and their statistics per camera and view; and the
  dataset's detections: what the detection cache holds of each image (and
  why the last run left an image out), one image's detection with what an
  overlay needs, a preview of one image with edited detector settings that
  writes nothing, and a job that detects every image. The frame view's
  residual arrows now point along `observed − projected`, the sign of every
  map and of the library's residuals.
- Calibration Studio's Library lists every project under its folders by
  device type and device (a project with no device is listed apart), each with
  the verdict and RMS of its latest run, a search and filters that a link
  reopens, and the folders it could not read. A new project is made in five
  steps (the data, its layout with the images laid out as a camera by view
  matrix and the fields the library could not decide asked as questions, the
  target, the device, the name and place), writing nothing until the last; an
  export calibrated elsewhere is imported as a run of the project it fits; a
  project's device is set from the context bar, whose device type and device
  list their siblings. `calibration-studio-server` previews the layout of a
  draft project in a folder that is not a project yet.
- Calibration Studio's Dataset screen describes how the data is laid out: a
  form of the manifest in groups (workflow, cameras, pairing, target, poses
  and motion, laser, detector) with the cameras as cards to add, duplicate,
  reorder and remove, beside the camera by view matrix of thumbnails that
  description finds (ten cameras by hundreds of views stay light; filters for
  the views with a missing image, one camera, a token) and the selected image
  in a zoomable stage. After each edit the library judges the draft and its
  messages appear under the fields they are about; Save writes the manifest
  into the project file and is refused while there are errors. Edits survive
  a change of the project file by another tab or program: the screen says so
  and puts them back on the new version. A manifest kept in a file of its own
  is shown read-only, with the way to copy it into the project.
- Calibration Studio reads and writes only inside its root folders. The
  desktop app starts with none and asks you to add one (Settings lists and
  removes them); a project or manifest that names a path outside them is
  refused. Folders, projects, manifests and exports are chosen in an in-app
  browser over the roots, on the desktop and in a browser alike.
- Calibration Studio's Inspect screen reads a run camera by camera in tabs
  beside the scene and the frames. Parameters lists every parameter of the
  camera, grouped, as value ± σ with its unit (or why there is no σ), copies
  them as JSON, and lists the pose parameters by σ. Distortion maps the
  displacement of the lens and of the sensor tilt over the sensor, with
  iso-lines, arrows and a vertical legend in pixels. Residuals maps the
  systematic residual (or its RMS, standard error, significance and support)
  for all views or a chosen few, fading what is not distinguishable from zero,
  with a sentence on where it peaks, and lists every feature's residual as a
  scatter and a table that select the view and feature the frame viewer then
  rings, with the reprojection statistics per camera and view. Projection σ
  maps how well each pixel's ray is determined. Quality lists the checks with
  their verdict, measured value and limit. The three maps share one viewer
  (pan and zoom, colour map, a fixed or automatic range, the frame as an
  underlay, a reading under the pointer); blank nodes are never drawn as zero.
  The frame viewer's toolbar uses the same style, its legend states the
  arrows' sign and anchor (`observed − projected`, from the observed corner),
  and the old Stats and Uncertainty side panels, which these tabs replace, are
  gone.
- **Desktop app IPC types (breaking):** `DisparityResult::plane_rms` (`planeRms`
  in TypeScript) is now `Option<f64>` (`null` when fewer than three finite
  disparities exist or the plane fit is singular/non-finite; it was an
  infinite value that serialized as `null` under a `number` type),
  and `undistort_points` now returns `Vec<Option<[f64; 2]>>` (`null` for pixels
  whose undistortion fails or is non-finite instead of `[NaN, NaN]`).
- **Desktop app run validation:** `DatasetSpec` validation and config topology
  validation now run before target detection rather than after.
- Performance and numerical improvements across optimization and MVG:
  single-pass Newton undistortion Jacobian evaluation for `BrownConrady5`,
  `RationalPolynomial`, and `ThinPrism`; stack-allocated 4×4 eigensolve in
  `mvg::solvers::triangulate_point_linear`; single-SVD decomposition in
  `mvg::solvers::decompose_essential`; analytic plane-fit Jacobian in
  `mvg::metrology`; buffer reuse, rolling SGM row buffers, and single-pass
  left-to-right ZNCC consistency reuse in `mvg::dense`; sparse 6×6 block
  hand-eye Jacobian propagation in rig laser-line bundle covariance; and
  skipping intermediate covariance solves during internal tilt-sweep and
  warm-start stages. Warm-start candidates are no longer rejected for a
  residual or Jacobian that is not finite at their solution (the final solve
  still is); the Scheimpflug tilt sweep subsamples views evenly, keeps their
  per-point covariances and respects the caller's fixed parameters, so it can
  settle in a different basin.
- **Parameter uncertainty, mixed noise.** When stated-noise residuals (pose
  priors, laser "consider" priors, stated pixel noise) are solved together
  with estimated-noise residuals, the estimated noise scale is
  `m_obs / (m_obs − tr(H⁻¹ H_obs))` — the degrees of freedom the estimated
  residuals actually have — instead of `m_obs / (m − n)`. Reported `σ` changes
  for hand-eye with robot-pose priors and for laser calibrations with stated
  priors; with estimated noise only, it is unchanged. A free parameter block
  no residual references is now reported as rank deficient (uncertainty
  unavailable) instead of receiving a covariance.
- **Laser-line residual.** The solver's line residual is the signed distance
  of the laser pixel to the projected plane–target intersection line (smooth
  through zero for the optimizer); a laser plane parallel to the target plane
  gives the distance to the line's vanishing line instead of no residual.
  Exported `residual_px` stays the absolute distance.
- **Rig hand-eye laser statistics.** `mean_laser_error_m` and
  `mean_laser_error_px` are means of absolute residuals, as documented
  (they were root mean squares), and `laser_count` counts the point-to-plane
  residuals only.
- **Validation.** `CalibrationSession::from_json` validates the stored
  configuration and input, so a session whose config is invalid under the
  current rules fails to load with the validation error. Configuration
  validation is stricter: a finite positive robust-loss scale, at least one
  camera with laser data in laser problems, finite robot poses, in-range
  `fix_poses` indices, per-view camera slot counts matching the rig, a
  positive chessboard `threshold_value`, and a Scheimpflug `max_abs_tilt`
  below π/2. A `DatasetSpec` with `robot_poses` or `pose_convention` on a
  topology without a robot, or with inconsistent target geometry, is
  rejected.
- **Minimal solvers and robust estimation.** EPnP evaluates the 1- to
  4-dimensional null-space candidates, refines each with Gauss–Newton and
  keeps the one with the lowest reprojection error; it returns
  `GeometryError::Singular` when no candidate puts every point in front of the
  camera. RANSAC scores every candidate a minimal solver returns, refits only
  a consensus that can beat the best, keeps a refit only when it keeps the
  whole consensus, only ever lowers its adaptive iteration bound, and ends
  with a least-squares refit on the winning consensus (repeated while the
  consensus grows), so the model it returns is the fit to the inliers it
  reports. The essential-matrix estimator rejects a sample
  with three collinear image points in either view. Equidistant
  initialization runs Nelder–Mead seeded and unseeded and keeps the lower
  cost. The Levenberg–Marquardt relative-step stop applies to the first
  attempt of an iteration only.
- **Error variants.** P3P, EPnP and DLT report mismatched point counts as
  `CountMismatch`; `dlt_ransac` without consensus reports `NoConsensus`.
- **Dense stereo.** Semi-global matching marks a pixel invalid when its
  matching cost is invalid at every disparity, and aggregates paths in a
  different order (sums can differ in the last bits; argmin ties can flip).
  `match_block` rejects inconsistent options (`sgm_p2 < sgm_p1`, a negative
  uniqueness ratio, a disparity range that overflows `i32`).
- `synthetic::planar::grid_points` and `grid_points_2d` return an empty grid
  for a zero dimension; `camera_matrix` decomposition normalizes `K` to
  `K₂₂ = 1`.
- The chessboard, ChArUco and PuzzleBoard detector is `calib-targets` 0.17.0.
  Two kinds of frame that used to deliver wrongly labelled corners now give
  no features: a ChArUco frame blurred past readability, whose board
  placement rested on marker reads no stronger than chance, and a
  chessboard frame whose small "grid" was assembled from saddle points that
  are not board corners. Other detections are unchanged. The detector
  version is part of the detection-cache key, so these caches are rebuilt
  on the next run. The Python examples' optional `calib-targets` package is
  0.17.0 or later.
- Calibration Studio colours the frame viewer's residual arrows and laser
  points on the same sequential colour map as its maps, over a range that fits
  the run, with a legend of that range; the maps' automatic range now reaches
  the largest value (or the 99.5th percentile when a few values lie far above)
  instead of a rounded-up step. A PuzzleBoard corner that disagrees with the
  master pattern is ringed on the image, an excluded feature is dimmed and
  crossed, and a modifier-drag box picks features.

### Documentation

- The documentation site has a landing page that leads to the book, the API
  reference and the desktop app's installers. The book moved to
  `https://vitalyvorobyev.github.io/calibration-rs/book/`; each of its old
  addresses forwards to the page's new one, so existing links keep working.
- The book has a new chapter, "Writing a Dataset Manifest": from a folder of
  images to a working manifest for one camera, a stereo pair, a camera on a
  robot arm (a matrix pose file and a CSV pose table) and cameras tiled in
  one image, with how to choose the image pairing and the robot's pose
  convention, and what a wrong convention does to a calibration. The README
  links it. A test keeps every complete manifest the book shows valid.
- "Calibrate Your Own Images" in the book's Getting Started chapter and the
  `calibrate_folder` example draft the manifest as `dataset.toml`, the file
  `vcal init` writes.
- The book's sensor chapter states what an estimated Scheimpflug tilt is:
  `atan(tan τ_s / m_p)` for a sensor tilted by `τ_s` behind a lens of
  pupil magnification `m_p`, the mechanical tilt only when `m_p = 1`.
- The book has one bibliography: the References page lists every work the
  book cites, and each chapter links its citations to it.
- The book's desktop-app chapter describes the app as it is: the Library,
  Dataset, Detect, Calibrate and Inspect screens, projects and runs, the
  desktop and the browser with its token, and the keyboard shortcuts.

### Fixed

- The minimal essential-matrix (5-point) and fundamental-matrix (7-point)
  solvers can no longer hang on an ill-conditioned sample: their singular
  value and Schur decompositions stop after a bounded number of sweeps and
  report an error (or skip that root) instead of iterating without end. A
  sample that converged before gives the same result, bit for bit.
- A manifest whose topology this version has no problem type for (one a
  newer dataset crate added) is an unsupported-topology error when run
  without a config, from `CalibrationConfig::patched` and in detection,
  instead of a panic.
- Calibration Studio's Scene draws each camera's frustum over its own image
  size, as the run records it (or the camera's region of interest), instead
  of 1024×768 for a camera without a region. A camera whose size the run does
  not state is drawn as its axes, without an image outline. The active
  camera's label gives its principal point, and the Scene says when an
  outline leaves the distortion out because the back end could not
  back-project the image border.
- Calibration Studio's Depth view no longer splits a flat board into two
  planes. The disparity search now spans the board's own disparities: its
  calibrated features at the selected pose, where both rectified images see
  them, plus a margin. It used to be set from the depth of the board origin,
  and on a strongly slanted or off-centre board part of the board fell
  outside it: those pixels matched at the edge of the search or on a
  repeated marker one period away, a second plane. The status bar shows
  the share of the valid pixels on the fitted plane as "inliers … % of
  valid" next to the planarity RMS, which is computed over those inliers
  alone.
- Calibration Studio's Depth view matches cameras that are tiles of one
  image (a manifest `roi_xywh`) from their own tiles. It used to apply the
  tile's calibration to the whole frame.
- The folder sniffer no longer drafts `by_index` pairing for cameras that
  each miss a different view: equal image counts paired the wrong images
  with no error. It now pairs by a generated `shared_filename_token` regex
  when the view token is in the file names, and leaves `pose_pairing` open,
  with a note saying why, when it is not or a pose file without ids would
  need the order.
- `vcal project init --manifest <file>` refuses a file that is not a valid
  manifest (another tool's `dataset.json`, a manifest that does not
  validate) with the manifest's error, before it writes anything; a draft
  that still lists `_unresolved` is referenced as before. Without
  `--manifest`, only a `dataset.toml` or `dataset.json` that is a manifest
  stops the draft; another file of that name is named on standard error and
  left alone.
- `vcal project init` writes the manifest, data folder and seed it names
  relative to the project folder (`../captures/dataset.toml` for a
  sibling), absolute only on another drive or when the two share nothing
  but the filesystem root, so a project moves with its data.
- `-o` makes the folder it writes into: `vcal seed from-runs` and
  `vcal seed from-spec` no longer fail after all their work on a missing
  folder, and `vcal init -o` makes its folder too.
- `vcal project scan` lists a device's project that has no runs yet
  (`no runs`) instead of leaving it out of the text listing.
- A library scan (`scan_library`, `vcal project scan`, the app's Library)
  names each project file inside another project's folder, which it does
  not read, in the new `LibraryScan::skipped` list with the project it is
  inside, instead of passing over it in silence; `vcal project scan`
  prints them on standard error.
- Comparing runs of two projects with the same id (`vcal project compare
  a run-001 b/runs/run-001`, `compare_recorded_runs`) names each with its
  project's folder (`b/run-001 vs a/run-001`), or its run folder when the
  project folders' names are the same too; runs of one project keep their
  ids.
- `vcal run` prints each camera's distortion coefficients and, for a tilted
  (Scheimpflug) sensor, `tilt_x` and `tilt_y` in degrees, with their σ; for
  a rig, each camera's heading gives the views it saw the target in. The
  `started from` line names the seed's source on one line, without the
  seed's or device spec's description.
- A calibration caches the detector's outcome for each image it detects no
  target in, so `cached_detection` (and the app's detection overview)
  says why it found nothing (not found with the detector's reason,
  ambiguous, filtered) without detecting again, as the image's detail
  does. Found features are unchanged.
- `project::compare_recorded_runs` and `Project::compare_runs` given no run
  return the comparison's error for fewer than two runs
  (`ProjectError::Compare`) instead of panicking; one run gives the same
  error before any export is read. Python `Project.compare_runs([])` and
  `project.compare_recorded_runs([])` raise `ProjectError` (kind
  `compare`).
- Calibration Studio no longer logs a `removeChild` error when the 3D scene is
  left for another screen, and the active camera's label there stays on one
  line.
- A solve with held parameters no longer stops before its minimum. The
  solver's relative-step rule measured a step against every parameter of
  the problem, the held ones too, so a few free parameters under a held
  camera (its intrinsics in pixels) counted a step of about 1.4e-5 as no
  step and stopped where they began. It now measures against the free
  parameters only. Results move where such a solve stopped that way: the
  laser planes of a rig laserline calibration (`rig_laserline_device`, and
  the warm start of `rig_handeye_laserline` when it uses the normalized
  line-distance residual), which often came back as the
  linear plane fit unchanged, now reach the least-squares minimum (on
  synthetic rigs the plane normal's RMS error falls by up to 20 %, and a
  plane seeded a degree and 2 mm off ends where the unseeded run does), and
  their stated σ is no longer inflated by a fit that had not converged;
  triangulated points (`mvg::triangulation`) converge a little further
  (board lengths measured with a stereo calibration move by up to 0.002σ).
  Calibrations whose cameras are free are unchanged.
- A rig laser run (`rig_laserline_device`) finds each of its views among
  the upstream rig hand-eye run's views by their images (the same file, or
  the same path within the dataset folder) or their pairing token, as the
  upstream export's image manifest records them. Before, it placed them by
  position when both runs kept the same number of views, so two runs that
  left out different views took the wrong board poses without an error. A
  view the upstream run left out, or one that matches two of its views, is
  now the error `RunError::UpstreamViewMatch` (Python `kind`
  `"upstream_view_match"`). An upstream export without an image manifest is
  matched as before.
- `mvg::decompose_homography` returns the plane normal (it returned a vector
  lying in the plane) and a proper rotation for reflected decompositions.
- Distortion fitting bounds the radius by the board points, not the pixel
  coordinates.
- `rectification::cloud` propagates covariance correctly when a point index
  repeats; bundle-adjustment parameter labels name the right blocks.
- Folder sniffing walks directory entries in sorted order and follows
  symlinks without cycles, so the manifest it writes does not depend on the
  filesystem's listing order.
- `vision_calibration::mvg::match_block` no longer panics on a 1-pixel-wide
  image with semi-global matching.
- Guarded zero-dimension planar grids (`nx == 0 || ny == 0`) in
  `synthetic::planar::{grid_points, grid_points_2d}` so empty boards return an
  empty vector cleanly.
- Fixed CLI verbose formatting of tagged `UncertaintyUnavailable` values and
  normalized empty manifest parent paths to `.` in both the CLI and desktop
  app backend.
- Fixed desktop backend lock contention by taking `ExportCache` snapshots
  before blocking compute and offloading I/O and CPU-heavy commands to
  blocking worker threads; added request-sequence guards and unmount cursor
  cleanup in the frontend.
- A solve that meets a residual whose Jacobian is not finite where it
  linearizes (a residual not differentiable there, such as `sqrt` at 0)
  fails with `Error::Numerical`, at the start, after a step or at the
  solution, on both solver backends. Before, both stopped at the first such
  point and reported it as converged: the tiny-solver backend set the
  derivative to 0 (`relative_step`, the parameter reported unobservable),
  the factrs backend found no step (`no_accepted_step`). The other solver
  errors name their cause: a cost that is
  not finite at the initial parameters, or normal equations that cannot be
  allocated.
- PuzzleBoard corners were reported 0.25 px too far right and down (+0.25
  px in x and in y). The detector finds corners on an image upscaled 2×,
  and their positions were divided by 2 to return to the image's pixels,
  which ignores that both images put integer coordinates at pixel
  centres; the corner detector's own upscale stage now maps them back
  exactly. A calibration from PuzzleBoard images moves its principal point
  `cx, cy` by −0.25 px; its reprojection error does not change. Corner
  detection is otherwise the same; decoding now reads the image as given
  rather than the upscaled copy, which in rare frames labels a few fewer
  corners at the image border. Cached PuzzleBoard detections are recomputed
  on the next run.

## [1.0.0-rc.1] - 2026-11-18

### Migration

- **The facade reaches every type it uses, each by one path** (breaking).
  - The `prelude` module is gone. Import from the modules:

    ```rust
    // before
    use vision_calibration::prelude::*;
    // after
    use vision_calibration::core::{BrownConrady5, FxFyCxCy, PlanarDataset, View, make_pinhole_camera};
    use vision_calibration::planar_intrinsics::PlanarIntrinsicsProblem;
    use vision_calibration::session::CalibrationSession;
    ```

  - `mvg::MvgError` is `mvg::Error` (and `vision_mvg::MvgError` is
    `vision_mvg::Error`), like the `Error` of every other module.
  - `mvg::solvers::dlt_homography_ransac` is removed: the robust homography
    is `mvg::robust::estimate_homography`, which scores the symmetric
    transfer error and returns a `HomographyEstimate`.

    ```rust
    // before
    let (h, inliers) = dlt_homography_ransac(&src, &dst, &opts)?;
    // after
    let corrs: Vec<Correspondence2D> = src.iter().zip(&dst)
        .map(|(s, d)| Correspondence2D::new(*s, *d)).collect();
    let HomographyEstimate { homography: h, inliers, .. } = estimate_homography(&corrs, &opts)?;
    ```

  - Tuples became named types: `fundamental_8point_ransac` returns a
    `FundamentalEstimate { fundamental, inliers }`, `init::pnp::dlt_ransac` a
    `PoseEstimate { pose, inliers }`, `decompose_essential` a
    `Vec<PoseCandidate>` (`rotation`, `translation`) and
    `mvg::residuals::epipolar_line_distance` an `EpipolarLineDistance`
    (`in_first`, `in_second`). `rq_decompose` keeps its `(K, R)` pair, the
    order of the product `M = K R`.

    ```rust
    // before
    let (f, inliers) = fundamental_8point_ransac(&p1, &p2, &opts)?;
    let (d1, d2) = epipolar_line_distance(&f, &c);
    // after
    let FundamentalEstimate { fundamental: f, inliers } = fundamental_8point_ransac(&p1, &p2, &opts)?;
    let EpipolarLineDistance { in_second: d1, in_first: d2 } = epipolar_line_distance(&f, &c);
    ```

  - `rig_laserline_device::step_init`, `step_init_with_seed` and
    `step_optimize` return a `PlaneInitResult` (the initial planes and each
    fit's RMSE) and a `PlaneOptimizeResult` (the planes in the rig and camera
    frames, the mean reprojection error and the per-camera statistics) instead
    of `()`; in Python the session's steps return the same values.
  - `common::CalibratedCameras` is sealed: the library's exports implement
    it, and a type of yours cannot.
  - `RansacOptions` is documented API of the robust estimators
    (`mvg::RansacOptions`).
  - New names for types the facade returned but did not export:
    `core::Ray`, `core::FixedParams`, `core::HomographySensor`,
    `dataset::ValidationError` and the manifest field types
    (`RobotPoseSource`, `PoseConvention`, `PoseColumnMap`,
    `TransformConvention`, `TranslationUnits`, `RotationFormat`,
    `RobotPoseFormat`, `ChessCornersDetectorSpec`, `CornerStrategySpec`,
    `CornerCovarianceSpec`, `ImageNoiseSpec`), so a hand-eye manifest can be
    built in code; `laserline_device::{LaserlineParams, LaserlineEstimate,
    LaserlineStats}`; `rig_handeye_laserline::{RigHandeyeLaserlineParams,
    RigHandeyeLaserlinePerCamStats}`; `mvg::solvers::GeometryError`, the error
    of the closed-form solvers and of `init::pnp`; `init::PlaneFitView`, the
    input of `init::LaserlinePlaneSolver` (it was `LaserlineView`).

- **Public types are `#[non_exhaustive]`; foreign error types are no longer
  exposed** (breaking). The library's signatures name only its own types and
  `nalgebra`:
  - `Error::Serde`, `DeviceSpecError::Json`, `RunError::BadGlob` and
    `RunError::Decode` carry the rendered message (and the path or pattern)
    as a `String`, no longer a `serde_json`, `glob` or `image` error.
  - `common::calibrated_cameras`, `common::check_export_version` and
    `common::read_export` take the export's JSON text (`&str`) instead of a
    `serde_json::Value`: pass `&std::fs::read_to_string(path)?` or
    `&value.to_string()`.
  - Enums that will grow a variant need a `_` arm in a `match`:
    `UncertaintyUnavailable`, `ResidualKind`, `FrameKind`, `ProblemKind`,
    `RobustLoss`, `SolverBackend`, `LaserlineResidualType`, `RobotPose`
    (information), `Detection`, the manifest enums (`TargetSpec`,
    `ImagePattern`, `PosePairing`, `RobotPoseFormat`, `RotationFormat`,
    `TransformConvention`, `TranslationUnits`, `CornerStrategySpec`,
    `ImageNoiseSpec`), `CornerStrategy`, `ImageNoise` and the error enums
    (`RunError`, `DeviceSeedError`, `DeviceSpecError`, `SniffError`,
    `CacheError`, `ValidationError`). `RunError` gains
    `UnsupportedOption` for a manifest value this version does not support.
  - Result structs can no longer be built with a struct literal outside the
    library, and a pattern over them needs `..`: `CameraParams`, the
    `*Estimate` and `*Params` of the optimization problems, `SolveReport`,
    `LaserlineStats`, `RobotPoseSigma`, `RobotRefinement`,
    `ProjectionUncertainty`, `LevelReport`, `ReprojReport`,
    `RigStageReprojection`, and the multiple-view results (`RelativePose`,
    `SceneDiagnostics`, `HomographyEstimate`, `HomographyDecomposition`,
    `StereoRectification`, `RectifiedMatch`, `DisparityMap`, `DenseCloud`,
    `DensePoint`, `TriangulatedPoint`). Build them with `Type::new(..)`;
    `CameraParams` also has `with_projection`, `with_distortion`,
    `with_sensor` and `with_intrinsics` to change one part.
  - `RansacOptions` is built with `RansacOptions::new(thresh)` and the
    `with_max_iters`, `with_min_inliers`, `with_confidence`, `with_seed` and
    `with_refit_on_inliers` methods, no longer with `..RansacOptions::new(t)`.
    `BlockMatchOptions` is built from `BlockMatchOptions::default()` by
    assigning the fields to change.

- **Exports and manifests carry their format version** (breaking). Every
  `*Export` has a required `schema_version` right after `kind`, `1` for all
  seven; an export without it, or with another number, is rejected with an
  error naming both versions, by the Rust readers, the Python `*Export`
  classes and the app. The dataset manifest's `version` is required (it used
  to default to `1`) and must be `1`. Add `"schema_version": 1` to saved
  exports and `version = 1` to manifests that lack it.

- **Serialized enums are snake_case** (breaking). Every enum value in a
  config, input or export is now spelled in snake_case, like the rest of the
  JSON (`"tiny_solver"`, `"eye_in_hand"` in manifests). Saved configs and
  exports written before need their values renamed:

  | Type | Before | After |
  |---|---|---|
  | `HandeyeMode` (`handeye_init.handeye_mode`) | `"EyeInHand"`, `"EyeToHand"` | `"eye_in_hand"`, `"eye_to_hand"` |
  | `HandeyeSolution`, `SingleCamHandeyeSolution`, `HandeyeManualInit` (the `mode` tag) | `"mode": "EyeInHand"` | `"mode": "eye_in_hand"` |
  | `LaserlineResidualType` (`laser_residual_type`) | `"PointToPlane"`, `"LineDistNormalized"` | `"point_to_plane"`, `"line_dist_normalized"` |
  | `RobustLoss` (every loss field) | `"None"`, `{"Huber": {"scale": 1.0}}` | `{"kind": "none"}`, `{"kind": "huber", "scale": 1.0}` |

  `RobustLoss` is now tagged by `kind` like `TargetSpec`, with the variants
  `none`, `huber`, `cauchy` and `arctan`; the Python helpers
  `robust_none()`, `robust_huber(scale)` and the like build the new shape.

  ```json
  // before
  { "handeye_mode": "EyeToHand", "laser_loss": { "Huber": { "scale": 1.0 } },
    "laser_residual_type": "PointToPlane" }
  // after
  { "handeye_mode": "eye_to_hand", "laser_loss": { "kind": "huber", "scale": 1.0 },
    "laser_residual_type": "point_to_plane" }
  ```

- **Hand-eye seeds and init results carry one tagged value per mode**
  (breaking). `HandeyeManualInit` of `single_cam_handeye` and `rig_handeye`
  is an enum with the variants of the export's `handeye`, tagged by `mode` in
  JSON; `Default` is gone (`HandeyeManualInit::unseeded(mode)` is the seed
  with nothing set). A seed whose variant is not the config's
  `handeye_init.handeye_mode` is an `Error::InvalidInput` before any work; it
  used to have its other-mode fields ignored. `HandeyeInitResult` holds
  `handeye`, a `SingleCamHandeyeSolution` or `HandeyeSolution` with both
  poses, in place of the optional poses (single camera) or `initial_handeye`
  and `initial_mode_target_pose` (rig). The serialized state of a hand-eye
  session changes with it (`initial_handeye` replaces the separate initial
  poses), so a saved session from before does not load.

  ```rust
  // before (rig)
  let seed = HandeyeManualInit { handeye: Some(mount), mode_target_pose: None };
  let init = step_handeye_init_with_seed(&mut session, seed, None)?;
  let (he, target) = (init.initial_handeye, init.initial_mode_target_pose);
  // after
  let seed = HandeyeManualInit::EyeInHand { gripper_se3_rig: Some(mount), base_se3_target: None };
  let init = step_handeye_init_with_seed(&mut session, seed, None)?;
  let HandeyeSolution::EyeInHand { gripper_se3_rig, base_se3_target } = init.handeye else { .. };
  ```

  ```python
  # before
  seed = rig_handeye.HandeyeManualInit(handeye=mount)
  init = session.step_handeye_init_with_seed(seed)  # init.initial_handeye
  # after
  seed = rig_handeye.EyeInHandManualInit(gripper_se3_rig=mount)
  init = session.step_handeye_init_with_seed(seed)  # init.handeye.gripper_se3_rig
  ```

  The single-camera seed follows with `gripper_se3_cam` / `cam_se3_base`
  (`single_cam_handeye.EyeInHandManualInit`, `EyeToHandManualInit`).

- **`CalibrationSession` keeps its fields behind methods** (breaking). The
  `config` and `exports` fields are private: read them with `config()` and
  `exports()`, and change the config with `set_config` or `update_config`,
  which validate it and apply the problem's invalidation policy. The
  step-function plumbing is no longer public (`set_output`, `log_success`,
  `log_success_with_notes`, `log_failure`), nor are the mutable accessors
  that bypassed validation (`input_mut`, `require_input_mut`, `output_mut`).
  `reset_output` is removed (it was `clear_output`), as is `reset_state`.

  ```rust
  // before
  let mode = session.config.handeye_init.handeye_mode;
  // after
  let mode = session.config().handeye_init.handeye_mode;
  ```

- **`HandeyeEstimate` records its `mode`** (breaking for code that builds
  one). The saved sessions of `single_cam_handeye` and `rig_handeye` carry it,
  and their `schema_version` is bumped (3 and 2), so a session saved before
  this release is refused with a version error instead of a decoding error.

- **The laserline device input is a dataset object** (breaking).
  `laserline_device::LaserlineDeviceInput` is `LaserlineDataset`, no longer
  a `Vec<LaserlineView>`: build it with `LaserlineDataset::new(views)?`,
  which checks each view, and read the views from its `views` field. Its JSON
  is `{"views": [...]}`, like the other inputs, instead of a bare array
  (Python's `LaserlineDeviceInput.to_payload()` writes the new form). A
  `laserline_device` session saved before this release is not readable: its
  `schema_version` is bumped (3), so it is refused with a version error.

  ```rust
  // before
  session.set_input(views)?;
  // after
  session.set_input(LaserlineDataset::new(views)?)?;
  ```

- **`mvg::dense::GrayImage` and `DisparityMap` check their size** (breaking).
  `new` returns a `Result` (an empty image, or a buffer whose length is not
  `width × height`, is an `InvalidInput` error; it used to panic), and the
  fields are private: read them with `width()`, `height()`, `data()` and
  `into_data()`. `StereoRectification::rectify_image` returns a `Result`
  (a `side` other than 0 or 1 is an error; it used to panic).

  ```rust
  // before
  let img = GrayImage::new(w, h, pixels);
  let rect = rectification.rectify_image(0, &img, w, h);
  // after
  let img = GrayImage::new(w, h, pixels)?;
  let rect = rectification.rectify_image(0, &img, w, h)?;

- **Exports are flat and poses use one spelling** (breaking). The
  `planar_intrinsics` and `laserline_device` exports no longer wrap their
  result in `params`: the camera, the per-view poses and the laser plane sit
  at the top level, like in the other five exports. Every pose names its
  camera frame `cam`, as `cam_se3_rig` always did, and a view index is called
  `view`. Saved exports, residual records and image manifests written before
  need the renames below; the uncertainty labels follow
  (`camera_se3_target.rx` is now `cam_se3_target.rx`).

  ```json
  // before (planar_intrinsics)
  { "kind": "planar_intrinsics",
    "params": { "camera": { ... }, "camera_se3_target": [ ... ] },
    "mean_reproj_error": 0.4, "per_cam_reproj_errors": [0.4], ... }
  // after
  { "kind": "planar_intrinsics",
    "camera": { ... }, "cam_se3_target": [ ... ],
    "mean_reproj_error": 0.4, "per_cam_reproj_errors": [0.4], ... }
  ```

  The `laserline_device` export reads `{ kind, camera, cam_se3_target,
  laser_plane, stats, ... }`; its `params.poses` is `cam_se3_target` and
  `params.plane` is `laser_plane`.

  | Before | After |
  |---|---|
  | `camera_se3_target` (planar and laserline per-view poses, hand-eye views) | `cam_se3_target` |
  | `gripper_se3_camera`, `camera_se3_base` (single-camera hand-eye) | `gripper_se3_cam`, `cam_se3_base` |
  | `RigExtrinsicsParams.cam_to_rig`, `.rig_from_target` | `rig_se3_cam`, `rig_se3_target` |
  | `HandeyeParams.cam_to_rig`, `RigHandeyeLaserlineParams.cam_to_rig`, `RigLaserlineUpstream.cam_to_rig` | `rig_se3_cam` |
  | `LaserlineParams.poses` | `cam_se3_target` |
  | `IntrinsicsManualInit.poses`, `IntrinsicsInitResult.poses`, `DeviceManualInit.poses`, `DeviceInitResult.poses` | `cam_se3_target` |
  | single-camera hand-eye `IntrinsicsManualInit.target_poses`, `IntrinsicsInitResult.target_poses`, `IntrinsicsOptimizeResult.target_poses` | `cam_se3_target` |
  | rig `per_cam_target_poses` (`[view][cam]`, the target's pose in each camera) | `cam_se3_target` |
  | `TargetFeatureResidual.pose`, `LaserFeatureResidual.pose`, `LaserLineTrace.pose`, `FrameRef.pose` | `view` |
  | `export.params.camera`, `.params.camera_se3_target` (planar) | `export.camera`, `export.cam_se3_target` |
  | `export.params.camera`, `.params.poses`, `.params.plane` (laserline) | `export.camera`, `export.cam_se3_target`, `export.laser_plane` |
  | Python `LaserlineDeviceExport.params` (`LaserlineParams`) | `camera`, `cam_se3_target`, `laser_plane` |
  | Python `res.target.pose` | `res.target.view` |

  ```rust
  // before
  let k = export.params.camera.intrinsics;
  let plane = laserline_export.params.plane;
  // after
  let k = export.camera.intrinsics;
  let plane = laserline_export.laser_plane;

  ```

- **Configs, seeds and exports cannot state impossible combinations**
  (breaking). Five shapes changed:

  - `RobotPoseConfig` is an enum, `exact` or `refine` with its prior
    (`RobotPosePrior`: `rot_sigma`, `trans_sigma`, `estimate_sigma`). The
    sigmas used to sit beside a `refine` flag that made them meaningless,
    and the problems checked them differently; now a `refine` prior is
    validated the same way everywhere, and an `exact` config has none.

    ```json
    // before
    { "robot_poses": { "refine": true, "rot_sigma": 0.0087, "trans_sigma": 0.001, "estimate_sigma": true } }
    { "robot_poses": { "refine": false, "rot_sigma": 0.0087, "trans_sigma": 0.001, "estimate_sigma": true } }
    // after
    { "robot_poses": { "kind": "refine", "rot_sigma": 0.0087, "trans_sigma": 0.001, "estimate_sigma": true } }
    { "robot_poses": { "kind": "exact" } }
    ```

    ```rust
    // before
    config.robot_poses.refine = false;
    // after
    config.robot_poses = RobotPoseConfig::Exact;
    config.robot_poses = RobotPoseConfig::Refine(RobotPosePrior::new(0.0087, 1e-3));
    ```

    Python: `RobotPoseConfig.exact()`, `RobotPoseConfig.refine(rot_sigma=...,
    trans_sigma=..., estimate_sigma=...)` and the field `prior`.

  - The robot-pose correction of a hand-eye result is one optional value,
    `robot_refinement { deltas, sigma }`, in the single-camera, rig and
    rig-laser exports (and in `HandeyeEstimate`). It replaces the two
    optional fields `robot_deltas` and `robot_pose_sigma`, which were always
    set together.

    ```json
    // before
    { "robot_deltas": [[0, 0, 0, 0, 0, 0]], "robot_pose_sigma": { "rot_sigma": 0.001, "trans_sigma": 0.0005 } }
    // after
    { "robot_refinement": { "deltas": [[0, 0, 0, 0, 0, 0]], "sigma": { "rot_sigma": 0.001, "trans_sigma": 0.0005 } } }
    ```

    Python: `export.robot_refinement.deltas` and `.sigma`.

  - `RigManualInit` seeds the rig poses as one `poses: Option<RigPoses>`
    (`RigPoses::new(cam_se3_rig, rig_se3_target)`) in place of the two
    options that had to be set together.

    ```rust
    // before
    seed.cam_se3_rig = Some(cam_se3_rig);
    seed.rig_se3_target = Some(rig_se3_target);
    // after
    seed.poses = Some(RigPoses::new(cam_se3_rig, rig_se3_target));
    ```

    Python: `RigManualInit(poses=RigPoses(cam_se3_rig=..., rig_se3_target=...))`.

  - `RigHandeyeConfig.manual_init` now seeds `step_intrinsics_init_all` as it
    already seeded `run_calibration`; a step-by-step run with a configured
    seed starts from it instead of a full auto-init.
    `step_intrinsics_init_all_with_seed` takes an explicit seed that
    overrides the config's.

  - `RigLaserlineDeviceInput` no longer has `initial_planes_cam`; seed the
    laser planes with `step_init_with_seed(PlaneManualInit { laser_planes_cam })`
    (Python: `RigLaserlineDeviceSession.step_init_with_seed`).

    ```rust
    // before
    RigLaserlineDeviceInput { dataset, upstream, initial_planes_cam: Some(planes) }
    // after
    RigLaserlineDeviceInput { dataset, upstream }
    ```

- **One config grammar across the problem types** (breaking). Every config
  is grouped by stage, in the order the steps run, and a stage has the same
  group name in every problem: `camera`, `intrinsics_init`, the refinement
  stages (`optimize`, `intrinsics_optimize`, `rig`, `handeye_optimize`,
  `joint_optimize`) and `solver`. `solver` holds the solver engine only
  (`max_iters`, `verbosity`, `backend`). Each refinement stage carries the
  robust loss of the residuals it solves, named by their family:
  `reprojection_loss` for the target corners, `laser_loss` for the laser
  residuals. Where one `solver.robust_loss` drove several stages, each stage
  now has its own loss: set the old value in every one of them to keep a
  config's results (the defaults are unchanged). A stage loss of its own
  lets a convex loss (`huber`) start a problem and a redescending one
  (`cauchy`, `arctan`) finish it.

  | Problem | Before | After |
  |---|---|---|
  | `planar_intrinsics` | `init` | `intrinsics_init` |
  | `planar_intrinsics` | `fix_poses` | `optimize.fix_poses` |
  | `planar_intrinsics` | `solver.robust_loss` | `optimize.reprojection_loss` |
  | `laserline_device` | `init` | `intrinsics_init` |
  | `laserline_device` | `optimize.calib_loss`, `optimize.calib_weight` | `optimize.reprojection_loss`, `optimize.reprojection_weight` |
  | `laserline_device` | `solver.robust_loss` | removed (see below) |
  | `single_cam_handeye` | `intrinsics` | `intrinsics_init` |
  | `single_cam_handeye` | `robot_poses` | `handeye_optimize.robot_poses` |
  | `single_cam_handeye` | `solver.robust_loss` | `intrinsics_optimize.reprojection_loss`, `handeye_optimize.reprojection_loss` |
  | `rig_extrinsics` | `intrinsics` | `intrinsics_init` |
  | `rig_extrinsics` | `solver.robust_loss` | `intrinsics_optimize.reprojection_loss`, `rig.reprojection_loss` |
  | `rig_handeye` | `intrinsics` | `intrinsics_init` |
  | `rig_handeye` | `solver.robust_loss` | `intrinsics_optimize.reprojection_loss`, `rig.reprojection_loss`, `handeye_optimize.reprojection_loss` |
  | `rig_laserline_device` | `laser_residual_type` | `optimize.laser_residual_type` |
  | `rig_laserline_device` | (fixed Huber at 1) | `optimize.laser_loss` (default Huber at 1) |
  | `rig_laserline_device` | `solver.robust_loss` | removed (it was not read) |
  | `rig_handeye_laserline` | `handeye.…`, `laserline_init.…` | as `rig_handeye` and `rig_laserline_device` above |
  | `rig_handeye_laserline` | `joint_optimize.solver` | `solver` |
  | `rig_handeye_laserline` | `joint_optimize.calib_loss`, `joint_optimize.calib_weight` | `joint_optimize.reprojection_loss`, `joint_optimize.reprojection_weight` |
  | `rig_handeye_laserline` | `laserline_init.solver.robust_loss`, `joint_optimize.solver.robust_loss` | removed (they were not read) |

  A laserline device's `solver.robust_loss` applied only to the initial
  camera-only solve of a Scheimpflug camera whose tilt is estimated and not
  seeded; that solve is now plain least squares, as it was by default. New
  Rust group types: `common::config::IntrinsicsOptimizeConfig`,
  `planar_intrinsics::PlanarOptimizeConfig`,
  `single_cam_handeye::SingleCamHandeyeOptimizeConfig` and
  `rig_laserline_device::PlaneOptimizeConfig`; `RigConfig` and the rig
  `HandeyeOptimizeConfig` gain `reprojection_loss`, and `JointOptimizeConfig`
  loses `solver`. Python has the same classes.

  ```json
  // planar_intrinsics, before → after
  { "init": { "iterations": 2, "fix_k3": true }, "fix_poses": [],
    "solver": { "max_iters": 120, "verbosity": 0, "robust_loss": { "kind": "huber", "scale": 1.0 }, "backend": "tiny_solver" } }
  { "intrinsics_init": { "iterations": 2, "fix_k3": true },
    "optimize": { "reprojection_loss": { "kind": "huber", "scale": 1.0 }, "fix_poses": [] },
    "solver": { "max_iters": 120, "verbosity": 0, "backend": "tiny_solver" } }

  // laserline_device
  { "init": { … }, "optimize": { "calib_loss": { … }, "calib_weight": 1.0, … }, "solver": { …, "robust_loss": { "kind": "none" } } }
  { "intrinsics_init": { … }, "optimize": { "reprojection_loss": { … }, "reprojection_weight": 1.0, … }, "solver": { … } }

  // single_cam_handeye
  { "intrinsics": { … }, "handeye_init": { … }, "robot_poses": { "kind": "refine", … },
    "solver": { …, "robust_loss": { "kind": "huber", "scale": 1.0 } } }
  { "intrinsics_init": { … },
    "intrinsics_optimize": { "reprojection_loss": { "kind": "huber", "scale": 1.0 } },
    "handeye_init": { … },
    "handeye_optimize": { "reprojection_loss": { "kind": "huber", "scale": 1.0 }, "robot_poses": { "kind": "refine", … } },
    "solver": { … } }

  // rig_extrinsics
  { "intrinsics": { … }, "rig": { "reference_camera_idx": 0, … }, "solver": { …, "robust_loss": { "kind": "huber", "scale": 1.0 } } }
  { "intrinsics_init": { … },
    "intrinsics_optimize": { "reprojection_loss": { "kind": "huber", "scale": 1.0 } },
    "rig": { "reference_camera_idx": 0, …, "reprojection_loss": { "kind": "huber", "scale": 1.0 } },
    "solver": { … } }

  // rig_handeye: as rig_extrinsics, plus
  { "handeye_optimize": { "robot_poses": { … }, "refine_intrinsics": true, … } }
  { "handeye_optimize": { "reprojection_loss": { "kind": "huber", "scale": 1.0 }, "robot_poses": { … }, "refine_intrinsics": true, … } }

  // rig_laserline_device
  { "laser_residual_type": "line_dist_normalized", "solver": { …, "robust_loss": { "kind": "none" } } }
  { "optimize": { "laser_residual_type": "line_dist_normalized", "laser_loss": { "kind": "huber", "scale": 1.0 } }, "solver": { … } }

  // rig_handeye_laserline
  { "handeye": { … }, "laserline_init": { "laser_residual_type": "point_to_plane", "solver": { … } },
    "joint_optimize": { "solver": { "max_iters": 30, … }, "calib_loss": { … }, "calib_weight": 1.0, … } }
  { "handeye": { … }, "laserline_init": { "optimize": { "laser_residual_type": "point_to_plane", "laser_loss": { … } }, "solver": { … } },
    "joint_optimize": { "reprojection_loss": { … }, "reprojection_weight": 1.0, … },
    "solver": { "max_iters": 30, … } }
  ```

  ```rust
  // before
  config.solver.robust_loss = RobustLoss::Huber { scale: 1.0 };
  // after (rig_handeye)
  let huber = RobustLoss::Huber { scale: 1.0 };
  config.intrinsics_optimize.reprojection_loss = huber;
  config.rig.reprojection_loss = huber;
  config.handeye_optimize.reprojection_loss = huber;
  ```

- **One name per statistic, per laser plane and per problem kind**
  (breaking). Saved exports and code that reads them need the renames below.

  | Where | Before | After |
  |---|---|---|
  | `rig_laserline_device`, `rig_handeye_laserline` exports; `RigLaserlineEstimate` | `per_camera_stats` | `per_cam_stats` |
  | `rig_handeye_laserline` per-camera stats | `mean_reproj_error_px`, `max_reproj_error_px`, `reproj_histogram_px` | `mean_reproj_error`, `max_reproj_error`, `reproj_histogram` |
  | `rig_handeye_laserline` per-camera stats | `mean_laser_err_m`, `max_laser_err_m`, `mean_laser_err_px`, `max_laser_err_px` | `mean_laser_error_m`, `max_laser_error_m`, `mean_laser_error_px`, `max_laser_error_px` |
  | `RigHandeyeLaserlineEstimate` | `planes_rig`, `mean_reproj_error_px` | `laser_planes_rig`, `mean_reproj_error` |
  | `RigHandeyeLaserlineParams` | `planes_cam` | `laser_planes_cam` |
  | `LaserlineParams`, `DeviceManualInit`, `DeviceInitResult` | `plane` | `laser_plane` |
  | `PlaneManualInit`, `JointManualInit` | `planes_cam` | `laser_planes_cam` |
  | every export's `diagnostics.per_feature_residuals` | `target_hist_per_camera`, `laser_hist_per_camera` | `target_hist_per_cam`, `laser_hist_per_cam` |
  | manifest `topology`, export `kind` (Rust) | `dataset::Topology`, `common::ExportKind` | `dataset::ProblemKind` (same JSON values) |
  | manifest and detector `image_noise` | `{ known = σ }`, `ImageNoiseSpec::Known` | `{ stated = σ }`, `ImageNoiseSpec::Stated` |

  The manifest's `topology` and every export's `kind` are one enum,
  `vision_calibration::dataset::ProblemKind`; their JSON spellings are
  unchanged. The saved sessions of all seven problem types carry the new
  configs, and their `schema_version` is bumped, so a session saved before
  this release is refused with a version error.

- **Python names are the Rust names; `calibrate_dataset` is the library's
  runner** (breaking, Python). Where a Python name and its Rust type
  disagreed, the Python name follows Rust, one capability has one path, and
  `calibrate_dataset` returns what the Rust runner returns.

  | Before | After |
  |---|---|
  | `vc.ParameterUncertainty` | `vc.ParameterCovariance` |
  | `vc.Camera` | `vc.CameraParams` |
  | `vc.RigHandeyeSolution` | `vc.HandeyeSolution` |
  | `vc.run_planar_intrinsics(input, config)` | `vc.planar_intrinsics.run_calibration(input, config)` |
  | `vc.run_single_cam_handeye(...)` | `vc.single_cam_handeye.run_calibration(...)` |
  | `vc.run_rig_extrinsics(...)` | `vc.rig_extrinsics.run_calibration(...)` |
  | `vc.run_rig_handeye(...)` | `vc.rig_handeye.run_calibration(...)` |
  | `vc.run_laserline_device(...)` | `vc.laserline_device.run_calibration(...)` |
  | `vc.run_rig_laserline_device(...)` | `vc.rig_laserline_device.run_calibration(...)` |
  | `vc.run_rig_handeye_laserline(...)` | `vc.rig_handeye_laserline.run_calibration(...)` |
  | `dataset_runner.CalibrationResult` | `dataset_runner.CalibrationExport` |

  `calibrate_dataset` now runs the Rust runner: the manifest's topology picks
  the converter and the problem there, not in Python. It returns a
  `dataset_runner.DatasetCalibration` (the export, `image_sizes`,
  `usable_views`, `total_views` and the `rejected` detections) instead of
  the export alone, and its arguments are unchanged:

  ```python
  # before
  result = vc.calibrate_dataset(manifest, cache=cache)
  # after
  run = vc.calibrate_dataset(manifest, cache=cache)
  result = run.export
  report = vc.assess(result, image_sizes=run.image_sizes)
  ```

  The one-shot `run_calibration` of a problem module runs a session, so an
  input the problem rejects while running raises `ValueError`, as it does
  from the session, where `run_*` raised `RuntimeError`.

  A config dataclass of another topology than the manifest's raises
  `ValueError` before any image is read, and a manifest payload that does not
  parse raises `ValueError` rather than `TypeError`.

- **One manual intrinsics seed type per family, in `common`** (breaking).
  Planar intrinsics and single-camera hand-eye share one
  `IntrinsicsManualInit`; the rig problems' per-camera seed is
  `RigIntrinsicsManualInit`. Both are reached through `common` only. The
  JSON of the seeds is unchanged; in the config schemas the definition the
  rig hand-eye `manual_init` names is `RigIntrinsicsManualInit`.

  | Before | After |
  |---|---|
  | `planar_intrinsics::IntrinsicsManualInit` | `common::IntrinsicsManualInit` |
  | `single_cam_handeye::IntrinsicsManualInit` | `common::IntrinsicsManualInit` |
  | `rig_extrinsics::IntrinsicsManualInit` | `common::RigIntrinsicsManualInit` |
  | `rig_handeye::IntrinsicsManualInit` | `common::RigIntrinsicsManualInit` |
  | Python `rig_extrinsics.IntrinsicsManualInit`, `rig_handeye.IntrinsicsManualInit` | `vc.RigIntrinsicsManualInit` |

  In Python `vc.IntrinsicsManualInit` and `vc.RigIntrinsicsManualInit` are
  importable from the package root; the problem modules re-export them.

- **`vision_calibration.types` carries only the generated payload types and
  `ProgressCallback`** (breaking, Python). Its other aliases are removed; use
  the generated type each named: `Transform` → `Iso3`, `IntrinsicsPayload` →
  `FxFyCxCy`, `DistortionPayload` and `DistortionParamsPayload` →
  `DistortionParams`, `ScheimpflugPayload` → `ScheimpflugParams`,
  `LaserPlanePayload` → `LaserPlane`, `DistortionModel` → `DistortionKind`,
  `ProjectionModel` → `ProjectionKind`, `SensorModel` → `SensorKind`,
  `DistortionBrownConrady5` / `DistortionDivision` / `DistortionRational` /
  `DistortionThinPrism` → `DistortionParams_BrownConrady5` / `_Division` /
  `_Rational` / `_ThinPrism`, `RobustLossHuber` / `RobustLossCauchy` /
  `RobustLossArctan` → `RobustLoss_Huber` / `_Cauchy` / `_Arctan`,
  `UncertaintyUnavailableReason` → `UncertaintyUnavailable`. `JsonObject`
  and `JsonArray` are `dict[str, Any]` and `list[Any]`; `Se3Delta` is
  `list[float]`.

- **Configs, manifests, observation containers and results can grow
  without a breaking release** (breaking). The types below are
  `#[non_exhaustive]`: outside this library they are built with `new(...)`
  (the required fields; optional ones start at their defaults and are set
  on the value) or `Default` (set the fields after), never with a struct
  literal or `..Default::default()`. A pattern that names their fields ends
  in `..`, and a `match` on `NoiseLevel`, `Detection` or `Captures` needs a
  wildcard arm. Their fields stay public and their JSON is unchanged.

  ```rust
  // before
  let config = ChessboardConfig { rows: 17, cols: 28, square_size_m: 0.02, chess_corners: None };
  let view = RigView { obs: RigViewObs { cameras: vec![left, right] }, meta: NoMeta };
  let opts = IterativeIntrinsicsOptions { iterations: 2, ..Default::default() };
  // after
  let config = ChessboardConfig::new(17, 28, 0.02);
  let view = RigView::new(RigViewObs::new(vec![left, right]), NoMeta);
  let mut opts = IterativeIntrinsicsOptions::default();
  opts.iterations = 2;
  ```

  - `core`: `CameraModelSpec::new`, `CameraFix` (`Default`),
    `ParameterCovariance::new`, `ViewCovariance::new`, `ResidualNoise::new`,
    `SecondOrderError::new`, `CombinationTerm::new`, `NoiseLevel`,
    `View::new`, `RigViewObs::new`, `RigView::new`, `RigDataset::new`,
    `PlanarDataset::new`.
  - `detect`: `ChessboardConfig::new`, `CharucoConfig::new`,
    `PuzzleboardConfig::new`, `RinggridConfig::new`, `ChessCornersConfig`
    (`Default`), `CornerCovariance::new`, `Feature::new` (with
    `with_cov_px`), `CacheKey` (`for_detection`, `from_inputs`),
    `CachedFeatures::new`.
  - `dataset`: `DatasetSpec::new` (the current format version),
    `CameraSource::new`, `LaserExtractionSpec`, `DetectorSpec` and
    `ChessCornersDetectorSpec` (`Default`), `CornerCovarianceSpec::new`,
    `RobotPoseSource::new`, `PoseColumnMap::new`, `PoseConvention::new`, and
    the `TargetSpec` variants, built with `TargetSpec::chessboard`,
    `charuco`, `puzzleboard` and `ringgrid`.
  - `device_seed`: `DeviceSpec::new`, `CameraDeviceSpec::new`,
    `ScheimpflugMountSpec::new`, `RigLayoutSpec::new`,
    `CameraMountSpec::new`, `NominalPoseSpec::new`, `LaserPlaneSpec::new`.
  - `common`: `RobotPoseMeta::new`, `RigLaserlineView::new`.
  - `single_cam_handeye`: `SingleCamHandeyeInput::new`.
  - `laserline_device`: `LaserlineMeta::new`.
  - `rig_laserline_device`: `RigLaserlineDeviceInput::new`,
    `RigUpstreamCalibration::new` (no covariance; set `uncertainty` to add
    it), `RigLaserlineDataset::new`.
  - `rig_handeye_laserline`: `RigHandeyeLaserlineInput::new`,
    `RigHandeyeLaserlineView::new`.
  - `session`: `InvalidationPolicy` (its constants and `Default`).
  - `dataset_runner`: `Detection` and the result `PairedViews`.
  - `init`: `DistortionFitOptions` and `IterativeIntrinsicsOptions`
    (`Default`), and the results `LinearPlaneEstimate`,
    `EquidistantIntrinsicsLinearInit` and `ExtrinsicPoses`.
  - `mvg`: `laser::LaserObservation::new`, `pose::PoseObservation::new`,
    `triangulation::RigObservation::new`, `types::PixelMatch::new`,
    `types::Captures`, and the results `laser::LaserPoint` and
    `solvers::CameraMatrixDecomposition`.

- **Every type is reached by one path** (breaking).
  - The seeds and results of the stages both rig workflows run, and the
    hand-eye refinement result both hand-eye workflows share, are in
    `common` only. `rig_extrinsics::RigManualInit`,
    `rig_handeye::RigManualInit` → `common::RigManualInit`;
    `rig_extrinsics::RigPoses`, `rig_handeye::RigPoses` →
    `common::RigPoses`; `rig_extrinsics::RigInitResult`,
    `rig_handeye::RigInitResult` → `common::RigInitResult`;
    `single_cam_handeye::HandeyeOptimizeResult`,
    `rig_handeye::HandeyeOptimizeResult` → `common::HandeyeOptimizeResult`.
    The per-camera intrinsics result of a rig is renamed so it does not
    share a name with the one-camera result:
    `rig_extrinsics::IntrinsicsInitResult`,
    `rig_handeye::IntrinsicsInitResult` → `common::RigIntrinsicsInitResult`
    (`planar_intrinsics::IntrinsicsInitResult` and
    `single_cam_handeye::IntrinsicsInitResult` are unchanged). Python
    follows: the classes are in `vision_calibration.common` and the package
    root, and `rig_extrinsics.IntrinsicsInitResult` /
    `rig_handeye.IntrinsicsInitResult` are `RigIntrinsicsInitResult`.

    ```rust
    // before
    use vision_calibration::rig_extrinsics::{RigManualInit, RigPoses};
    // after
    use vision_calibration::common::{RigManualInit, RigPoses};
    ```

  - `dataset::samples` lists its public items (`Sample`, `FetchError`,
    `CACHE_DIR_ENV`, `catalogue`, `sample`, `sample_dir`, and with the
    `fetch` feature `fetch` and `default_cache_dir`); the undocumented
    download helpers it also exposed are gone from the facade.
  - `init::pnp::PoseEstimate::pose` is `cam_se3_world`, the name of the
    pose it holds.

    ```rust
    // before
    let pose = dlt_ransac(&world, &image, &k, &opts)?.pose;
    // after
    let pose = dlt_ransac(&world, &image, &k, &opts)?.cam_se3_world;
    ```

  - `core::FixedParams`, the fixed-parameter indices `CameraFix::resolve`
    returns, is documented and `#[non_exhaustive]`. The model slots of
    `core::CameraModel` (`core::AnyProjection`, `core::AnyDistortion`,
    `core::AnySensor`) are documented and exported from `core`; they are
    `#[non_exhaustive]`, so a `match` on them needs a wildcard arm.
  - `dataset::DATASET_SPEC_VERSION`, the manifest format version, is
    exported beside `DatasetSpec`.
  - In the lower crates, items the facade does not offer are no longer
    public API: `vision_calibration_linear::planar_pose::PlanarPoseSolver`
    is removed (use `estimate_planar_pose_from_h`), as is the unused
    `vision_calibration_linear::extrinsics::MultiCamExtrinsicsInit`; the
    multi-level reprojection reports of
    `vision_calibration_pipeline::analysis`, `vision_calibration_core`'s
    `TargetPose` and `compute_mean_reproj_error`, and
    `vision_calibration_optim`'s `LaserResidualRecords` and
    `compute_*laserline_feature_residuals` are internal.

### Changed

- The default solver backend runs on `tiny-solver` 0.19, which builds each
  Jacobian with dual numbers on the stack and assembles it without locking.
  Non-linear solves are 1.5–2.9× faster per workflow with all cores (2.1× at
  the median) and 3.0–3.7× faster on one thread. Results are unchanged: bit
  for bit, except some laser workflows with a fisheye camera, which differ
  at the level of floating-point rounding (final cost within 1e-13
  relative).
- The Python package is built on PyO3 0.30 (with `numpy` and `pythonize`
  0.30). It still supports Python 3.10 and later, and its API is unchanged.
- Config validation errors name the full path of the field they reject:
  `solver.max_iters`, `intrinsics_init.iterations` and
  `handeye_init.min_motion_angle_deg`, the same in every problem type. In
  Python, a feature or laser-extractor array with the wrong number of
  columns is reported as `<name> must have shape (N, cols)`, like every
  other array argument, and a feature array with the wrong number of rows
  names that array. The checks themselves are unchanged.
- The chessboard, ChArUco and PuzzleBoard detector is `calib-targets` 0.16.3.
  A grid cell next to a missing corner no longer discards the connected
  patch of the board around it, so partly occluded boards keep more corners.
  The detector version is part of the detection-cache key, so these caches
  are rebuilt on the next run.
- The ring-grid detector is `ringgrid` 0.16.0. Its version is part of the
  detection-cache key, so ring-grid caches are rebuilt on the next run. What
  ring-grid targets now give:
  - Features only from a view whose place on the board is corroborated (by
    agreeing decoded codes, or by the origin dots); a view with a few
    isolated markers or unreadable codes yields none, instead of possibly
    wrong board positions. A coded marker takes the position of the grid
    cell it sits in, so a misread code no longer mislabels it, and more
    markers are labelled on tilted and partial views.
  - Only markers with a perspective-corrected centre, and with a confidence
    of at least 0.03 on the detector's new centre-accuracy score; markers
    whose centre is less certain are left out, so the feature count per view
    can drop, mostly for small, strongly tilted rings.
  - With `center_method = "photometric"`, far more plain markers keep a
    photometric centre, so plain boards return more features.
- **A hand-eye seed of one pose closes the other through the first view, in
  both modes and both hand-eye workflows** (a changed initialization for
  four seed combinations). `single_cam_handeye` and `rig_handeye` now run
  the same hand-eye stages, and `step_handeye_init_with_seed` follows one
  rule: a seeded pose is used as given; with one pose seeded the other is
  derived from it through the first view, without the closed-form solve;
  with neither seeded the closed-form solver gives both. Before, a seed of
  the target pose alone (`base_se3_target` eye-in-hand, `gripper_se3_target`
  eye-to-hand in a rig) and a seed of `cam_se3_base` alone (single camera,
  eye-to-hand) ran the closed-form solve and paired its estimate of the
  other pose with the seed, so the two did not describe the same chain and
  a robot motion too poor for the closed-form solve failed the step despite
  the seed. A seed of the hand-eye alone, of both poses or of neither gives
  the same result as before, as does every `run_calibration`. On synthetic
  captures (nine stations, 0.2 px noise, the seed 0.86° and 5.4 mm off) the
  derived pose starts further off than the closed-form estimate did (for
  example 1.12° and 17 mm instead of 0.28° and 5.9 mm for a single camera's
  hand-eye from a seeded `base_se3_target`), and the bundle adjustment ends
  at the same result: identical to the printed digits in three of the four
  combinations on both solver backends, and within 0.003 of its standard
  deviation (7 µm, 0.0003°) for a rig's eye-to-hand `rig_se3_base`.
- `single_cam_handeye::HandeyeOptimizeResult` and
  `rig_handeye::HandeyeOptimizeResult` are one type, as the two problems'
  hand-eye bundle adjustments are one stage. The rig's `handeye_init` log
  note names the hand-eye pose (`gripper_se3_rig |t|=…`) as the single
  camera's does, instead of `translation_norm=…`.
- The ring-grid detector is `ringgrid` 0.15.0. The detector version is part
  of the detection-cache key, so ring-grid caches are rebuilt on the next
  run.

### Added

- The optimization problem builder takes laser planes and the laser
  residual: `Problem::add_plane` (a laser plane, labelled `<name>.nx` …
  `<name>.d`), `fix_plane`, `Solution::plane`, and `Problem::add_laser`, the
  point-to-plane (metres) or line-distance (pixels) laser residual of a
  pixel through one pose or a rig chain (`cam_se3_rig · rig_se3_target`),
  with `LaserNoise::Estimated`. With them a rig without robot poses solves
  its shared per-capture board poses, its laser planes and, as chosen, its
  cameras and extrinsics in one problem, on both solver backends, with the
  covariance. The book's "A Rig Without a Robot" shows the recipe.
- Solve reports say why the solver stopped. `SolveReport` gains an optional
  `termination`, a `SolveTermination`: the stopping rule that ended the
  solve (`relative_step`, `min_error`, `min_abs_decrease`,
  `min_rel_decrease`), `no_accepted_step`, `max_iters` when the iteration
  budget ran out, or `all_parameters_fixed`; `SolveTermination::is_converged`
  is false only for `max_iters`. It reaches every estimate, `problem::Solution`
  and the bundle adjustment through their reports, and the step results that
  run a solve as `termination` (`per_cam_terminations` for the per-camera
  intrinsics stage of the rig workflows and the rig laser planes, whose
  `RigLaserlineEstimate` gains `per_cam_reports`); Python's step results and
  `BundleAdjustment` carry it as a string. A report saved without it reads
  back as `None`, unknown, and is written as before.

- Ring-grid targets on a rectangular lattice and plain ring-grid targets.
  The manifest's `ringgrid` target and `RinggridConfig` take an optional
  `lattice` (`"hex"`, the default, or `"rect"`) and an optional `coding`
  (`"coded"`, the default, or `{ plain = { origin_dots = true } }` for plain
  rings anchored by a triad of origin dots), in the manifest as
  `RinggridLatticeSpec` and `RinggridCodingSpec`, in the detector as
  `RinggridLattice` and `RinggridCoding`. `TargetSpec::ringgrid_rect` and
  `TargetSpec::ringgrid_plain` build them. A plain view is labelled in the
  board frame whenever it shows the origin dots, however small a part of a
  large board it covers, and yields no features otherwise; a plain board
  without origin dots is rejected before detection. Plain boards may leave out `marker_ring_width_m`, which
  they ignore. Photometric centres work on plain markers. Existing manifests,
  configs and their detection-cache entries are unchanged.
- A robust laser-plane fit. `LaserlinePlaneSolver::from_views_ransac` and
  `from_points_3d_ransac` fit the plane by seeded RANSAC over the same
  closed-form fit, with a metric inlier threshold, an iteration cap, a
  confidence, a minimum inlier count and fraction, an optional refit on the
  inliers and a seed; the estimate lists the inlier indices. A fitted plane
  can seed a laser workflow through its manual initialization.
- `RansacOptions::min_inlier_fraction` (with `with_min_inlier_fraction`, and
  `min_inlier_fraction` on the Python `RansacOptions`): the share of all the
  data, in `[0, 1]`, a model's inliers must reach to be accepted, alongside
  `min_inliers`. Every RANSAC-based estimator honours it; the default `0`
  keeps results unchanged.
- **An opt-in correction of the estimated robot error for corner noise
  correlated within views.** With `estimate_sigma`, each robot-pose
  correction carries the pose-like part of its view's corner noise. When the
  residuals are correlated within views (a significant view scatter), that
  part is larger than the independent-noise model says, and the estimate
  counts the excess as the robot's. The new `discount_view_scatter` option
  of the `refine` robot prior (off by default; it requires `estimate_sigma`)
  takes the excess out at the corner noise's own view scatter, as far as the
  corrections resolve it:
  - Where the remaining robot share exceeds two standard errors over the
    views, it is the estimate. On synthetic data with tile-correlated
    corner noise the estimate went from 2.4 and 6.1 times the simulated
    robot error (rotation, translation) to 0.95 and 1.19 times it, and the
    hand-eye translation error from 0.70 to 0.19 mm.
  - Where it does not, the estimate stays at the largest robot error the
    corrections cannot tell from none, never above the plain estimate.
  - Where the subtraction would claim more corner noise than the
    corrections hold (noise that scatters the distortion far more than the
    poses), nothing is taken out.

  The new `robot_refinement.unresolved` (`"rotation"`, `"translation"` or
  `"both"`, absent otherwise) names the parts of `robot_refinement.sigma`
  that are such upper bounds. The option is off by default because the
  scale it takes out is measured on the shared parameters, and how well it
  holds for the poses has been measured only on synthetic single-camera
  scenes; with it off, results are unchanged.

- **The regression suite gates a measurement.** The `opencv_stereo` entry
  also measures its held-out boards: its even views calibrate a stereo rig,
  the corners of each odd view are triangulated with the calibration's
  uncertainty, and the 2070 distances along board rows and columns, 1 to 7
  squares, are compared with the board's size. The reference result stores
  the mean and RMS error, the mean stated σ and the RMS of error over σ per
  held-out view and length, and the suite's check fails on any change (or,
  with a tolerance of `k` σ, on a mean length that moves by `k` of its σ).
  A suite entry asks for it with `measure_board = { square_size_m = ... }`.
  `opencv_fisheye_stereo` measures its held-out boards the same way, through
  the Kannala-Brandt model: 4896 lengths over 17 held-out views.

- **`init` offers the fisheye and distortion initializers.**
  `estimate_planar_pose_from_bearings` (a board's pose from pixel bearings),
  `estimate_extrinsics_from_cam_target_poses` (a rig's extrinsics from per-camera
  board poses, with `ExtrinsicPoses`),
  `estimate_equidistant_intrinsics` (with `EquidistantInitOptions` and
  `EquidistantIntrinsicsLinearInit`) initializes a Kannala-Brandt camera from
  planar views, and `estimate_distortion_from_homographies` (with
  `DistortionView` and `MetaHomography`) fits Brown-Conrady distortion for
  known intrinsics, so the book's chapters on them compile against the facade.
- **Every Rust block of the book compiles.** The book's chapters are doctests
  of the facade crate, so `cargo test --doc -p vision-calibration` fails on
  a block that no longer matches the API.
- Ring-grid targets take an optional `center_method` (`RinggridCenterMethod`
  in `RinggridConfig`, `RinggridCenterSpec` in the manifest's `ringgrid`
  target): `"ellipse"` (the default, unchanged) or `"photometric"`, a
  per-marker fit of the marker pattern under a direction-dependent blur, for
  blurred or low-contrast images. It costs about 2.5 times the detection
  time and keeps only the markers the fit refined. Existing manifests are
  unaffected.
- The `schemars` feature also derives `JsonSchema` on the detector configs
  (`detect::ChessboardConfig`, `CharucoConfig`, `PuzzleboardConfig`,
  `RinggridConfig`, `ChessCornersConfig` and their parts), like every other
  config type.

### Fixed

- A solve with every parameter fixed returns `Error::Cancelled` when its
  token is cancelled, like any other cancelled solve; it returned a
  solution on the tiny-solver backend. On the factrs backend such a solve
  now runs no iteration (`num_iters` 0), as on tiny-solver, instead of one
  that could not move anything; the solution is unchanged.
- The book, the READMEs and the API-reference link now match the code: the
  manifold retractions (a pose step is `T·exp(ξ)`, the unit-sphere step is
  its exponential map), the six residual families and their parameter-block
  names, the solver's stopping rules, the per-stage robust-loss defaults and
  the crate graph. The published API reference opens at
  `api/vision_calibration/`. The Python example for selecting the factrs
  backend keeps the workflow's iteration budget.
- `optimize_rig_handeye_laserline` returns an `Error::Numerical` naming the
  block when the solver's solution lacks one of the problem's parameter
  blocks; it used to panic.

- `calibrate_dataset` asks for a manifest's missing `pose_pairing`
  (`RunError::AskUser`) before it reads any image; it used to report the
  first unreadable image instead.

- `vcal run --report` writes its files all or none. A report that could not
  be written used to leave `calibration.json` and `quality.json` behind; the
  run now stops with the error and leaves the output directory as it was.
- `vcal run -c` reads a configuration file named `config.TOML` (any case of
  the extension) as TOML; it was read as JSON and failed.

- `rig_handeye::step_handeye_init` and `step_handeye_init_with_seed` that
  failed (the closed-form solve finding too little robot rotation, say) left
  the previous run's initialization in place, and `step_handeye_optimize`
  then started from it. A run now clears the initialization once it starts
  its work, as the single-camera step already did, so a failed run leaves
  none.

- A hand-eye session whose `handeye_mode` was changed after solving exported
  its result in the new mode: the export took the mode from the current
  config, which a config change does not clear. The export now reads the
  mode the hand-eye was solved in.
- `mvg::homography::decompose_homography` decomposes a homography of either
  sign. A homography with a negative determinant (`−H`, as a DLT that fixes
  `h33 = 1` returns when the true `h33` is negative) gave every candidate a
  rotation off by a half-turn about the plane normal. Its rank test is now
  relative to the largest singular value, and non-finite entries are a
  `Degenerate` error.
- `init::pnp::dlt` and `dlt_ransac` return a `Degenerate` error for coplanar
  (or collinear) world points instead of an arbitrary pose: a planar object
  leaves the 12-unknown DLT underdetermined. Use `epnp` for a planar object.
- The closed-form solvers of `mvg::solvers` and `init::pnp`, and
  `mvg::homography::decompose_essential`, return an `InvalidInput` error for a
  NaN or infinite coordinate. `fundamental_7point` and `p3p` used to hang
  on one, in an SVD or Schur iteration that never converges.
- `RansacOptions::validate` checks every field: `confidence` must be strictly
  between 0 and 1 and `max_iters` at least 1 (a confidence of 1 or NaN ended
  the search after the first model). A refit that leaves fewer than
  `min_inliers` inliers no longer replaces the sample's model.
- The measurement functions refuse a pixel outside the region where the
  camera model inverts (beyond where a strong barrel distortion folds over),
  instead of measuring along the undistortion's best-effort ray, which no
  pixel of the camera sees.
- A laser point seen head-on no longer reports a NaN incidence angle.

- The Daniilidis hand-eye initialization lost accuracy when robot motions
  between two views came within noise of a half turn (a 180° wrist flip):
  the two quaternions of such a motion could enter with opposite signs. With
  six such flips among 14 views it was off by up to 2.2° and 14 mm where the
  other methods stayed within 0.3°. Signs are now matched through the
  Tsai-Lenz rotation; motions away from 180° give the same result as before.

- `rig_laserline_device` stops with an error naming the camera when a
  camera's laser plane cannot be fitted in closed form (no laser pixels, or
  pixels that do not determine a plane). It used to start that camera's
  solve from a made-up plane 0.2 m in front of it.
- Robot poses are checked as they load: a quaternion whose norm is not 1
  (within 1e-3), a rotation matrix that is a reflection or not orthonormal
  (within 1e-3), and a `nan` or `inf` value are `pose_parse` errors. They
  used to be normalized, projected onto the nearest rotation, or accepted.
- A camera's `roi_xywh` must lie inside its images: a region that runs past
  them is a `RunError::RoiOutOfBounds` (`roi_out_of_bounds` in Python), where
  it used to be cropped short silently. `camera_image_sizes`, and so
  `vcal check`, now read the images of a camera with a region too.
- `calibrate_dataset` checks the config before reading any image, and the
  rig hand-eye and rig laser runs load the robot poses and the upstream
  calibration before detection, so an invalid config or an unreadable pose
  or upstream file fails the run first.
- An export with no target feature to average no longer reports a mean
  reprojection error of 0 (`rig_laserline_device`) or infinity (a tilted
  planar camera): the calibration fails with an error instead.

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

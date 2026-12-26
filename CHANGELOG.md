# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **A recipe for a laser rig on a covered target, in the book.** A new chapter
  calibrates a multi-camera laser rig on a robot against a display behind glass,
  from the capture to the checked laser planes: both manifests and
  configurations, a Python script with a laser-line extractor, the cover, the
  laser apexes and the scatter surface, how to tell the pattern's line from a
  reflection off the cover's top, what the planes' σ contains, and a table of
  the likely mistakes with their messages.
- **The comparison with OpenCV on the Performance page.** For each public
  regression-suite entry that both libraries calibrate from the same corners:
  every parameter both estimate, the difference, both stated standard
  deviations, the reprojection error where it is of the same model, and for
  synthetic scenes both errors against the truth. It is generated from the
  stored results, for which every OpenCV solver runs until it converges.
- **WebAssembly.** `vision-calibration` builds for and runs on
  `wasm32-unknown-unknown` with a JavaScript host (a browser, Node), with
  nothing to add to your manifest (the `fetch` feature does not build
  there). Every calibration workflow runs there with
  its covariance, and so do target detection from an image in memory,
  triangulation, object pose and bundle adjustment. The solver is factrs,
  which is the default backend on this target; a config that names
  `tiny_solver` is an error there, not a silent change of backend. What needs
  tiny-solver is an error too: a residual of your own, a calibration taken as
  a prior, a distance as a bundle's scale, `refine_homography` and the
  relative-pose estimates. Native builds keep their dependencies, default
  backend and results.
- **`@vitavision/calibration`, the library on npm.** `npm install
  @vitavision/calibration` calibrates a camera in a browser or Node:
  `calibratePlanarIntrinsics` returns the planar intrinsics export with its
  uncertainty, `defaultPlanarIntrinsicsConfig` the config to start from, and
  `exportCalibration` the camera as an OpenCV, ROS or Kalibr file. All take and
  return the library's JSON, with TypeScript types generated from its schemas.
  The package has no target detection, which makes it a quarter smaller: give
  it the corners of `@vitavision/calib-targets`, `@vitavision/ringgrid` or a
  detector of your own.
- **A calibration in the browser, in the book.** The page "Calibrating in the
  Browser" calibrates a synthetic camera on the reader's machine and shows each
  parameter with its σ. The module behind it (`crates/vision-calibration-wasm`,
  built from the repository with `wasm-pack`) also has `detectTarget`, which
  finds a target in grey pixels.

### Changed

- **Calibrating a rig is faster, with the same results.** The residual of a
  covered target evaluates its pose chain once per point instead of four
  times, which takes about 30 % off the hand-eye bundle adjustment of a rig on
  a covered target with refined robot poses. The cameras of a rig are
  initialized in parallel, and a tilted camera's further linear starts are
  computed only when the first one does not fit, which takes about a quarter
  off the per-camera refinement of a tilted rig. Every exported number is the
  same to the last bit.

### Fixed

- **An image of a few pixels no longer panics the detectors.** Detecting a
  chessboard, ChArUco board or PuzzleBoard in an image under 11 px on a side,
  or without pixels, now finds no target.
- **The documentation of a ring grid's `pitch_m` on a hexagonal lattice.** It
  was described as the distance between adjacent markers, which holds on a
  rectangular lattice only: on a hexagonal one adjacent markers are
  `√3 · pitch_m` apart. The library's behaviour has not changed; a manifest
  that states the measured marker distance as the `pitch_m` of a hexagonal
  board describes a board √3 times too large, and has to divide it by √3. The
  reference now also says what the radii of a coded marker measure (the centre
  lines of its strokes, not the edges of the ink), and the book shows how to
  fill `[target]` from a `ringgrid` target file.

## [1.6.2] - 2026-12-26

A fix for ring grids, by `ringgrid` 0.20.4. If your board has a code on every
ring, detect and calibrate again after the update; cached detections are
computed again. Results of other ring-grid calibrations move slightly. Other
targets are not affected.

### Fixed

- **No ring gets another ring's position on the board.** `ringgrid` 0.20.0,
  which the PyPI wheels and the Calibration Studio installers of 1.6.0 and
  1.6.1 contain, could do that on boards with a code on every ring. On
  rendered views of such boards it happened in 2 of 480 with detection through
  a lens model and in 1 of 960 with plain adaptive detection. With 0.20.4 it
  happens in none of them. `ringgrid` 0.19.3, in releases 1.2.0 to 1.5.0, has
  the fault too; how often it shows there is not measured.
- **Plain ring grids that are hard to detect are found again** in a Rust build
  that resolved `ringgrid` 0.20.1 to 0.20.3 (`cargo tree -i ringgrid` shows
  the version). These versions can lose a plain board that 0.20.0 finds. On
  real images, borderline boards are found again.

### Changed

- `ringgrid` 0.20.4 is the least version the library accepts. Its ring centres
  and the set of rings it finds differ from 0.20.0's, so ring-grid
  calibrations change slightly. Known loss: with detection through a lens
  model, 2 of 240 rendered views of a plain hexagonal board, both very
  blurred, give no result where 0.20.3 gave one
  (`ringgrid` issue
  [#181](https://github.com/VitalyVorobyev/ringgrid/issues/181)).

## [1.6.1] - 2026-12-25

A fix for the corners of a build of 1.4.0 to 1.6.0 that resolves
`chess-corners` 2.2 (published on 2026-12-22): a new project, one after
`cargo update`, or `cargo install vision-calibration-cli` without `--locked`.
`chess-corners` 2.1.1, which these releases were tested with, gives the
corners of 1.6.1. The PyPI wheels and the Calibration Studio installers of
these releases contain 2.1.1 and are not affected. If your build has 2.2
(`cargo tree -i chess-corners` shows it), detect and calibrate again after the
update; cached detections are computed again. It concerns PuzzleBoards, the
Radon strategy and the Radon locator: chessboard and ChArUco corners with the
default settings are the same with both versions.

### Fixed

- **PuzzleBoard corners are placed as documented with `chess-corners` 2.2.**
  The detector finds and places a PuzzleBoard's corners on a copy of the image
  upscaled 2×. Release 2.2 places them on the image itself, with a window
  twice as wide as stated. On rendered boards that moved half the corners by
  more than 0.04 px, and some by 0.7 px in noisy, blurred images. The library
  now makes the copy itself, so the corners do not depend on that choice.
- **The Radon strategy and the Radon locator place corners as documented**, by
  the fit to Radon's response peak, also with `chess-corners` 2.2, whose own
  Radon preset adds a saddle-point fit. Set `refiner = { saddle_point = {} }`
  under `strategy = "radon"` for that fit.

### Changed

- `chess-corners` 2.2.1 and `calib-targets` 0.18.2 are the least versions the
  library accepts.

## [1.6.0] - 2026-12-22

### Added

- **Calibrations as OpenCV, ROS and Kalibr files.** `vcal export <run>
  --format opencv|ros|kalibr -o <dir>` writes a calibration's cameras as
  `cv::FileStorage` YAML (with `R` and `T` between the cameras of a rig),
  ROS `camera_info` or Kalibr's `camchain.yaml`. The file's camera is exactly
  the calibration's: a coefficient the format has no place for is an error
  that names it, and what else the format does not hold (the uncertainty, a
  hand-eye, a laser plane, a rig's poses in ROS files) is listed. In Rust
  `interchange::export_calibration` and `export_run`, in Python the same
  functions of `vision_calibration.interchange`.
- **A calibration started from another tool's.** `vcal seed from-files
  <file>... --format opencv|ros|kalibr -o <seed>` reads such files as a
  device seed (`interchange::import_seed`, also in Python). What a file
  leaves open, such as the unit of a stereo translation, is an option, never
  a guess.
- **Figures in the documentation.** The READMEs and the book show the
  calibration pipeline, the coordinate frames of a hand-eye, rig and
  laser-plane calibration with the names the results use, and Calibration
  Studio on OpenCV's stereo sample.
- **A contributing guide, issue templates and a citation file**
  (`CONTRIBUTING.md`, `CITATION.cff`).
- **A book chapter on calibrating with an e-ink reader as the target**,
  for ordinary cameras and tilted-sensor laser triangulation sensors: how
  to draw the pattern, which detector and model settings answer which
  effect (display pixels, the front glass, defocus, a tilted sensor, a
  laser line on the screen), how to judge the result, and what remains
  unmodelled.

- **The corrected robot poses in hand-eye results.** A hand-eye
  calibration that refines robot poses (single-camera hand-eye, rig
  hand-eye and rig hand-eye laserline) now reports each view's corrected
  pose, `robot_refinement.corrected_base_se3_gripper` (the measured
  `base_se3_gripper · exp(δ)`, the pose the solved hand-eye chain goes
  through), beside the per-view corrections `deltas`. It is an optional
  field: exports written before it still read, with the field absent, and
  the export schema versions are unchanged. In Python,
  `RobotRefinement.corrected_base_se3_gripper` is a list of `Pose`.

### Changed

- **Ring-grid detector.** `ringgrid` 0.20. On synthetic renders the features
  of coded ring grids and of plain ones on square lattices are unchanged. A
  plain (uncoded) ring grid on a non-square rectangular lattice, seen
  frontally and axis-aligned, is now labelled where it could be refused
  before, so such views keep more markers (on a synthetic 6 × 7 plain board,
  all 42 markers instead of 35 with markers about 24 px across, and instead
  of none at about 140 px). On real, tilted views of coded ring grids the set
  of detected markers can differ slightly: over six tilted-sensor cameras,
  the number of features of a camera changes by at most 0.6 % and its mean
  reprojection error by at most 0.0003 px. A distortion-aware calibration of
  a synthetic render moves by less than 0.0001 px in focal length. Configs,
  manifests, exports and detection details keep their JSON; the detection
  cache is rebuilt on the next run.
- **Grid labelling.** `projective-grid` 0.15.1 (lock file only): its
  `GridDimensions` bound on a square lattice accepts a labelling in either
  axis order, where sub-pixel noise could make it refuse a correct
  non-square one. Of the detectors here only `ringgrid` sets that bound,
  and `ringgrid` 0.20 already retried with the axes swapped, so a ring
  grid gets the same labels in one call instead of two.
- **`serde` 1.0.230** (lock file only), replacing 1.0.229, which is
  yanked.
- **The README** starts with the live demo and with quick starts for the
  command line, Python and Rust, each with its output or ready to run, and
  compares the library with OpenCV.

### Fixed

- **The first Python example on the PyPI page** raised a `ValueError`: its
  three identical fronto-parallel views do not determine the intrinsics. It
  now calibrates 16 synthetic views, and the Python tests run the examples of
  both READMEs.
- **The facade's README** lists `anyhow`, which its quick start uses, in the
  dependencies.
- **The book** gives the paths of the functions it compares with OpenCV's as
  they are in the `vision_calibration` crate, the sign of the laser plane's
  offset (`n·p + d = 0`), and the direction of the hand-eye and rig poses as
  the results have them, and shows the current output of `vcal run` on the
  OpenCV samples.

## [1.5.0] - 2026-12-17

A laser line on a target behind clear glass, and a covered target in the
single-camera hand-eye calibration. Everything here is opt-in: a config
without the new settings gives the same results, exports and files as
1.4.0, and nothing is deprecated or removed.

### Added

- **A laser line that scatters on the pattern under a cover**
  (`laser_scatter = "pattern"`, `LaserScatter::Pattern`), beside
  `cover_top`.
  - **Who needs it.** Anyone calibrating a laser-triangulation device on a
    target behind a clear cover: a pattern on a display or an e-reader, or
    a print under a clear plate. The laser's sheet refracts entering the
    cover, scatters on the pattern, and the cameras see the line through
    the cover. `cover_top` remains right for a matte or anti-glare top,
    which scatters the line before it enters.
  - **What the choice is worth.** On a synthetic three-camera rig with a
    1.5 mm cover, a line on the pattern fitted as `cover_top` puts every
    laser plane 0.20 mm short of the light, seen from the camera, and
    fitted with no cover 0.17 to 0.21 mm beyond it; with `pattern` the
    planes are recovered to under 0.02 µm. On a six-camera capture of a
    display the planes move by the same amounts (0.23 to 0.24 mm, and 0.15
    to 0.17 mm the other way), and the mean laser residual on light areas
    of the pattern falls from 0.27 px without a cover to 0.14 px as
    `cover_top` and 0.12 px as `pattern`. Nothing in a fit shows a wrong
    choice, so it is declared, not tried: the book says how to tell the
    surfaces apart from the laser images.
  - **New settings.** The pattern model traces each laser ray from the
    apex of its fan (the laser's exit window), so the laser workflows take
    the apexes, in each camera's frame, in metres:

    | Workflow | Setting | Default |
    |---|---|---|
    | laserline device | `laser_apex` (`LaserlineDeviceConfig::laser_apex`) | none |
    | rig laserline device | `laser_apexes_cam`, one per camera (`RigLaserlineDeviceConfig::laser_apexes_cam`) | empty |
    | joint rig hand-eye laser | `laserline.laser_apexes_cam` | empty |

    They are required with `pattern` and have no default (a run without
    them is refused before any work); with `cover_top` or no cover they
    are checked and not used. A value from the mechanical design is
    enough: apexes 5 mm off at 0.2 m move a plane by 1 to 2 µm.
  - **Where it applies.** The three laser workflows, either laser residual,
    both solvers; an estimated thickness is informed by the laser lines as
    with `cover_top`, and its standard deviation and the planes' match
    their scatter over noise redraws. The optimizer's parameters carry the
    apexes as `LaserlineParams::laser_apex` and
    `RigHandeyeLaserlineParams::laser_apexes_cam`.
  - **Python.** `TargetCoverSpec.stated(…, laser_scatter="pattern")`;
    `LaserlineDeviceConfig.laser_apex` and
    `RigLaserlineDeviceConfig.laser_apexes_cam`.
- **A cover in the single-camera hand-eye calibration.**
  `SingleCamHandeyeConfig` gains the `target` group with a stated cover
  thickness (default: none), applied in the intrinsics stage and the
  hand-eye bundle adjustment; the export carries `target_cover`, and a
  manifest accepts `target_cover` on the `single_cam_handeye` topology.
  One camera cannot estimate the thickness, so that is an error, as is a
  blur shift there. With the robot poses tying the views together the
  cover is not absorbed by the target poses: on a synthetic camera with
  exact robot poses, leaving a 1.5 mm cover out puts the target 0.67 mm
  off along its normal and raises the reprojection error from 0.126 to
  0.164 px. Python: `SingleCamHandeyeConfig.target`,
  `SingleCamHandeyeExport.target_cover`.
- **Book.** *A Target Behind Glass* now covers the whole of it: which
  workflow takes which cover setting, the config, manifest and `vcal run
  -c` forms, the pattern model, what the apex is and how to get it, how to
  tell where a laser line scatters, why one cover with a stated index
  describes a display's stack of layers (the fitted thickness is the total
  solid thickness; an air gap changes neither the corners nor a line on
  the pattern), what a cover is worth on real captures (the reprojection
  error of held-out views fell by 28 and 30 % on a six-camera rig), and
  what is not modelled (the weak second return from the top face, the
  halo around the line, a line partly on each surface). The workflow,
  manifest, capture and command-line chapters point to it.

### Compatibility

- **Results.** No default changes. A calibration whose config and manifest
  do not use `pattern`, the apexes or the single-camera hand-eye cover
  gives the results of 1.4.0.
- **Files.** Configs, manifests, sessions and exports written by 1.4.0
  load unchanged. The JSON schemas grow by optional fields and one enum
  value (`laser_scatter: "pattern"`); no schema version moves. A config or
  manifest that uses a new setting is refused by 1.4.0 and earlier, which
  do not know it.
- **Migration.** None is required. If you calibrate lasers on a clear
  cover and declared `cover_top` because it was the only choice, or
  declared no cover, your laser planes carry the bias above: switch to
  `pattern`, add the apexes and calibrate again.
- **Rust API.** Additive. `LaserScatter` is `#[non_exhaustive]`, so a
  `match` on it already has a wildcard arm.

## Older releases

Earlier releases are archived verbatim in the [repository](https://github.com/VitalyVorobyev/calibration-rs/tree/main/docs/changelog), one file per version:

- [`1.4.0`](https://github.com/VitalyVorobyev/calibration-rs/blob/main/docs/changelog/1.4.0.md) - 2026-12-14
- [`1.3.0`](https://github.com/VitalyVorobyev/calibration-rs/blob/main/docs/changelog/1.3.0.md) - 2026-12-13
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

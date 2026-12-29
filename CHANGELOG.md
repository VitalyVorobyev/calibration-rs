# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **ChArUco boards with small squares are found.** `upscale_2x = true` in a
  manifest's `[detector.chess_corners]` section (`ChessCornersConfig::upscale_2x`
  of the detector) finds a ChArUco board's corners on a copy of the image
  upscaled 2×. Use it when the squares are about 35 px or smaller: there the
  detector can lose a part of the board or all of it on a sharp image. On
  larger or softer squares it can lose corners instead. Corner positions stay in
  pixels of the image as given. It is an error for a
  chessboard, a PuzzleBoard (whose detector always does this), the Radon strategy
  and together with a corner covariance. Off by default, and then detections,
  cache keys and files are unchanged.
- **Laser points can be corrected for the pattern under the line.** Where the
  target's brightness changes across a laser line, the line's measured centre is
  pulled toward the brighter side. With `line_sigma_px`, the line's measured
  width, in a manifest's `[laser]` section, the runner takes this shift back,
  from the target image of the same view. On nine captures of a six-laser rig,
  judged across captures, the gap between neighbouring lines fell from 30 to
  24 µm RMS. It works in all three laser workflows, with any extractor; cached
  extractions stay valid. Every laser image then needs a target image of the same
  view and size. `dataset_runner::correct_pattern_shift` (Python
  `dataset_runner.correct_pattern_shift`) does the same for points measured
  later. There is no default width: absent, nothing changes.
- **Laser points past the target's edge can be left out.** With
  `target_margin_m` in a manifest's `[laser]` section, the runner drops laser
  points farther than this outside the pattern, such as those on the raised
  frame of a display. It places them by the features of the same image, so it
  needs no calibration and works in all three laser workflows, with any
  extractor; cached extractions stay valid. Absent, nothing changes.
- **Laser lines that cross check each other.** In a rig with several cameras
  and line lasers, two camera-laser pairs measure the same point where their
  lines cross, and the distance between the lines is an error no residual shows.
  `analysis::laser_snap` (Python `laser_snap`) measures a view of a rig
  laserline or joint rig hand-eye laserline calibration, cover included: every
  line's points, their heights against the target, and the distance at each
  crossing with its σ. `laser_crossings` does the last part for the points of
  any object, flat or curved. `assess` can judge it: set
  `laser_crossing_warn_m` or `laser_crossing_fail_m` in the quality thresholds.
  By default there is no such check, and reports are unchanged. The check cannot
  see an error that all lasers share, such as a wrong scale. Crossings seen near
  the laser's mirror reflection are reported but not judged
  (`min_mirror_angle_deg`).
- **Check whether a rig calibration still holds.** `analysis::check_snap`
  (Python `check_snap`) takes the result of any rig workflow and one new image's
  target features per camera, at any pose. It fits one pose of the target to all
  cameras with the calibration held, and says for each camera how far its own
  pose of the target is from it, in metres: along the target's normal and in its
  plane, with σ, or why it cannot be said. With laser pixels it also measures the
  laser lines and their crossings. Bad detections are left out and counted; a
  camera that has moved is not mistaken for them. The book gives a procedure for
  sensors with and without lasers, with an example of limits. The check cannot
  see an error that moves every camera alike, nor the hand-eye.
- **The exports of the two rig laser workflows state the lasers' apexes**
  (`laser_apexes_cam`), as the configuration gave them; the field is absent
  without them. A result of an earlier version on a covered target may need a
  new calibration before `laser_snap` can read it.
- **The shape of a laser's sheet beyond its bend, as an option.**
  `optimize.estimate_shape = true` beside `estimate_bend`, in the rig laserline
  device and laserline device workflows, estimates four more numbers per laser:
  a smooth correction over the fan the laser lines covered, held constant beyond
  it. On seven captures of two sensors with six lasers each, on views left out of
  the fit, the heights along the lines fell from 95–120 µm to 85–108 µm, and the
  distance between two lasers' lines where they cross from 60–74 µm to 44–57 µm
  (root mean square, without the fewer than one point in 200 that lay more than
  0.7 mm off the target). It corrects a camera together with its laser: use it only
  with the camera, lens and line extraction it was calibrated with. The book says
  when to use it and how to check that it helps. The bend then carries its
  `LaserShape`, which `mvg::laser::triangulate_laser`, `LaserPlane::intersect` and
  `LaserPlane::point_distance` follow, and its uncertainty; a comparison of runs
  states how far apart two shapes are. Off by default, and then every result
  and file is unchanged. Lines that do not determine a shape are an error
  (`Error::ShapeUndetermined` of the optimization crate). The joint rig hand-eye
  laserline workflow refuses the option. An older version reads such a result as a
  plane with a bend, and rejects a config or a session that has the option on
  (unknown field `estimate_shape`).
- **Calibration Studio makes the laser project of a rig hand-eye run.**
  **Calibrate lasers…** in a run's menu drafts the second stage: the run's own
  target, cameras, robot poses and exclusions, its export as the upstream
  calibration, and the laser images found by the names and folders of the
  target images, with how many match. You add the lasers' apexes, typed or
  pasted as a table, and nothing is written until you create the project.
  Slightly curved laser lines are fitted with one bend per laser, and with
  the shape of its sheet beyond the bend; you can turn off either.
  Its runs are judged by how far apart two laser lines are where they cross:
  over 0.1 mm is a warning, over 0.2 mm a failure. Both limits can be changed
  in the project.
  The new project takes over the target detections of the run it builds on, so
  they are not made again.
- **Calibration Studio shows what a rig's lasers measure in 3D.** In the Scene
  tab of a run that calibrates a rig's lasers, **Laser points** draws every
  laser line of the selected view, coloured by its height error or by camera,
  with a marker at each crossing and a table of how far apart the lines are
  there, with a verdict against the run's limits. The height errors can be
  drawn 10 or 50 times as large, since one of 50 µm cannot be seen at true
  scale. **Open snap…** measures any object the same way, from one laser image
  per camera. The laser-crossing check in the Quality tab links to the views it
  names.

### Changed

- **Calibration Studio finds laser lines with a new line finder**, made for a
  line on a flat target. It follows one smooth line across the image, measures
  the image's noise instead of using fixed thresholds, and leaves out what is
  not on the target's plane, such as the frame around a display, and glare.
  Where a second line runs beside the true one, as the reflection at the top
  of a cover does, it separates the two when they are at least about 1.6
  pixels apart. On a rig without a cover the height error on views left out
  of the fit is unchanged and the scatter along a line falls from 49 to
  35 µm. Laser lines are found again on a project's next run. The manifest's
  `laser.sigma`, `laser.pos_thresh` and `laser.neg_thresh` no longer change
  what the app finds, and its form does not show them; an extractor of your
  own still receives them.

### Fixed

- **Calibration Studio shows the cover a dataset states** in the parameters
  of a run. The switch there read as if there were none, although the run used
  it.

## [1.8.0] - 2026-12-27

Calibration is several times faster on the default backend, and a laser's
sheet may be bent. Nothing is deprecated or removed; every new option is off
by default.

### Added

- **The bend of a laser's sheet, as an option.** A line laser may project a
  slightly curved sheet instead of a plane, and its line on a flat target is
  then an arc. `optimize.estimate_bend = true` in the rig laserline device and
  laserline device workflows estimates one more number per laser, with its
  uncertainty, given the laser's apex. On five captures of one sensor with
  six lasers, the height error on views left out of the fit fell from
  113–153 µm to 54–73 µm (root mean square of means over 60 image columns).
  The laser plane then carries its `bend`: `mvg::laser::triangulate_laser` and
  the new `LaserPlane::intersect` measure on the bent sheet, in Python
  `LaserPlane.intersect` and `LaserPlane.point_distance` too. Off by default, and
  then every result and file is unchanged. The book says when to use it and how to
  check that it helps. Lines that do not determine a bend, their fan too
  narrow, are an error (`Error::BendUndetermined` of the optimization crate).
  The joint rig hand-eye laserline workflow refuses the option for now. An
  older version reads a result with bends as planes alone, and rejects a config or
  a session that has the option on (unknown field `estimate_bend`).
- **The book says what to do with laser lines that lie partly on another
  surface**, such as glare on a display's cover: an arctan `laser_loss` together
  with the bend.
- **The README compares the speed with Ceres Solver**, on five bundle
  adjustments with one to six cameras: 0.65 to 1.56 times Ceres' time.
  `calib-bench ceres` in the repository repeats it.

### Changed

- **Non-linear solves are several times faster on the default backend.** In
  an application built with Cargo's default `release` profile, a complete
  calibration of six tilted cameras behind a display cover, laser planes
  included, takes 0.9 s instead of 7.8 s on 12 threads, and 3.3 s instead of 43 s
  on one.
  - The points one camera sees in one view share their camera and their pose
    chain, which are now evaluated once for all of them.
  - A long pose chain is differentiated by the one pose it composes instead
    of by every pose in it.
  - The inverses that take an iteration, of a lens distortion and of the
    refraction in a cover, iterate on plain numbers; one more step gives
    their derivatives.
  - An application needs no `codegen-units = 1` any more: with the default
    profile the compiler left the arithmetic of the derivatives out of line,
    which alone cost up to 2.4 times. The crates take longer to compile. The
    setting still helps the factrs backend, as the book says.

  Results change by rounding only: on five captures and the regression suite
  no estimated parameter moved by more than a billionth of its σ.
- **`tiny-solver` is no longer a dependency.** The default solver backend is
  the library's own code. It keeps its name, `tiny_solver`
  (`SolverBackend::TinySolver`), and its conventions; the library's tests
  compare it with the crate. A native build compiles nine crates fewer,
  `rand` 0.8 and 0.9 among them.
- **A rig's cameras are refined in parallel in the per-camera intrinsics
  step**, which no longer computes covariances it does not report (six tilted
  cameras, 12 cores: 0.36 to 0.14 s). The results, the error returned and the
  order of the progress reports are the same.

### Fixed

- **A residual of your own that has no derivative in a block held fixed
  solves** on the default backend. The derivative is not needed, and asking
  for it made the solve fail with "not differentiable".
- **Cancelling a rig calibration while it estimates the blur shift** returns
  the cancelled error, not a numerical one.

## [1.7.0] - 2026-12-26

The library runs in the browser and is on npm as `@vitavision/calibration`,
and calibrating a rig is faster. Nothing is deprecated or removed.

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

## Older releases

Earlier releases are archived verbatim in the [repository](https://github.com/VitalyVorobyev/calibration-rs/tree/main/docs/changelog), one file per version:

- [`1.6.2`](https://github.com/VitalyVorobyev/calibration-rs/blob/main/docs/changelog/1.6.2.md) - 2026-12-26
- [`1.6.1`](https://github.com/VitalyVorobyev/calibration-rs/blob/main/docs/changelog/1.6.1.md) - 2026-12-25
- [`1.6.0`](https://github.com/VitalyVorobyev/calibration-rs/blob/main/docs/changelog/1.6.0.md) - 2026-12-22
- [`1.5.0`](https://github.com/VitalyVorobyev/calibration-rs/blob/main/docs/changelog/1.5.0.md) - 2026-12-17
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

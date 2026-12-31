# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **The library's own solver backend runs in WebAssembly.** `tiny_solver`,
  the default natively, was an error there. factrs stays the default in
  WebAssembly, and `tiny_solver` runs when it is named.
  - A config saved by a native build runs unchanged.
  - A residual of your own, or a calibration as a prior (`Use::Prior`) in a
    problem of your own, solves with `SolveOptions::backend` set to
    `SolverBackend::TinySolver`.
  - `refine_homography`, the relative-pose estimates, and a bundle adjustment
    with `Scale::Distance` or `Use::Prior` work without a setting.
- **Which parameters scatter across views.** A result's covariance is scaled
  by one factor, `view_scatter`, for every parameter. The new
  `view_scatter_groups` reports the scatter of each group: the cameras, the
  rig's extrinsics, the hand-eye with the target pose, and the laser planes
  (`GroupScatter`, `ParameterGroup`; Python `GroupScatter`). `total` is the
  group's own scatter, and `added` the part that does not follow from the
  groups before it. On the public three-camera `ds8` rig the totals are 48,
  91 and 7.5 against a single factor of 53, so the hand-eye's stated σ is
  on average about 2.7 times too large there. The covariance itself is
  unchanged. The field is optional in the JSON, and absent when a result has
  one group.

### Changed

- The crates no longer build the AVIF encoder of the `image` crate, which
  nothing here used, and with it no longer build `rav1e` or `rand` 0.9. The
  image formats that can be read are the same.

### Deprecated

- **The Radon corner options**: `strategy = "radon"` and
  `refiner = { radon_locator = {} }` in `[detector.chess_corners]`, with
  `CornerStrategySpec::Radon`, `CornerRefinerSpec::RadonLocator`,
  `CornerStrategy::Radon` and `CornerRefiner::RadonLocator` in Rust. They work
  as before, with the same cached detections, and are removed in the next
  major release, because the corner detector underneath removes its Radon
  detector. Use instead:
  - for a chessboard or a PuzzleBoard, the default: ChESS with the saddle
    point;
  - for a ChArUco board, `refiner = { saddle_point = {} }`, and
    `upscale_2x = true` when its squares are about 35 px or smaller.

  One case has no equal replacement: on plain ChArUco boards with squares of
  about 10 to 16 px in slightly blurred images, Radon finds more corners.
  There, take images with more pixels per square or with better focus.

### Fixed

- **Cached detections follow the image decoder.** Another version of the JPEG
  decoder can return pixels that differ by a grey level, which moves the
  features found in them by up to about 0.015 px, and a build with another
  decoder still used the detections cached before. The cache key of a JPEG,
  WebP or TIFF image, from `CacheKey::for_detection` or
  `CacheKey::from_inputs`, now covers how the running build decodes such
  images, so they are detected again once. Keys of other formats do not change.
- The book's figures for `view_scatter` on the public data sets were out of
  date.

## [1.9.0] - 2026-12-30

Rigs with several cameras and line lasers can be checked: where two laser lines
cross, the distance between them shows an error no residual shows. A new check
tells from a few fresh snaps whether any rig calibration still holds, with or
without lasers. Nothing is deprecated or removed.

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
  from the target image of the same view. It works in all three laser workflows,
  with any extractor; cached extractions stay valid. Every laser image then needs
  a target image of the same view and size. `dataset_runner::correct_pattern_shift` (Python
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
  sensors with and without lasers, and a way to find and test its limits. The
  check cannot see an error that moves every camera alike, nor the hand-eye.
- **The exports of the two rig laser workflows state the lasers' apexes**
  (`laser_apexes_cam`), as the configuration gave them; the field is absent
  without them. A result of an earlier version on a covered target may need a
  new calibration before `laser_snap` can read it.
- **The shape of a laser's sheet beyond its bend, as an option.**
  `optimize.estimate_shape = true` beside `estimate_bend`, in the rig laserline
  device and laserline device workflows, estimates four more numbers per laser:
  a smooth correction over the fan the laser lines covered, held constant beyond
  it. It corrects a camera together with its laser: use it only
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
  of a cover does, it separates the two when they are far enough apart. Laser lines are found again on a project's next run. The manifest's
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
  uncertainty, given the laser's apex.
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
  an application built with Cargo's default `release` profile, the complete
  calibration of a large laser rig takes a fraction of the time.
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

  Results change by rounding only: on real captures and the regression suite
  no estimated parameter moved by more than a billionth of its σ.
- **`tiny-solver` is no longer a dependency.** The default solver backend is
  the library's own code. It keeps its name, `tiny_solver`
  (`SolverBackend::TinySolver`), and its conventions; the library's tests
  compare it with the crate. A native build compiles nine crates fewer,
  `rand` 0.8 and 0.9 among them.
- **A rig's cameras are refined in parallel in the per-camera intrinsics
  step**, which no longer computes covariances it does not report. The results, the error returned and the
  order of the progress reports are the same.

### Fixed

- **A residual of your own that has no derivative in a block held fixed
  solves** on the default backend. The derivative is not needed, and asking
  for it made the solve fail with "not differentiable".
- **Cancelling a rig calibration while it estimates the blur shift** returns
  the cancelled error, not a numerical one.

## Older releases

Earlier releases are archived verbatim in the [repository](https://github.com/VitalyVorobyev/calibration-rs/tree/main/docs/changelog), one file per version:

- [`1.7.0`](https://github.com/VitalyVorobyev/calibration-rs/blob/main/docs/changelog/1.7.0.md) - 2026-12-26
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

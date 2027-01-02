# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

What to change, with every removed name: the book's
[Moving from 1.x to 2.0](book/src/migrating_to_2_0.md).

### Breaking

- **The corner settings deprecated since 1.10 are gone**:
  `strategy`, `covariance`, `refiner = { radon_locator = … }` and the saddle
  point's `max_offset`, `det_margin` and `min_abs_det` under
  `[detector.chess_corners]`, with their Rust types. A manifest, project or
  `detect_target` call that still sets one fails with an error that names the
  key and says what to write instead. The covariances of observations
  (`cov_px`) and the ring grid's `covariance` stay.
- A project run that was made with one of these keys is listed with that
  message instead of its summary. Delete the key from its `run.json` to get it
  back. Its `export.json` still reads and can be imported again.
- **One solver, and no setting to choose it**: `solver.backend`, the types
  `SolverBackend` in Rust and Python and `SolveOptions::backend` are gone.
  Results of the library, the Python package and `vcal` do not change. Files
  that name `"tiny_solver"` or `"factrs"` still open, and the key is ignored.
- **ChArUco corners are placed by the saddle point** when `refiner` is left
  out, as on chessboards and PuzzleBoards. On rendered boards the RMS corner
  error falls at every size and blur, for example from 0.135 to 0.068 px (32 px
  squares, markers of 0.75 of the square, blur 1 px). The old default is
  `refiner = { center_of_mass = {} }`. With `upscale_2x` the default stays the
  centre of mass, because on small squares the saddle point's patch can reach
  the markers.
- **A held `k1` or `k2` keeps the value you give, and is zero without one**:
  `intrinsics_init.hold_fixed_k1_k2` is `true` by default, also for a saved
  config without the key. Before, a term held in `camera.fix.distortion`
  without a distortion seed stayed at a linear estimate that could be far off.
  For a lens that has the distortion the error can grow: give the value, or
  leave the term free. Calibrations that hold neither term do not change. `false` brings the old
  behaviour back.
- `RunError::CovarianceUnsupported`, `PointRejection::Unlocated`, and
  `CornerQuality::noise_sigma` and `median_sigma_px` of the detection detail.

### Changed

- **The corner detectors are `chess-corners` 3.0 and `calib-targets` 0.20.**
  Cached detections are computed again once. The corners of chessboards are the
  same as in 1.10.1. So are those of ChArUco boards without `upscale_2x` for
  the same `refiner`, except that a strongly tilted view can gain or lose a few.
- **A PuzzleBoard's corners, and a ChArUco board's with `upscale_2x`, are
  fitted on the image as given**, no longer on the image at twice its size.
  Positions move by a few hundredths of a pixel. On sharp images with small
  squares the error grows: on rendered boards from 0.021 to 0.075 px for
  ChArUco squares of 15 px with markers of 0.75 of the square, and from 0.101 to
  0.120 px for PuzzleBoard squares of 8 px. There set
  `refiner = { saddle_point = { radius = 1 } }` (0.015 and 0.020 px): on a
  PuzzleBoard below about 10 px, on a ChArUco board where the white gap between
  a corner and the nearest marker is below about 3 px. Positions
  with `refiner = { center_of_mass = {} }` do not change.
  With the saddle point, corners 4 to 5 px from the image border are now found,
  and a single corner whose fit is rejected, which stays at its centre of mass,
  can be clearly less accurate than before.
- Where the search runs at twice the size, corners closer than 3 px are merged
  into one (before, 1.5 px). ChArUco views with squares up to about 24 px can
  lose the board; on rendered boards more views gained it than lost it.
- The replacement of Radon for ChArUco boards finds sharp boards that Radon
  missed and loses some with squares below about 25 px; the migration chapter
  of the book has the numbers.

- **The JavaScript package solves with the same engine as the library.** Results
  move within the solver's tolerance, by at most 0.005σ on 54 synthetic planar
  calibrations, outliers included. The WebAssembly module shrinks from 6.1 to
  1.1 MB (1.6 to 0.43 MB compressed).

### Added

- `ManifestError::RemovedKey`: the manifest sets a removed key, with what to
  write instead.
- The log of the initialization names a held `k1` or `k2` that is zero because no
  seed gives its value.

### Fixed

- A `refiner` table with two entries is an error. Before, the second was
  ignored, also when its name was unknown.
- Comparing with a run whose `run.json` cannot be read gives the reason. So
  does the list for a run of the app's earlier format whose `manifest.json`
  cannot be read; before, the run lost its camera names without a word.

## [1.10.1] - 2027-01-02

A fix for ChArUco boards: until now the detector could give corners wrong ids,
without any sign of it. If you calibrate with ChArUco boards, update, and detect
and calibrate again where the squares are smaller than about 30 px in the image.
Chessboards, PuzzleBoards and ring grids are not affected, and the API is
unchanged.

### Fixed

- **ChArUco corners no longer get wrong ids from a chance match.** When the
  detector saw only a small piece of the board, with one to three readable
  markers, it could place that piece anywhere on the board, and its corners were
  then matched to the wrong board points. In the tests of `calib-targets` on
  rendered boards with squares of 8 to 28 px this happened in 0.9 % of the
  detections, and in 6 % of those with squares below 12 px. Such a piece is now
  refused unless its markers rule out a chance match.
  - **Results on ChArUco images can change.** Views with small squares often
    have more corners, because each bit of a marker is now read over its whole
    printed area. A few views that show only a small piece of the board are no
    longer found, and a piece with a single 4×4 marker never is.
  - **What to repeat.** Cached detections are computed again, because the cache
    key names the version. Corners that you have saved, and calibrations made
    from them, stay as they are: repeat those with small squares, and those in
    which a few views had a much larger error than the rest.
  - The fix is in `calib-targets` 0.19.2, which is now the least version the
    library accepts. The wheel, the `vcal` program and the Calibration Studio
    installers contain it. A Rust build of 1.10.0 can have it too, after
    `cargo update` (`cargo tree -i calib-targets` shows it).

## [1.10.0] - 2027-01-01

A result now says which group of parameters scatters across views, and the
library's own solver runs in WebAssembly. Corner settings that the next major
release removes are deprecated; they still work, and results stay the same up
to rounding. Detections cached by an earlier version are computed again once.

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
- **The corner detectors are `chess-corners` 2.4.0 and `calib-targets`
  0.19.1.** The same corners are found, with the same ids and positions; only
  a ChArUco corner that is searched for again near its predicted place can
  differ, in the last digit of its single-precision position. The key of a
  cached detection names the versions of this library and its detectors, so
  cached detections are computed again once. `calib-targets` 0.19 places corners
  differently by default; this library does not follow, and a ChArUco board's
  corners stay at ChESS's centre of mass.

### Deprecated

- **The Radon corner options**: `strategy = "radon"` and
  `refiner = { radon_locator = {} }` in `[detector.chess_corners]`, with
  `CornerStrategySpec::Radon`, `CornerRefinerSpec::RadonLocator`,
  `CornerStrategy::Radon` and `CornerRefiner::RadonLocator` in Rust. They work
  as before, and are removed in the next major release, because the corner
  detector underneath removes its Radon detector. Use instead:
  - for a chessboard or a PuzzleBoard, the default: ChESS with the saddle
    point;
  - for a ChArUco board, `refiner = { saddle_point = {} }`, and
    `upscale_2x = true` when its squares are about 35 px or smaller.

  One case has no equal replacement: on plain ChArUco boards with squares of
  about 10 to 16 px in slightly blurred images, Radon finds more corners.
  There, take images with more pixels per square or with better focus.
- **Three settings of the saddle point**: `max_offset`, `det_margin` and
  `min_abs_det` in `refiner = { saddle_point = {} }`, with their `DEFAULT_*`
  constants and `MAX_OFFSET_RANGE` in Rust. Leave them out: the next major
  release makes each a constant with the value of its default (1.5 px, 0.001
  and 0.0001). `radius` stays.
- **The corner covariance**: `covariance` in `[detector.chess_corners]`, with
  `CornerCovarianceSpec`, `ImageNoiseSpec`, `CornerCovariance` and `ImageNoise`
  in Rust. The corner detector underneath removes it, because on real images
  it does not tell accurate corners from inaccurate ones. Leave it out: every
  corner then counts alike, and the calibration estimates the noise from its
  residuals. Not deprecated: the covariances that observations carry
  (`cov_px`, `Feature::cov_px`), and a ring grid's centre covariance.

### Fixed

- **Cached detections follow the image decoder.** Another version of the JPEG
  decoder can return pixels that differ by a grey level, which moves the
  features found in them by up to about 0.015 px, and a build with another
  decoder still used the detections cached before. The cache key of a JPEG,
  WebP or TIFF image, from `CacheKey::for_detection` or
  `CacheKey::from_inputs`, now covers how the running build decodes such
  images, so they are detected again once.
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

## Older releases

Earlier releases are archived verbatim in the [repository](https://github.com/VitalyVorobyev/calibration-rs/tree/main/docs/changelog), one file per version:

- [`1.8.0`](https://github.com/VitalyVorobyev/calibration-rs/blob/main/docs/changelog/1.8.0.md) - 2026-12-27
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

# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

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

- **Ring-grid detector.** `ringgrid` 0.20. On the same image the ring-grid
  features are unchanged, with one exception: a plain (uncoded) ring grid
  on a non-square rectangular lattice, seen frontally and axis-aligned, is
  now labelled where it could be refused before, so such views keep more
  markers (on a synthetic 6 × 7 plain board, all 42 markers instead of 35
  with markers about 24 px across, and instead of none at about 140 px).
  A distortion-aware calibration moves by less than 0.0001 px in focal
  length. Configs, manifests, exports and detection details keep their
  JSON; the detection cache is rebuilt on the next run.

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

## Older releases

Earlier releases are archived verbatim in the [repository](https://github.com/VitalyVorobyev/calibration-rs/tree/main/docs/changelog), one file per version:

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

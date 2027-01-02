# calibration-rs Roadmap

Where the project is going and in what order. Design reasoning lives in
[ADRs](adrs/README.md), tasks in the [backlog](backlog.md), released changes
in the [CHANGELOG](../CHANGELOG.md).

## Goal

The first choice for camera calibration from Rust, and a real alternative
from Python. The incumbent is OpenCV, not another Rust crate. What sets us
apart:

- every result carries an uncertainty, from the measured feature noise to
  the projection and the 3D points derived from it;
- quality gates turn that uncertainty into pass/warn/fail verdicts;
- hand-eye, laser-plane and tilted-sensor calibration are in the same
  library as intrinsics and rigs;
- the same capabilities are available in Rust, Python and a command-line
  tool, and without code in Calibration Studio, on the desktop or in a
  browser.

The position to earn: the same estimate as OpenCV for the models both have,
plus error bars, a verdict, and the robot and laser workflows, from
`pip install`.

## Who it is for

| User | Comes with | Needs from us |
|---|---|---|
| Python developer with OpenCV scripts | Board images; wants to trust the result | An example that runs, error bars, OpenCV files in and out |
| Robotics integrator | A robot, one or more cameras | Hand-eye with stated uncertainty, ROS and Kalibr files |
| Industrial inspection | Laser triangulation, tilted sensors, covered targets | Laser-plane and tilted-sensor models that fit the device |
| Rust developer | A product that calibrates | A stable facade with no native dependency to install |

## Targets

By 2027-06-30. They measure adoption, which is what the project lacks.

| Target | On 2026-12-22 | Measured by |
|---|---|---|
| A new user gets a result on their own images within 10 minutes of `pip install` | not measured | a timed walk-through on a clean machine, on images not in the repository |
| The comparison with OpenCV is published | only committed result files | the Performance page, generated from the suite |
| Someone other than the maintainer opens an issue or a pull request | none yet | GitHub |
| 100 GitHub stars | 7 | GitHub |

Download counts are not a target: they include CI and mirrors.

## Phases

The order of work. A reported defect comes before any phase. Track names are
the backlog headings.

### Phase 1: adoption (now)

| Track | Goal | Gate |
|---|---|---|
| Adoption | A published comparison with OpenCV and a current Performance page; calibration in the browser, with images staying local; AprilGrid targets; the app writes the other tools' files | Each target above has its measurement |

1.6.0 did the first part: runnable README examples, figures, a current demo,
and a contributing guide.

### Phase 2: interoperability

A user adopts without changing the rest of their stack.

| Track | Goal | Gate |
|---|---|---|
| Interoperability | OpenCV, ROS and Kalibr files both ways are in 1.6.0; next, ROS stereo pairs, a run of the Kalibr tools on our files, and the EUCM and double-sphere models | Projection agrees with the other tool to 1e-6 px, or the file is refused |

### Phase 3: capability, when a user or a capture asks

These tracks are independent. A task is taken when a user reports the need
or a capture shows it, not because it is next in the list. Everything here
lands in 1.x without breaking the API.

| Track | Goal | Gate |
|---|---|---|
| Parameter uncertainty | Cross-frame projection uncertainty, robust-loss and composed-covariance edge cases, the robot-prior default | Monte-Carlo agreement for every new σ |
| Camera models | Telecentric projection, model selection, a camera-fixed residual field once one is shown to exist | Per model: math note, synthetic matrix test, Python, book chapter |
| Calibration problems | Scheimpflug tilt determined only when the data determine it, a focus-tied tilt, non-ideal target geometry, a sturdier tilt seed and basin, multi-target scenes, report sections for hand-eye and laser | Synthetic-GT matrix per feature; real-data gates where an entry names one |
| Multiple-view geometry | Two-view robustness and uncertainty | Monte-Carlo agreement |
| Detectors | Corner and centre localization, the PuzzleBoard, ChArUco and ring-grid options | Measured against render truth and real captures |
| Datasets and the regression suite | More licensed public entries | `calib-bench suite check` on both backends |
| Bindings and internals | One source per type and per helper | No hand-written copy of a Rust type in Python; results bit-identical or measured |
| App and projects | Run comparison tests not offered yet, project intake from the CLI, notes on runs | App gates (AGENTS.md §12) and a frontend review with no high-severity finding |
| Solver backends and performance | Upstreamed solver work, analytic Jacobians, external comparisons, published timings | `calib-bench solver` against committed numbers |

### 2.0

In preparation: the corner detectors `chess-corners` 3.0 and `calib-targets`
0.20, without the corner settings 1.10 deprecated. A break is taken only in a
major release, batched (AGENTS.md §8); the other candidates are in the backlog
(API-2-BREAKS). `nalgebra` 0.35 waits for both solver backends
(NALGEBRA-035), and the cost of waiting grows as users' other crates move on.

## Landscape

Versions and dates checked on 2026-12-22; scope from each project's own
description and, for OpenCV, its 5.x calibration header.

### Rust

A crates.io search for hand-eye and for Scheimpflug calibration finds no
other calibration crate; the OpenCV bindings are the other way to get them.

| Crate | Licence | Scope | Relation to us |
|---|---|---|---|
| `opencv` | MIT | Bindings to OpenCV | The incumbent here too; needs a native OpenCV install |
| `camera-intrinsic-calibration` | GPL-3.0+ | Intrinsics and multi-camera extrinsics, EUCM, UCM, KB4; a CLI | Closest in scope; 54 recent downloads to our facade's 466. A comparison baseline only, never a code source |
| `camera-intrinsic-model` | Apache-2.0 | Camera models, undistortion, stereo rectification | Models only |
| `apex-solver`, `apex-sensor-models` | Apache-2.0 | Least squares, bundle adjustment, camera models (formerly `apex-camera-models`) | Fast-moving and well downloaded; no calibration workflows seen. The one to watch |
| `mrcal` | Apache-2.0 | Bindings to the C mrcal | Needs the native library; barely used |
| `kornia-3d`, `cam-geom`, `sqpnp`, `factrs`, `sophus` | permissive | Geometry, PnP, solvers | Building blocks; `factrs` is one of our backends |

### Python and C++

| Tool | What it has that we should respect | What it lacks for our users |
|---|---|---|
| OpenCV 5 (`opencv-python`) | Intrinsics, stereo, multi-camera, hand-eye and robot-world, rational, thin-prism and tilted models; 34 million downloads a month | Standard deviations for camera calibration, none for hand-eye; no verdict; no laser-plane calibration in its calibration module |
| mrcal | Projection uncertainty, splined lens models, differencing tools; Linux and macOS wheels | No Windows package |
| Kalibr | The AprilGrid convention, multi-camera and camera-IMU; the file format robotics expects | ROS toolchain; no commit since 2024-03 |
| COLMAP / `pycolmap` | Calibration from scenes without a target, with covariance estimation | Structure-from-motion, not device calibration |
| MC-Calib, Caliscope | Multi-camera rigs, Caliscope with a GUI | Rigs only |

Revisit these tables when a tool adds calibration workflows or uncertainty,
and before publishing any claim from them.

## Standing decisions

The binding design decisions are the [ADRs](adrs/README.md). Policies that
are not design:

- The default solver backend changes only on a measured comparison and the
  maintainer's decision.
- Cross-platform only: the library, its comparison harnesses and its CI
  jobs run on Linux, macOS and Windows. A tool without all three (mrcal,
  Kalibr) is compared through its published results, not run in the suite.
- A change that alters results follows AGENTS.md §5 (measured first,
  opt-in until the evidence is in).
- A release goes out when its work is ready; the procedure is the
  [runbook](RELEASE-RUNBOOK.md).

## Out of scope

Each item states why it is out or what would bring it in.

- **Splined (non-parametric) camera models**: when a dataset shows the
  parametric models leave structured residuals above the detector noise.
- **Camera–IMU, rolling shutter and time-offset calibration**: when a
  project needs it. It is a new estimation domain (continuous-time
  trajectories), not an extension of the current problem types.
- **Full structure-from-motion** (incremental SfM, pose graphs, loop
  closure; ADR 0006): no trigger. That belongs in a dedicated SfM library.
- **`rerun.io` / `egui` as the UI.**
- **Live camera capture in the app**: the app works on recorded datasets.
- **Remap maps** (undistort and rectify lookup tables): image remapping
  belongs to the image-processing library that consumes the calibration,
  which reads it as our JSON or as an OpenCV, ROS or Kalibr file (ADR 0039).
- **COLMAP and mrcal files**: when a user needs one. Each is one more format
  of `interchange` under ADR 0039's rule.

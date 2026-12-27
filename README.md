<h1>
  <a href="https://vitavision.dev/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="book/src/img/vv-favicon-dark.svg">
      <img src="book/src/img/vv-favicon-dark.svg" alt="vitavision.dev" height="48" align="left">
    </picture>
  </a>
  &nbsp;vision-calibration
</h1>

[![Crates.io](https://img.shields.io/crates/v/vision-calibration.svg)](https://crates.io/crates/vision-calibration)
[![PyPI](https://img.shields.io/pypi/v/vision-calibration.svg)](https://pypi.org/project/vision-calibration/)
[![Docs.rs](https://docs.rs/vision-calibration/badge.svg)](https://docs.rs/vision-calibration)
[![CI](https://github.com/VitalyVorobyev/calibration-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/VitalyVorobyev/calibration-rs/actions/workflows/ci.yml)
[![Docs](https://github.com/VitalyVorobyev/calibration-rs/actions/workflows/publish-docs.yml/badge.svg)](https://vitalyvorobyev.github.io/calibration-rs/)
[![Audit](https://github.com/VitalyVorobyev/calibration-rs/actions/workflows/audit.yml/badge.svg)](https://github.com/VitalyVorobyev/calibration-rs/actions/workflows/audit.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![MSRV](https://img.shields.io/badge/MSRV-1.93-blue.svg)](https://blog.rust-lang.org/2026/01/22/Rust-1.93.0/)

**Camera calibration from images to a result you can judge.** Point it at a folder
of target images and get intrinsics, distortion, rig, hand-eye and laser-plane
geometry, each parameter with its σ, and a pass, warn or fail verdict.
From Rust, Python, the command line, or a desktop app.

[**Live demo**](https://vitalyvorobyev.github.io/calibration-rs/demo/) ·
[Book](https://vitalyvorobyev.github.io/calibration-rs/book/) ·
[Performance](https://vitalyvorobyev.github.io/calibration-rs/performance/) ·
[Rust API](https://docs.rs/vision-calibration) ·
[Changelog](CHANGELOG.md)

![Calibration Studio showing a chessboard image with an arrow at every corner: the reprojection error of the calibrated camera](book/src/img/studio-residuals.png)

<sub>Calibration Studio on [OpenCV's stereo sample](https://github.com/opencv/opencv/tree/4.x/samples/data) (Apache-2.0): each arrow is one corner's reprojection error, magnified. The [demo](https://vitalyvorobyev.github.io/calibration-rs/demo/) opens this calibration in your browser.</sub>

## Quick start

### Command line

`pip install vision-calibration` or `cargo install vision-calibration-cli`
installs `vcal`. It calibrates a folder of images without code; here, 13
photographs of a chessboard that it downloads first:

```bash
vcal run "$(vcal sample fetch opencv_left)" -o out
```

```text
planar_intrinsics: 13 of 13 views used
camera 0 (left), 640 × 480 px:
  fx = 533.516 ± 0.883 px
  fy = 533.601 ± 0.928 px
  cx = 341.945 ± 0.987 px
  cy = 233.769 ± 1.089 px
  k1 = -0.290874 ± 0.004717
  ...
verdict: warn
  ...
  warn projection_sigma camera 0: projection σ up to 5.527 px over the 640×480 image (centre 1.090 px, corners 5.527 px)
wrote out/calibration.json and out/quality.json
```

The verdict is `warn` because these views leave the image corners uncertain;
[Capturing Calibration Images](https://vitalyvorobyev.github.io/calibration-rs/book/capture.html)
says which views to add. For your own images, `vcal init <folder>` drafts the
manifest that describes them
([The Command Line](https://vitalyvorobyev.github.io/calibration-rs/book/cli.html)).

### Python

```bash
pip install vision-calibration
```

A synthetic camera, 16 noisy views of a board, and the camera recovered from
them:

```python
import numpy as np
import vision_calibration as vc

# A synthetic camera, and a board of 10 x 7 points, 30 mm apart.
truth = vc.CameraModel(vc.CameraParams(
    intrinsics=vc.PinholeIntrinsics(fx=800.0, fy=780.0, cx=640.0, cy=360.0),
    distortion=vc.NoDistortion(),
))
board = np.array([(0.03 * i, 0.03 * j, 0.0) for j in range(7) for i in range(10)])
noise = np.random.default_rng(0)


def view(yaw, tilt, x, y):
    """The board turned by yaw and tilt (radians), centred at (x, y), 0.5 m away."""
    c, s, ct, st = np.cos(yaw), np.sin(yaw), np.cos(tilt), np.sin(tilt)
    rotation = np.array([[c, s * st, s * ct], [0, ct, -st], [-s, c * st, c * ct]])
    points = (board - board.mean(axis=0)) @ rotation.T + [x, y, 0.5]
    pixels = truth.project(points) + noise.normal(0.0, 0.1, (len(board), 2))
    return vc.PlanarView(observation=vc.Observation(points_3d=board, points_2d=pixels))


views = [
    view(yaw, tilt, x, y)
    for yaw, tilt in [(-0.4, 0.0), (0.4, 0.0), (0.0, -0.4), (0.0, 0.4)]
    for x, y in [(-0.2, -0.08), (0.2, -0.08), (-0.2, 0.08), (0.2, 0.08)]
]
dataset = vc.PlanarIntrinsicsInput(views=views)
result = vc.planar_intrinsics.run_calibration(dataset)

k, sigma = result.camera.intrinsics, result.uncertainty.std_dev
print(f"fx = {k.fx:.2f} ± {sigma('fx'):.2f} px, cx = {k.cx:.2f} ± {sigma('cx'):.2f} px")
print(f"mean reprojection error: {result.mean_reproj_error:.2f} px")
print("verdict:", vc.assess(result, image_sizes=[(1280, 720)]).verdict)
```

```text
fx = 799.65 ± 0.47 px, cx = 640.02 ± 0.32 px
mean reprojection error: 0.12 px
verdict: pass
```

Real images take one call, `vc.calibrate_dataset("dataset.toml")`. The
[package's README](crates/vision-calibration-py/README.md) shows the rest of
the Python API.

### Rust

```toml
[dependencies]
vision-calibration = { version = "1", features = ["fetch"] }
anyhow = "1"
```

```rust,no_run
use vision_calibration::common::CalibratedCameras;
use vision_calibration::dataset::samples;
use vision_calibration::dataset_runner::DatasetRun;

fn main() -> anyhow::Result<()> {
    // Your own: DatasetRun::from_manifest("my_images/dataset.toml")
    let manifest = samples::fetch("opencv_left", &samples::default_cache_dir()?)?;
    let run = DatasetRun::from_manifest(&manifest)?.calibrate()?;
    let k = &run.export.camera_params()[0].intrinsics;
    println!("{} of {} views used, fx = {:.1}", run.usable_views, run.total_views, k.fx);
    Ok(())
}
```

The `fetch` feature downloads the samples; your own images do not need it.
[Getting Started](https://vitalyvorobyev.github.io/calibration-rs/book/getting_started.html)
continues from here in both languages.

## What it calibrates

| Your system | Workflow | What you get |
|---|---|---|
| One camera | [Planar intrinsics](https://vitalyvorobyev.github.io/calibration-rs/book/planar_intrinsics.html) | intrinsics and distortion, and the tilt of a Scheimpflug sensor |
| Two or more cameras, rigidly mounted | [Rig extrinsics](https://vitalyvorobyev.github.io/calibration-rs/book/rig_extrinsics.html) | every camera, and its pose in the rig |
| A camera on a robot, or watching one | [Single-camera hand-eye](https://vitalyvorobyev.github.io/calibration-rs/book/handeye_workflow.html) | the camera and the camera-to-gripper or base-to-camera transform |
| A camera rig on a robot, or watching one | [Rig hand-eye](https://vitalyvorobyev.github.io/calibration-rs/book/rig_handeye.html) | the rig and its hand-eye transform |
| A camera and a line laser | [Laserline device](https://vitalyvorobyev.github.io/calibration-rs/book/laserline.html) | the camera and the laser plane |
| A calibrated rig with lasers | [Rig laserline device](https://vitalyvorobyev.github.io/calibration-rs/book/scheimpflug_laser_rigs.html) | one laser plane per camera |
| A laser-profiling rig on a robot | [Rig hand-eye laserline](https://vitalyvorobyev.github.io/calibration-rs/book/scheimpflug_laser_rigs.html) | cameras, rig, hand-eye and laser planes in one joint solve |

[Choose Your Workflow](https://vitalyvorobyev.github.io/calibration-rs/book/choose_workflow.html)
maps hardware to a workflow and says what to capture.

- **Lenses and sensors**: pinhole or fisheye projection; Brown-Conrady,
  rational, thin-prism, division or Kannala-Brandt distortion; straight or
  tilted (Scheimpflug) sensor. Each is a setting of every workflow.
- **Targets**: chessboard, ChArUco, PuzzleBoard and ring grid. A target
  [behind glass](https://vitalyvorobyev.github.io/calibration-rs/book/target_cover.html),
  such as a display, is modelled with its refraction.
- **Other tools**: `vcal export` writes the result as OpenCV, ROS
  `camera_info` or Kalibr
  [files](https://vitalyvorobyev.github.io/calibration-rs/book/interchange.html),
  and such files can start a calibration.

## How it works

![Images, detect, initialize, refine, uncertainty, verdict](book/src/img/pipeline.svg)

Every workflow follows this path, in one call or step by step in a session you
can save as JSON and resume. Each result holds the covariance of what it
estimates, or the reason there is none, and every feature's residual. The same
input gives the same output.

Poses are named by their frames: `gripper_se3_cam` maps camera coordinates into
the gripper frame. For a hand-eye calibration:

![Frames of an eye-in-hand and an eye-to-hand calibration, and the poses between them](book/src/img/frames-handeye.svg)

`vcal run --report` and Calibration Studio put the diagnostics on one page:
the errors of the features and of the views, and how precisely the camera
places a ray in each part of the image.

![Histogram of the reprojection errors, mean error of each view, and the projection uncertainty over the image](book/src/img/studio-report.png)

## Compared with OpenCV

OpenCV is the standard, and for one camera or a stereo pair inside a program
that already uses it, `calibrateCamera` and `stereoCalibrate` serve well. This
library covers the steps around and after them:

| | OpenCV | vision-calibration |
|---|---|---|
| Uncertainty | standard deviations of a single camera's parameters (`calibrateCameraExtended`) | the covariance with its correlations, in every workflow, and the projection uncertainty over the image |
| Quality | the RMS error and per-view errors, for you to judge | also a verdict from checks of coverage, observability, outliers and precision |
| Several cameras | pairs (`stereoCalibrate`); N cameras in OpenCV 5 (`calibrateMultiview`) | N cameras in one solve, also with a robot and lasers |
| Hand-eye | closed-form solvers on poses you supply (`calibrateHandEye`, `calibrateRobotWorldHandEye`) | such solvers, then a joint refinement on the image points, optionally with corrections to the robot's poses |
| Laser plane | none | calibrated with the camera or the rig |
| Camera models | includes a tilted sensor (`CALIB_TILTED_MODEL`) and a separate `fisheye` module | the same kinds of model, all available in every workflow |
| From a folder of images | functions you call from your own program | a dataset manifest, the `vcal` program and a desktop app |
| From Rust | bindings to an installed OpenCV | a crate from crates.io, no OpenCV |

OpenCV has a C++ API and far more than calibration; this library has neither.

Both libraries' results on the same corners, parameter by parameter, are on the
[Performance page](https://vitalyvorobyev.github.io/calibration-rs/performance/#opencv).

## Speed compared with Ceres Solver

[Ceres](http://ceres-solver.org) is the usual C++ library for writing a bundle
adjustment yourself. This library's own solver takes 0.65 to 1.56 times as long
as Ceres on the same problems, from the same starting values:

<!-- ceres table -->
| Bundle adjustment | Corners | Parameters | Ceres,<br>1 thread | vision-calibration,<br>1 thread | Ceres,<br>12 threads | vision-calibration,<br>12 threads |
|---|--:|--:|--:|--:|--:|--:|
| One camera | 1540 | 128 | 4.2 ms | 4.2 ms | 2.8 ms | 3.8 ms |
| Two-camera rig | 3080 | 142 | 10.1 ms | 8.7 ms | 5.5 ms | 6.3 ms |
| One camera on a robot | 14280 | 20 | 43.0 ms | 51.0 ms | 12.7 ms | 19.7 ms |
| Three-camera rig on a robot | 13440 | 48 | 83.5 ms | 54.6 ms | 29.8 ms | 21.1 ms |
| Six-camera rig, tilted sensors (synthetic) | 108000 | 438 | 555 ms | 468 ms | 183 ms | 153 ms |
<!-- end of ceres table -->

Ceres is ahead on the smallest problems with all cores and on one camera on a
robot; this library is ahead on the larger rigs. These are median times on an
Apple M4 Pro with macOS and Ceres 2.2, without reading files or computing the
covariance. Ceres runs with its default tolerances and the fastest of its direct
linear solvers for each problem. This library runs with its default settings and
stops closer to the minimum: at most 0.002 σ away, Ceres 0.02 to 0.16 σ. To
repeat it, with CMake and Ceres installed:

```bash
cargo run --release -p vision-calibration-bench --bin calib-bench -- \
    ceres --out target/ceres/ceres.json
```

## Calibration Studio

The desktop app runs calibrations and shows what the numbers mean: residuals on
the images, the rig in 3D, parameter uncertainty, epipolar checks, dense stereo,
and runs side by side. Try it on a finished calibration in the
[read-only demo](https://vitalyvorobyev.github.io/calibration-rs/demo/).

![The rig in 3D: two cameras' frustums and the thirteen poses of the board](book/src/img/studio-scene.png)

### Install

Every [release](https://github.com/VitalyVorobyev/calibration-rs/releases)
carries the installers, with a `SHA256SUMS.txt`:

| System | File |
|---|---|
| macOS (Apple Silicon) | `calibration-studio-<version>-macos-arm64.dmg` |
| Windows (x64) | `…-windows-x64.msi`, or `…-windows-x64-setup.exe` (no administrator rights) |
| Debian, Ubuntu 22.04+ | `…-linux-amd64.deb`: `sudo apt install ./calibration-studio-<version>-linux-amd64.deb` |
| Fedora, openSUSE | `…-linux-x86_64.rpm` |
| Other Linux | `…-linux-x86_64.AppImage`: `chmod +x` it and run it |
| Linux server (browser app) | `calibration-studio-server-<version>-linux-{x86_64,aarch64}.tar.gz` |

The installers are not signed, so each system asks once:

- **macOS** says the app cannot be opened. Open System Settings → Privacy &
  Security and choose **Open Anyway**, or run
  `xattr -dr com.apple.quarantine "/Applications/Calibration Studio.app"`.
- **Windows** SmartScreen says it protected your PC. Choose **More info** →
  **Run anyway**.

### From a checkout

```bash
cd apps/studio
bun install
bun run tauri dev      # NOT `bun run dev` — that starts Vite without the Tauri APIs
```

It uses **bun** exclusively. See [`apps/studio/README.md`](apps/studio/README.md).

## Examples

<details>
<summary>Runnable programs, on synthetic and real data</summary>

```bash
cargo run -p vision-calibration --example planar_synthetic       # planar intrinsics, synthetic
cargo run -p vision-calibration --example planar_real            # planar intrinsics, real images
cargo run -p vision-calibration --example calibrate_folder -- <folder> <w> <h>  # your own images, any workflow
cargo run -p vision-calibration --example stereo_session         # stereo rig extrinsics
cargo run -p vision-calibration --example manual_init            # stereo rig, seeded initialization
cargo run -p vision-calibration --example handeye_synthetic      # single-camera hand-eye
cargo run -p vision-calibration --example handeye_session        # hand-eye, KUKA robot data
cargo run -p vision-calibration --example rig_handeye_synthetic  # multi-camera rig hand-eye
cargo run -p vision-calibration --example laserline_device_session  # camera + laser plane
cargo run -p vision-calibration --example mvg_two_view           # two-view geometry
cargo run -p vision-calibration --example fisheye_opencv         # fisheye (Kannala-Brandt) camera and stereo rig
cargo run -p vision-calibration --example planar_synthetic_with_images  # planar intrinsics, synthesized images + manifest
cargo run -p vision-calibration --example capture_planning       # how the capture shapes the uncertainty
cargo run -p vision-calibration --example measure_board          # stereo measurement with error bars
```

Python counterparts live in `crates/vision-calibration-py/examples/`; the
real-image ones need the optional extras
(`pip install "vision-calibration[examples]"`).

</details>

## Documentation

- **[The book](https://vitalyvorobyev.github.io/calibration-rs/book/)**: the one
  user guide, from the first calibration to the theory behind it.
- **API reference**: [docs.rs](https://docs.rs/vision-calibration) for Rust, the
  [package README](crates/vision-calibration-py/README.md) for Python.
- **[CHANGELOG](CHANGELOG.md)**: what changed, and what to do about it.
- **[CONTRIBUTING](CONTRIBUTING.md)**: building, testing, reporting a problem.

## Compatibility

The `vision_calibration` facade crate and the published JSON schemas follow
SemVer; the crates beneath it (`vision-calibration-core`, `-linear`, `-optim`,
`-pipeline`, `-dataset`, `-detect`, `vision-geometry`, `vision-mvg`) are
published for the facade and version in lockstep with it
([architecture](https://vitalyvorobyev.github.io/calibration-rs/book/architecture.html)).
The minimum supported Rust version is 1.93; a release may raise it, and the
CHANGELOG says so. Python 3.10 or newer.

## Licence and data credits

Licensed under the [MIT License](LICENSE). The calibration data in `data/`
and `regression/` comes from its publishers, credited per entry in
[`regression/suite.toml`](regression/suite.toml): `kuka_1` is from
[RWHE-Calib](https://github.com/ihtishamaliktk/RWHE-Calib) (Ali et al.,
*Sensors* 2019), the stereo pair from the Kaggle dataset
[Chessboard Pictures for Stereocamera Calibration](https://www.kaggle.com/datasets/danielwe14/stereocamera-chessboard-pictures)
— neither states a licence — and DS8 from the
[USDA Ag Data Commons](https://doi.org/10.15482/USDA.ADC/1340592) (U.S.
public domain). The synthetic entries are CC0. The OpenCV samples, their
frames in the read-only demo and the screenshots above are from OpenCV's
`samples/data` (Apache-2.0).

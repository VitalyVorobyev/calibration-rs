# vision-calibration

Camera calibration in Rust: one camera or a multi-camera rig, on a robot arm
or not, with a laser plane or not, for every supported camera model, with the
uncertainty of each estimate.

![Images, detect, initialize, refine, uncertainty, verdict](https://raw.githubusercontent.com/VitalyVorobyev/calibration-rs/main/book/src/img/pipeline.svg)

A finished calibration to look at: the
[live demo](https://vitalyvorobyev.github.io/calibration-rs/demo/).

## Which crate do I want?

This one. `vision-calibration` re-exports the whole toolbox under one module
tree, and its module paths are the stable API. The other crates are its
building blocks, published so it can depend on them:

| Crate | Holds |
|---|---|
| `vision-calibration` | everything below, as one API: workflows, dataset manifests, detection, camera models, MVG |
| `vision-calibration-pipeline` | the calibration workflows and the session API |
| `vision-calibration-core` | math types, camera models, synthetic data |
| `vision-calibration-linear` | closed-form initialization (Zhang, hand-eye, laser plane) |
| `vision-calibration-optim` | non-linear least squares and parameter covariance |
| `vision-calibration-dataset` | the dataset manifest and the sample datasets |
| `vision-calibration-detect` | calibration-target detectors and the detection cache |
| `vision-geometry`, `vision-mvg` | two-view and PnP solvers; multiple-view geometry over calibrated cameras |
| `vision-calibration-cli` | the `vcal` program: calibrate a folder of images without code |

From Python, install the `vision-calibration` package from PyPI instead.

It also builds for WebAssembly (`wasm32-unknown-unknown`, in a browser or
Node) with nothing to add, the `fetch` feature aside:
[what runs there](https://vitalyvorobyev.github.io/calibration-rs/book/getting_started.html#webassembly).

## Quick start

```toml
[dependencies]
vision-calibration = { version = "1", features = ["fetch"] }
anyhow = "1"
```

A dataset manifest names the images, the target and the workflow;
`DatasetRun` detects the target and runs the workflow. The `fetch` feature
downloads a sample dataset with a ready manifest:

```rust,no_run
use vision_calibration::dataset::samples;
use vision_calibration::dataset_runner::DatasetRun;

fn main() -> anyhow::Result<()> {
    let manifest = samples::fetch("opencv_left", &samples::default_cache_dir()?)?;
    let run = DatasetRun::from_manifest(&manifest)?.calibrate()?;
    println!("{} of {} views used", run.usable_views, run.total_views);
    Ok(())
}
```

The crate documentation opens with a calibration on synthetic data (the
`synthetic` feature), and the book's
[Getting Started](https://vitalyvorobyev.github.io/calibration-rs/book/getting_started.html)
walks through both, in Rust and Python.

## Problem Types

| Problem Type | Steps |
|---|---|
| `PlanarIntrinsicsProblem` (straight or tilted sensor) | `step_init` → `step_optimize` |
| `SingleCamHandeyeProblem` (any camera model) | `step_intrinsics_init` → `step_intrinsics_optimize` → `step_handeye_init` → `step_handeye_optimize` |
| `LaserlineDeviceProblem` (any camera model) | `step_init` → `step_optimize` |
| `RigExtrinsicsProblem` (any camera model per camera) | `step_intrinsics_init_all` → `step_intrinsics_optimize_all` → `step_rig_init` → `step_rig_optimize` |
| `RigHandeyeProblem` | rig extrinsics steps → `step_handeye_init` → `step_handeye_optimize` |
| `RigLaserlineDeviceProblem` | `step_init` → `step_optimize` (frozen rig hand-eye export as input) |
| `RigHandeyeLaserlineProblem` | `run_calibration` (joint solve) |

Each problem type also provides a `run_calibration` convenience function that
runs all steps. The per-module documentation lists the exact step names and
options.

A pattern behind glass (a display, a protective plate) is declared as the
target's cover: the config's `target` group, or a manifest's `target_cover`.
The planar, hand-eye and rig workflows model its refraction (a rig can
estimate its thickness), and the laser workflows are also told where the
laser line scatters, on the cover's top (`cover_top`) or on the pattern under
it (`pattern`). See the book's
[A Target Behind Glass](https://vitalyvorobyev.github.io/calibration-rs/book/target_cover.html).

## Module Organization

| Module | Description |
|--------|-------------|
| `session`, `common` | Session framework (`CalibrationSession`, `ProblemType`) and shared step/config types |
| `control` | Progress reports and cancellation of a long-running call |
| `planar_intrinsics` | Single-camera intrinsics (Zhang's method), for any camera model including a Scheimpflug sensor |
| `single_cam_handeye`, `laserline_device` | Hand-eye and camera + laser plane calibration, for any camera model |
| `rig_extrinsics`, `rig_handeye`, `rig_laserline_device`, `rig_handeye_laserline` | Multi-camera rig workflows |
| `device_seed`, `dataset_runner` | Seeding from a device spec or a previous calibration, and manifest-driven dataset runs |
| `interchange` | A calibration as OpenCV, ROS `camera_info` or Kalibr files, and such files as a seed |
| `dataset`, `detect` | Dataset manifests and target detection |
| `analysis` | Quality verdict, reprojection reports and per-feature residuals |
| `core`, `optim` | Math types and camera models; the optimization vocabulary (robust losses, solver backends, projection uncertainty) and `optim::problem` for a problem of your own |
| `init` | Closed-form initial values (Zhang, fisheye, PnP, hand-eye, planes) |
| `mvg` | Two-view solvers and N-view MVG (triangulation, bundle adjustment, rectification, dense stereo) |
| `synthetic` | Deterministic synthetic data generation (feature `synthetic`) |

## Examples

Runnable examples (`cargo run --release -p vision-calibration --example <name>`)
live in [`examples/`](https://github.com/VitalyVorobyev/calibration-rs/tree/main/crates/vision-calibration/examples);
the book's workflow chapters walk through them.

## See Also

- [Book](https://vitalyvorobyev.github.io/calibration-rs/book/)
- [API reference](https://vitalyvorobyev.github.io/calibration-rs/api/vision_calibration/index.html)
- [vision-calibration-pipeline](https://crates.io/crates/vision-calibration-pipeline): pipelines and session API

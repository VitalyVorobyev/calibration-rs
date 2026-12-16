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

**Camera calibration in Rust, from images to a validated metric model.** Point
it at a folder of calibration images and get back intrinsics, distortion,
multi-camera rig extrinsics, hand-eye transforms, and laser-plane geometry —
with per-feature residuals you can inspect, JSON checkpoints you can resume
from, and a desktop app to see what the numbers mean.

Available as a Rust crate, a Python package, and a GUI.

## What it calibrates

| Workflow | Solves for | Typical input |
|---|---|---|
| **Planar intrinsics** | `fx, fy, cx, cy` + distortion, and the sensor tilt (`tilt_x`, `tilt_y`) for a tilted (Scheimpflug) sensor | one camera, N views of a flat target |
| **Rig extrinsics** | per-camera intrinsics + camera-to-rig poses | 2+ synchronised cameras |
| **Single-camera hand-eye** | intrinsics + camera-to-gripper (or -to-base) transform | camera on/observing a robot arm |
| **Rig hand-eye** | rig extrinsics + hand-eye, eye-in-hand or eye-to-hand | multi-camera head on a robot |
| **Laserline device** | camera + laser-plane geometry | camera + line projector |
| **Rig laserline device** | one laser plane per camera, upstream calibration frozen | multi-camera laser triangulation head |
| **Rig hand-eye + laserline** | all of the above in one joint bundle adjustment | full laser-profiling station |

Each is a *problem type* driven through the same session API: set input, run
init and optimize steps, export. Sessions serialize to JSON, so a long run can
be checkpointed, inspected, and resumed.

**Targets** — chessboard, ChArUco, PuzzleBoard, and coded ring-grid, behind one
detector interface with a content-addressed detection cache (re-running with
unchanged images and unchanged detector parameters costs a filesystem read, not
a re-detection).

**Targets behind glass** — a pattern shown on a display or lying under a
protective plate is seen through a refracting layer. Declare it as the
target's cover and every workflow models the refraction; a rig can estimate
its thickness, and the laser workflows are told where the laser line
scatters, on the cover's top or on the pattern under it
([A Target Behind Glass](https://vitalyvorobyev.github.io/calibration-rs/book/target_cover.html)).

**Camera model** — cameras compose as `pixel = K(sensor(distortion(projection(dir))))`.
A tilted (Scheimpflug) sensor is a value of the model, not a separate workflow:
every workflow takes the model as config (`camera.model`) with any distortion
and either sensor, and rigs add per-camera `camera_overrides`.

**Uncertainty** — every result carries the covariance of what it estimates:
`fx ± σ`, the correlations between parameters, the noise the residuals imply,
and the parameters the data cannot determine when it cannot. From it, a map of
how precisely each camera places a ray across its image.

## Install

```toml
# Cargo.toml
vision-calibration = "1"
```

```bash
pip install vision-calibration
```

The Rust facade is module-first — reach for `vision_calibration::<workflow>::…`
rather than broad top-level imports: `session::CalibrationSession`,
`planar_intrinsics::PlanarIntrinsicsProblem`, `core::PlanarDataset`.

## Quick start

The book's
[Getting Started](https://vitalyvorobyev.github.io/calibration-rs/book/getting_started.html)
calibrates a camera on synthetic data in Rust and in Python, then from a
folder of images. The Python package's
[README](crates/vision-calibration-py/README.md) shows its API. Every workflow
has a `run_calibration` function that runs its steps in order, for when you do
not need to intervene between them.

## Starting from a folder of images

You do not have to assemble correspondences yourself. Describe the dataset once
in a `DatasetSpec` manifest — where the images are, what target is on them, how
views pair across cameras, where robot poses come from — and the *dataset
runner* calibrates it end to end: it detects the target, pairs and screens the
views, and runs the workflow the manifest's topology names.

```rust
use vision_calibration::dataset_runner::DatasetRun;

fn main() -> anyhow::Result<()> {
    let run = DatasetRun::from_manifest("my_board_images/dataset.toml")? // TOML or JSON
        .cache_dir(".detections") // beside the manifest; reused by the next run
        .calibrate()?;
    println!("{} of {} views usable", run.usable_views, run.total_views);
    std::fs::write("calibration.json", serde_json::to_string_pretty(&run.export)?)?;
    Ok(())
}
```

To step through a workflow yourself, a `build_*_input` converter turns the
manifest into the problem's input for a calibration session.

`vcal init <folder>` (the `vision-calibration-cli` crate) sniffs a folder and
writes a starting manifest; the validator flags anything it could not determine
rather than guessing. `vcal run <manifest>` then calibrates it.
[Writing a Dataset Manifest](https://vitalyvorobyev.github.io/calibration-rs/book/manifest_tutorial.html)
walks through it for one camera, a stereo pair and a robot arm, and the
[field reference](https://vitalyvorobyev.github.io/calibration-rs/book/manifest_reference.html)
lists every field.

## Calibration Studio

Calibration Studio is the desktop app: it runs calibrations end to end and
*diagnoses* them, the part a terminal cannot give you. It shows residual
overlays on the source images, per-pose and per-camera residual panels, a 3D
rig viewer, epipolar sanity checks and dense stereo. The same app also runs in
a browser, served by `calibration-studio-server`.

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

Runnable end-to-end, on synthetic and real data:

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

## Documentation

- **[The book](https://vitalyvorobyev.github.io/calibration-rs/book/)** — the one
  user guide: getting started in Rust and Python, a chapter per workflow,
  target detection and the dataset manifest, parameter uncertainty, multiple-view
  geometry, the desktop app, and the camera model and solver theory. Start here.
- **[API reference](https://docs.rs/vision-calibration)** — docs.rs.
- **[CHANGELOG](CHANGELOG.md)** — what changed, and what to do about it.

## Project

The `vision-calibration` facade re-exports the crates.io packages
`vision-calibration-core`, `-linear`, `-optim`, `-pipeline`, `-dataset`,
`-detect`, `vision-geometry` and `vision-mvg`; the Python bindings ship to
PyPI. The book's
[architecture chapter](https://vitalyvorobyev.github.io/calibration-rs/book/architecture.html)
shows how they layer.

The compatibility promise covers the `vision_calibration` facade crate and the
published JSON schemas. It follows SemVer, and the CHANGELOG lists each change.
The lower crates are published for the facade and version in lockstep with it.
MSRV is 1.93; a release may raise it, and the CHANGELOG says so.

Licensed under the [MIT License](LICENSE). The calibration data in `data/`
and `regression/` comes from its publishers, credited per entry in
[`regression/suite.toml`](regression/suite.toml): `kuka_1` is from
[RWHE-Calib](https://github.com/ihtishamaliktk/RWHE-Calib) (Ali et al.,
*Sensors* 2019), the stereo pair from the Kaggle dataset
[Chessboard Pictures for Stereocamera Calibration](https://www.kaggle.com/datasets/danielwe14/stereocamera-chessboard-pictures)
— neither states a licence — and DS8 from the
[USDA Ag Data Commons](https://doi.org/10.15482/USDA.ADC/1340592) (U.S.
public domain). The synthetic entries are CC0.

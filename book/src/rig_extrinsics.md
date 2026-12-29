# Multi-Camera Rig Extrinsics

A multi-camera rig is a set of cameras rigidly attached to a common frame. Rig extrinsics calibration estimates the relative pose of each camera within the rig, in addition to per-camera intrinsics and distortion.

![The frames of a rig: cam_se3_rig maps the rig frame into each camera, rig_se3_target the target into the rig frame](img/frames-rig.svg)

## Problem Formulation

### Parameters

- Per-camera intrinsics: $\{K_k\}$ — one per camera
- Per-camera distortion: $\{\mathbf{d}_k\}$ — one per camera
- Per-camera extrinsics: $\{T_{R,C_k}\}$ — camera-to-rig transforms (one per camera, reference camera = identity)
- Per-view rig poses: $\{T_{R,T}^{(v)}\}$ — target-to-rig transforms (one per view)

### Transform Chain

For camera $k$ in view $v$:

$$T_{C_k, T}^{(v)} = T_{C_k, R} \cdot T_{R, T}^{(v)}$$

where $T_{C_k, R} = (T_{R, C_k})^{-1}$.

### Objective

$$\min \sum_{k=1}^{C} \sum_{v=1}^{M} \sum_{j=1}^{N_{kv}} \left\| \pi\!\left(K_k, \mathbf{d}_k, T_{C_k, R} \cdot T_{R, T}^{(v)}, \mathbf{P}_j\right) - \mathbf{p}_{kvj} \right\|^2$$

This jointly optimizes all cameras' parameters and all rig geometry. Each observation depends on two SE(3) transforms composed together (a `ReprojPoint` factor with the `TwoSe3` chain).

![The rig in 3D: two cameras' frustums and the thirteen poses of the board](img/studio-scene.png)

*A calibrated pair in the desktop app's Scene, OpenCV's stereo sample (Apache-2.0): the two cameras and the board in each of the 13 views. The sample states no square size, so its lengths are in board squares.*

## 4-Step Pipeline

### Step 1: Per-Camera Intrinsics Initialization (`step_intrinsics_init_all`)

For each camera independently:
1. Compute homographies from the views where that camera has observations
2. Run iterative intrinsics estimation (Zhang + distortion fit)
3. Recover per-camera, per-view poses

### Step 2: Per-Camera Intrinsics Optimization (`step_intrinsics_optimize_all`)

For each camera independently:
- Run planar intrinsics bundle adjustment
- Refine $K_k$, $\mathbf{d}_k$, and per-view poses

### Step 3: Rig Extrinsics Initialization (`step_rig_init`)

Uses the linear initialization from [Multi-Camera Rig Initialization](rig_init.md):
1. Define the rig frame by the reference camera ($T_{R,C_0} = I$)
2. For each non-reference camera, compute $T_{R,C_k}$ by averaging across views
3. Compute target-to-rig poses from the reference camera's poses

### Step 4: Rig Bundle Adjustment (`step_rig_optimize`)

Joint optimization of all parameters:

**Parameter blocks**:
- `"cam/k"` (4D): per-camera intrinsics
- `"dist/k"` (5D for Brown-Conrady): per-camera distortion
- `"extrinsics/k"` (7D, SE3): per-camera camera-to-rig transforms
- `"rig_pose/v"` (7D, SE3): per-view target-to-rig poses

**Residual blocks**: one `ReprojPoint { model: <camera's CameraModelSpec>, chain: TwoSe3, .. }` per observation. A tilted camera adds a `"sensor/k"` block (2D); `"dist/k"` has the size of the camera's distortion model.

**Fixed parameters**: The reference camera's extrinsics are fixed at identity (gauge freedom).

## Configuration

Settings are grouped by stage; the shared sub-structs (`IntrinsicsInitConfig`, `RigConfig`,
`SolverConfig`) are reused across every rig-family problem type:

```rust,ignore
pub struct RigExtrinsicsConfig {
    // Per-camera linear-initialization stage settings.
    pub intrinsics_init: IntrinsicsInitConfig, // { iterations, fix_k3, hold_fixed_k1_k2 }
    // (fits only the distortion terms each camera's solves estimate)

    // Per-camera non-linear refinement, each camera on its own views.
    pub intrinsics_optimize: IntrinsicsOptimizeConfig, // { reprojection_loss }

    // Camera model shared by every camera (projection, distortion, sensor)
    // and its named fix lists; default Brown-Conrady, identity sensor.
    pub camera: CameraConfig, // { model: CameraModelSpec, fix: CameraFix }

    // Per-camera replacements of `camera`, for rigs that mix lenses or sensors.
    pub camera_overrides: Vec<CameraOverride>, // { camera, model, fix }

    // Rig frame options.
    pub rig: RigConfig, // { reference_camera_idx, refine_intrinsics, refine_sensor, reprojection_loss, pose_averaging }

    // Solver engine, shared by every stage.
    pub solver: SolverConfig, // { max_iters, verbosity, backend }

    // The target beyond its points: a transparent cover over the pattern
    // (thickness stated or estimated) and a blur shift. Default: neither.
    pub target: TargetConfig, // { cover, blur_shift }
}
```

A pattern behind glass (a display, a protective plate) needs `target.cover`:
cameras that see one target pose from different directions disagree about
where the pattern is unless the cover is modelled, and the disagreement
bends the extrinsics. A rig can estimate the thickness; see
[A Target Behind Glass](target_cover.md).

Each stage carries its own robust loss: `intrinsics_optimize.reprojection_loss` for the per-camera solves and `rig.reprojection_loss` for the rig bundle adjustment (see [Robust Loss Functions](robust_loss.md)). Every camera uses `camera` unless `camera_overrides` names it. An override replaces the model and the fix lists of one camera, so a rig can mix distortion kinds and sensors. A camera index out of range or listed twice is a validation error. A slot left out of `fix` keeps the model's default. With `rig.refine_intrinsics` set, each camera's fix lists are held during the rig bundle adjustment. `rig.pose_averaging` chooses how `step_rig_init` averages the per-camera target poses: the plain mean by default, or a robust mean that resists a few bad poses (see [Multi-Camera Rig Initialization](rig_init.md)).

```rust
use vision_calibration::common::config::CameraOverride;
use vision_calibration::core::{CameraModelSpec, DistortionKind, SensorKind};
# use vision_calibration::rig_extrinsics::RigExtrinsicsProblem;
# use vision_calibration::session::CalibrationSession;
# fn main() -> anyhow::Result<()> {
# let mut session = CalibrationSession::<RigExtrinsicsProblem>::new();

// Camera 1 has a tilted sensor and a rational lens; the others are straight Brown-Conrady.
session.update_config(|c| {
    c.camera_overrides = vec![CameraOverride::new(
        1,
        CameraModelSpec::pinhole(DistortionKind::Rational8, SensorKind::Scheimpflug),
    )];
})?;
# Ok(())
# }
```

A rig of tilted cameras sets `config.camera = CameraConfig::new(CameraModelSpec::pinhole(DistortionKind::BrownConrady5, SensorKind::Scheimpflug))` instead. Tilt seeds go through `RigIntrinsicsManualInit::per_cam_sensors` and `step_intrinsics_init_all_with_seed`; zero tilts need no seed (see [Scheimpflug and Laser Rigs](scheimpflug_laser_rigs.md)). The export's `cameras` is one `CameraParams` per camera, stating the calibrated distortion and sensor.

The reference camera (`rig.reference_camera_idx`) is fixed at identity, which removes the rig's 6-DOF gauge freedom; no separate pose-gauge setting is needed.

## Input Format

```rust,ignore
pub struct RigDataset<Meta> {
    pub num_cameras: usize,
    pub views: Vec<RigView<Meta>>,
}

pub struct RigView<Meta> {
    pub obs: RigViewObs,  // Per-camera observations (Option per camera)
    pub meta: Meta,
}
```

Each view has an `Option<CorrespondenceView>` per camera — cameras that don't see the target in a given view have `None`.

## Per-Camera Reprojection Error

After optimization, per-camera reprojection errors are computed independently:

```rust,no_run
# use vision_calibration::rig_extrinsics::RigExtrinsicsExport;
# fn main() {
# let export: RigExtrinsicsExport = unimplemented!("a rig calibration's export");
for (cam_idx, error) in export.per_cam_reproj_errors.iter().enumerate() {
    println!("Camera {}: {:.4} px", cam_idx, error);
}
println!("Overall: {:.4} px", export.mean_reproj_error);
# }
```

To check later that the cameras have not moved, see [Does the calibration still hold?](quality.md#does-the-calibration-still-hold).

## Stereo Baseline

For a 2-camera rig, the baseline (distance between camera centers) is:

$$\text{baseline} = \|T_{R,C_1}.\text{translation}\|$$

since $T_{R,C_0} = I$ (camera 0 is the reference).

## Complete Example

```rust,no_run
use vision_calibration::session::CalibrationSession;
use vision_calibration::rig_extrinsics::*;
# fn main() -> anyhow::Result<()> {
# let rig_dataset: RigExtrinsicsInput = unimplemented!("the observed rig views");

let mut session = CalibrationSession::<RigExtrinsicsProblem>::new();
session.set_input(rig_dataset)?;

step_intrinsics_init_all(&mut session, None)?;
step_intrinsics_optimize_all(&mut session, None)?;
step_rig_init(&mut session, None)?;
step_rig_optimize(&mut session, None)?;

let export = session.export()?;
let baseline = export.cam_se3_rig[1].translation.vector.norm();
println!("Stereo baseline: {:.1} mm", baseline * 1000.0);
# Ok(())
# }
```

> **OpenCV equivalence**: `cv::stereoCalibrate` for 2-camera rigs. calibration-rs generalizes to $N$ cameras.

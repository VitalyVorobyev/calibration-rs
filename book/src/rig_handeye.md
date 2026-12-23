# Multi-Camera Rig Hand-Eye

This is the most complex calibration workflow: a multi-camera rig mounted on a robot arm. It combines per-camera intrinsics calibration, rig extrinsics estimation, and hand-eye calibration in a 6-step pipeline.

The frames are those of the [single-camera hand-eye](handeye_workflow.md), with
the rig in the place of the camera, and each camera's pose in the rig as in
[Rig Extrinsics](rig_extrinsics.md).

## Problem Formulation

### Transformation Chain

Frames follow the `frame_se3_frame` convention: `T_{A,B}` maps coordinates of frame $B$ into frame $A$. For camera $k$ in view $v$ with robot pose $T_{B,G}^{(v)}$ (eye-in-hand):

$$T_{C_k, T}^{(v)} = T_{C_k, R} \cdot T_{G, R}^{-1} \cdot (T_{B, G}^{(v)})^{-1} \cdot T_{B, T}$$

where:
- $T_{C_k, R}$ (`cam_se3_rig`): rig to camera $k$ (rig extrinsics)
- $T_{G, R}$ (`gripper_se3_rig`): rig to gripper (the hand-eye transform)
- $T_{B,G}^{(v)}$ (`base_se3_gripper`): known robot pose for view $v$
- $T_{B,T}$ (`base_se3_target`): target in the robot base frame (calibrated)

In eye-to-hand mode the export instead carries `rig_se3_base` and `gripper_se3_target`.

### Parameters

- Per-camera intrinsics: $\{K_k\}$ ($4C$ scalar parameters)
- Per-camera distortion: $\{\mathbf{d}_k\}$ ($5C$ scalar parameters)
- Per-camera extrinsics: $\{T_{C_k, R}\}$ ($6(C-1)$ DOF, reference camera = identity)
- Hand-eye: $T_{G,R}$ (6 DOF)
- Target pose: $T_{B,T}$ (6 DOF)
- Optionally: per-view robot corrections $\{\Delta T_v\}$ ($6M$ DOF, regularized)

## 6-Step Pipeline

### Steps 1-2: Per-Camera Intrinsics

Same as [Rig Extrinsics](rig_extrinsics.md): initialize and optimize each camera's intrinsics independently.

### Steps 3-4: Rig Extrinsics

Same as [Rig Extrinsics](rig_extrinsics.md): initialize camera-to-rig transforms via SE(3) averaging, then jointly optimize the rig geometry.

### Step 5: Hand-Eye Initialization (`step_handeye_init`)

Uses the closed-form method of `handeye_init.method` (Tsai-Lenz by default; see [Hand-Eye Linear](handeye_linear.md)) with the rig's poses and the robot poses:
1. Extract relative camera motions from rig-to-target poses
2. Extract relative robot motions from base-to-gripper poses
3. Solve $AX = XB$ for $X = T_{G,R}$ (`gripper_se3_rig`)
4. Estimate the target in the base frame, $T_{B,T}$

The result's `handeye` is a `HandeyeSolution` of the configured mode. `step_handeye_init_with_seed` takes a `HandeyeManualInit` (`EyeInHand { gripper_se3_rig, base_se3_target }` or `EyeToHand { rig_se3_base, gripper_se3_target }`, each pose optional); its variant must match `handeye_init.handeye_mode` (see [Manual Initialization](manual_init.md#hand-eye-seeds)).

### Step 6: Hand-Eye Optimization (`step_handeye_optimize`)

Joint optimization of all parameters:

**Parameters**: per-camera intrinsics and distortion, per-camera camera-to-rig extrinsics (SE3), the hand-eye transform (SE3), and the target pose (SE3).

**Factor**: one `ReprojPoint` with a rig hand-eye chain per observation, which composes the full transform chain.

The reference camera's extrinsics stay at identity: they define the rig frame. By default the stage refines everything the earlier stages estimated, so its covariance covers all of it. Holding the extrinsics (`handeye_optimize.refine_cam_se3_rig: false`) keeps the rig stage's values, leaves them out of the covariance, and makes the hand-eye and the intrinsics look better determined than they are. The per-view robot-pose corrections (`handeye_optimize.robot_poses`) keep the robot's pose error out of the extrinsics.

## Configuration

`RigHandeyeConfig` groups the settings by stage:

```rust,ignore
pub struct RigHandeyeConfig {
    pub intrinsics_init: IntrinsicsInitConfig, // per-camera linear init
    pub intrinsics_optimize: IntrinsicsOptimizeConfig, // per-camera refinement: reprojection_loss
    pub camera: CameraConfig,               // camera model + fix lists shared by every camera
    pub camera_overrides: Vec<CameraOverride>, // per-camera replacement of `camera`
    pub rig: RigConfig,                     // reference_camera_idx, refine_intrinsics, refine_sensor, reprojection_loss, pose_averaging
    pub handeye_init: HandeyeInitConfig,    // handeye_mode, method, min_motion_angle_deg
    pub handeye_optimize: HandeyeOptimizeConfig, // reprojection_loss, robot_poses, refine_intrinsics, refine_cam_se3_rig, refine_sensor
    pub solver: SolverConfig,               // max_iters, verbosity, backend
    pub target: TargetConfig,               // cover (a transparent layer over the pattern), blur_shift
}
```

`target.cover` declares a pattern behind glass, its thickness stated or
estimated; the rig stage estimates it and the hand-eye stage refines it. Its
`laser_scatter` is carried to the export for the laser calibrations built on
this one. See [A Target Behind Glass](target_cover.md), and
[A Laser Rig on a Covered Target](covered_laser_rig.md) for the two
calibrations in sequence.

```rust
use vision_calibration::common::config::{RobotPoseConfig, RobotPosePrior};
use vision_calibration::optim::{HandeyeMode, RobustLoss};
# use vision_calibration::rig_handeye::RigHandeyeProblem;
# use vision_calibration::session::CalibrationSession;
# fn main() -> anyhow::Result<()> {
# let mut session = CalibrationSession::<RigHandeyeProblem>::new();

session.update_config(|c| {
    c.handeye_init.handeye_mode = HandeyeMode::EyeInHand;
    c.intrinsics_optimize.reprojection_loss = RobustLoss::Huber { scale: 2.0 };
    c.rig.reprojection_loss = RobustLoss::Huber { scale: 2.0 };
    c.handeye_optimize.reprojection_loss = RobustLoss::Huber { scale: 2.0 };
    c.handeye_optimize.robot_poses = RobotPoseConfig::Refine(RobotPosePrior::new(0.01, 0.002));
})?;
# Ok(())
# }
```

Set `camera.model.sensor` to `SensorKind::Scheimpflug` for a rig of tilted-sensor cameras, or name single cameras in `camera_overrides` to mix lenses (see [Scheimpflug and Laser Rigs](scheimpflug_laser_rigs.md)). The export's `cameras` holds one `CameraParams` per camera.

## Complete Example

```rust,no_run
use vision_calibration::session::CalibrationSession;
use vision_calibration::rig_handeye::*;
use vision_calibration::common::HandeyeSolution;
use vision_calibration::optim::{HandeyeMode, RobustLoss};
# fn main() -> anyhow::Result<()> {
# let rig_dataset_with_robot_poses: RigHandeyeInput = unimplemented!("the observed rig views and robot poses");

let mut session = CalibrationSession::<RigHandeyeProblem>::new();
session.set_input(rig_dataset_with_robot_poses)?;

// Per-camera calibration
step_intrinsics_init_all(&mut session, None)?;
step_intrinsics_optimize_all(&mut session, None)?;

// Rig geometry
step_rig_init(&mut session, None)?;
step_rig_optimize(&mut session, None)?;

// Hand-eye
step_handeye_init(&mut session, None)?;
step_handeye_optimize(&mut session, None)?;

let export = session.export()?;
match export.handeye {
    HandeyeSolution::EyeInHand { gripper_se3_rig, base_se3_target } => {
        println!("gripper_se3_rig: {gripper_se3_rig:?}, base_se3_target: {base_se3_target:?}");
    }
    HandeyeSolution::EyeToHand { rig_se3_base, gripper_se3_target } => {
        println!("rig_se3_base: {rig_se3_base:?}, gripper_se3_target: {gripper_se3_target:?}");
    }
}
println!("Baseline: {:.1} mm",
    export.cam_se3_rig[1].translation.vector.norm() * 1000.0);
println!("Per-camera errors: {:?}", export.per_cam_reproj_errors);
# Ok(())
# }
```

## Gauge Freedom

The system has a gauge freedom: the rig frame origin and the hand-eye transform are coupled. Fixing the reference camera's extrinsics at identity resolves this by defining the rig frame to coincide with camera 0.

## Practical Considerations

All the advice from [Single-Camera Hand-Eye](handeye_workflow.md) applies, plus:

- **All cameras must observe the target** in at least some views for the rig extrinsics to be well-constrained
- **Views where only some cameras see the target** are handled (missing observations are skipped)
- **The hand-eye transform (`gripper_se3_rig`) relates the gripper and the rig frame**, not the gripper and an individual camera. The per-camera offset comes from the rig extrinsics.

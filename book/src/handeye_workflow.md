# Single-Camera Hand-Eye Calibration

Hand-eye calibration estimates the rigid transform between a camera and a robot's gripper (or base). This workflow combines intrinsics calibration with hand-eye estimation in a 4-step pipeline.

![Frames of an eye-in-hand and an eye-to-hand calibration, and the poses between them](img/frames-handeye.svg)

The names are those of the results: `a_se3_b`, $T_{A,B}$ in the formulas, maps
coordinates of frame $B$ into frame $A$.

## Problem Formulation

### Transformation Chain (Eye-in-Hand)

For a camera mounted on the robot gripper:

$$T_{C,T} = T_{C,G} \cdot T_{G,B} \cdot T_{B,T}$$

where:
- $T_{C,G} = T_{\text{handeye}}^{-1}$: gripper to camera (the calibrated hand-eye transform, inverted)
- $T_{G,B} = T_{\text{robot}}^{-1}$: base to gripper (known from robot kinematics, inverted)
- $T_{B,T}$: target to base (the target's pose in the robot base frame, also calibrated)

Equivalently:

$$T_{C,T} = (T_{\text{robot}} \cdot T_{\text{handeye}})^{-1} \cdot T_{B,T}$$

### Eye-to-Hand Variant

For a fixed camera observing a target on the gripper:

$$T_{C,T} = T_{C,B} \cdot T_{B,G} \cdot T_{G,T}$$

where $T_{C,B}$ is the base-to-camera transform and $T_{G,T}$ is the target-to-gripper transform.

### Optimization Objective

Minimize reprojection error across all views, jointly over all parameters:

$$\min_{K, \mathbf{d}, X, T_{B,T}} \sum_{v=1}^{M} \sum_{j=1}^{N_v} \left\| \pi\!\left(K, \mathbf{d}, T_{C,T}^{(v)}, \mathbf{P}_j\right) - \mathbf{p}_{vj} \right\|^2$$

where $T_{C,T}^{(v)}$ depends on the known robot pose for view $v$, the hand-eye transform $X$, and the target pose $T_{B,T}$.

## 4-Step Pipeline

### Step 1: Intrinsics Initialization (`step_intrinsics_init`)

Runs the [Iterative Intrinsics](iterative_intrinsics.md) solver to estimate $K$ and distortion from the calibration board observations, ignoring robot poses entirely.

### Step 2: Intrinsics Optimization (`step_intrinsics_optimize`)

Runs planar intrinsics bundle adjustment to refine $K$, distortion, and per-view camera-to-target poses. This gives accurate per-view poses $T_{C,T}^{(v)}$ needed for hand-eye initialization.

### Step 3: Hand-Eye Initialization (`step_handeye_init`)

Solves the hand-eye and the target pose in closed form with the method of
`handeye_init.method`: Tsai-Lenz by default, or Park-Martin, Daniilidis or
Shah (see [Hand-Eye Linear](handeye_linear.md)):

1. Compute relative motions from robot poses and camera poses
2. Filter pairs by rotation magnitude (reject small rotations)
3. Estimate the hand-eye rotation and translation
4. Estimate $T_{B,T}$: through the first view, or over all views with Shah's
   method, which estimates it together with the hand-eye

The result's `handeye` is a `SingleCamHandeyeSolution` of the configured mode, with both poses set. `step_handeye_init_with_seed` takes a `HandeyeManualInit` instead: `EyeInHand { gripper_se3_cam, base_se3_target }` or `EyeToHand { cam_se3_base, gripper_se3_target }`, each pose optional. Its variant must match `handeye_init.handeye_mode`, or the step returns `Error::InvalidInput` (see [Manual Initialization](manual_init.md#hand-eye-seeds)).

### Step 4: Hand-Eye Optimization (`step_handeye_optimize`)

Joint non-linear optimization of all parameters:

**Parameter blocks**:
- `"cam"` (4D, Euclidean): intrinsics
- `"dist"` (Euclidean): the distortion coefficients of the configured model
  (absent without distortion)
- `"sensor"` (2D, Euclidean): the sensor tilt, for a Scheimpflug camera
- `"handeye"` (7D, SE3): `gripper_se3_cam`, or `cam_se3_base` eye-to-hand
- `"target"` (7D, SE3): `base_se3_target`, or `gripper_se3_target` eye-to-hand

**Residual blocks**: one `ReprojPoint { model, chain: Handeye { .. }, .. }` per observation, `model` being the camera's `CameraModelSpec`.

Without robot-pose refinement the robot poses are **not optimized**: they are
known constants from the robot kinematics (passed as per-residual data).

### Robot Pose Refinement

Robot poses carry errors of their own, usually larger than the corner noise
once projected through the lever arm to the board: 0.05° at 1 m moves the
camera's view by almost a millimetre. Taken as exact, these errors end up in
the camera parameters. `handeye_optimize.robot_poses` set to `refine` (the default) gives every
view an SE(3) correction of its measured pose; `exact` takes the poses as given:

**Additional parameter blocks**: `"robot_delta/v"` (6D, Euclidean se(3)
tangent `[ω, v]`) per view, applied in the gripper frame as
`base_se3_gripper · exp(δ)`: `ω` is the tool's orientation error and `v` its
position error

**Additional residuals**: a zero-mean `Se3TangentPrior` per view, with the
robot's rotation and translation standard deviations `σ_r` (`rot_sigma`) and
`σ_t` (`trans_sigma`), weighed against the corner residuals at their pixel
noise `σ_px`:

$$\mathbf{r}_{\text{prior}} = \sigma_{px} \begin{bmatrix} \boldsymbol{\omega} / \sigma_r \\ \mathbf{v} / \sigma_t \end{bmatrix}$$

The objective is then the maximum-likelihood one, in units of `σ_px²`: a
correction costs as much as the corner evidence it explains away. `σ_px` is
not known in advance, so the solve runs once at 1 px, takes `σ_px` from the
corner residuals and runs again from that solution. Every view's correction
is free; the priors are what tell the corrections apart from a change of the
hand-eye or target pose that would move every view alike.

The priors' standard deviations decide how far the result trusts the robot.
Too loose, and the hand-eye and target standard deviations come out larger
than the data warrants; too tight, and the robot's errors leak into the
camera parameters while the standard deviations come out too small. So by
default (`estimate_sigma` in the `refine` prior) the solve estimates them: `rot_sigma`
and `trans_sigma` (0.5°, 1 mm) are only its starting values. Each prior's
variance factor is the sum of its squared normalized corrections over its
redundancy, `ŝ² = Σ (δₖ/σ)² / Σ (1 − Var(δₖ)/σ²)`, the share of each
correction the corner data do not already determine. `σ` is scaled by `ŝ`
and the solve repeats until both factors are 1. The export reports the
estimate as `robot_refinement.sigma`, the robot's orientation and position error
in this calibration. On synthetic scenes it recovers the simulated error
from a prior ten times too tight or too loose, and the normalized errors of
the hand-eye and target come out with an RMS of 1.02–1.13. Corner noise
correlated within views counts toward the estimate; with
`discount_view_scatter` (off by default) the prior leaves it out as far as
the corrections resolve it, and `robot_refinement.unresolved` names a part of
the estimate that is an upper bound instead ([Limits and Unavailable
Results](uncertainty_limits.md)). With `estimate_sigma` off, the
configured values are taken as the robot's true accuracy.

A correction common to every view looks exactly like a change of the
transform carried by the gripper: the hand-eye in eye-in-hand, the target's
pose in the gripper in eye-to-hand. That transform is therefore known only
as well as the robot's mean error over the views: its rotation's standard
deviation is at least about `σ_r / √views`, its translation's `σ_t / √views`.

## Configuration

Settings are grouped by stage; the shared sub-structs (`IntrinsicsInitConfig`,
`CameraConfig`, `HandeyeInitConfig`, `SolverConfig`, `RobotPoseConfig`) are
reused across every hand-eye problem type:

```rust,ignore
pub struct SingleCamHandeyeConfig {
    // The camera model (any distortion kind, an identity or Scheimpflug
    // sensor) and the parameters its solves hold fixed, named per slot.
    pub camera: CameraConfig, // { model: CameraModelSpec, fix: CameraFix }

    // Per-camera linear-initialization stage settings.
    pub intrinsics_init: IntrinsicsInitConfig,
    // { iterations: usize = 2, fix_k3: bool = true,
    //   hold_fixed_k1_k2: bool = false }; it fits only the
    //   distortion terms the camera's solves estimate

    // Per-camera non-linear refinement (planar bundle adjustment).
    pub intrinsics_optimize: IntrinsicsOptimizeConfig, // { reprojection_loss }

    // Hand-eye linear-initialization stage settings (Tsai-Lenz DLT).
    pub handeye_init: HandeyeInitConfig,
    // { handeye_mode: HandeyeMode, method: HandeyeMethod = TsaiLenz,
    //   min_motion_angle_deg: f64 = 5.0 }

    // Hand-eye bundle adjustment.
    pub handeye_optimize: SingleCamHandeyeOptimizeConfig,
    // { reprojection_loss: RobustLoss = None, robot_poses: RobotPoseConfig }
    // robot_poses: Exact | Refine(RobotPosePrior { rot_sigma, trans_sigma, estimate_sigma,
    //   discount_view_scatter = false }); default Refine
    // JSON: {"kind": "exact"} or {"kind": "refine", "rot_sigma": …, "trans_sigma": …, "estimate_sigma": true}

    // Solver engine, shared by both solve stages.
    pub solver: SolverConfig, // { max_iters, verbosity, backend }

    // The target beyond its points: a transparent cover over the pattern,
    // of a stated thickness. Default: none.
    pub target: TargetConfig, // { cover: Option<TargetCoverSpec> }
}
```

### A Target Behind Glass

A pattern shown on a display or lying under a protective plate is seen
through a refracting layer. State it, and both stages see the corners
through it:

```rust
use vision_calibration::dataset::TargetCoverSpec;
use vision_calibration::single_cam_handeye::SingleCamHandeyeProblem;
use vision_calibration::session::CalibrationSession;
# fn main() -> anyhow::Result<()> {
let mut session = CalibrationSession::<SingleCamHandeyeProblem>::new();

// A 1.5 mm front glass of index 1.5 (the default index).
session.update_config(|c| c.target.cover = Some(TargetCoverSpec::stated(0.0015)))?;

// One camera cannot estimate the thickness: refused when the config is set.
assert!(session
    .update_config(|c| c.target.cover = Some(TargetCoverSpec::estimated(0.0)))
    .is_err());
# Ok(())
# }
```

The robot ties the views together, so the target's poses cannot take the
cover up as they do in a planar calibration: on a synthetic camera with
exact robot poses, leaving a 1.5 mm cover out puts the target 0.67 mm off
along its normal. The thickness is stated, not estimated (measure it, take
it from the display's drawing, or estimate it once with a rig); the export
repeats it as `target_cover`. A manifest states it as `target_cover`.
The default is no cover. The model, the file forms and the limits
are in [A Target Behind Glass](target_cover.md).

## Input Format

Each view is a `View<RobotPoseMeta>` (aliased as `SingleCamHandeyeView`); `RobotPoseMeta` is in `vision_calibration::common`, shared with the rig hand-eye workflows:

```rust,ignore
pub struct RobotPoseMeta {
    pub base_se3_gripper: Iso3,  // Robot pose (from kinematics)
}

// Type alias
pub type SingleCamHandeyeView = View<RobotPoseMeta>;
// Where View<Meta> has fields: obs: CorrespondenceView, meta: Meta
```

## Mounting Modes

Poses follow the `frame_se3_frame` naming: `base_se3_gripper` reads "gripper pose expressed in the base frame" ($T_{B,G}$). The unknowns are named the same way. The mounting mode is `HandeyeInitConfig::handeye_mode`:

- `HandeyeMode::EyeInHand` (the default): the camera rides on the gripper and observes a **fixed** target. The calibration solves for `gripper_se3_cam` ($T_{G,C}$) and `base_se3_target` ($T_{B,T}$).
- `HandeyeMode::EyeToHand`: the camera is fixed in the scene and observes a target **mounted on the gripper**. The calibration solves for `cam_se3_base` ($T_{C,B}$) and `gripper_se3_target` ($T_{G,T}$).

The export's four pose fields are mutually exclusive by mode: the active mode fills its pair and leaves the other pair `None`.

To switch to eye-to-hand:

```rust
use vision_calibration::optim::HandeyeMode;
use vision_calibration::session::CalibrationSession;
use vision_calibration::single_cam_handeye::{SingleCamHandeyeConfig, SingleCamHandeyeProblem};
# fn main() -> anyhow::Result<()> {
# let mut session = CalibrationSession::<SingleCamHandeyeProblem>::new();

let mut config = SingleCamHandeyeConfig::default();
config.handeye_init.handeye_mode = HandeyeMode::EyeToHand;
session.set_config(config)?;
# Ok(())
# }
```

In eye-to-hand mode the pixel-to-3D chain for a fixed camera observing a gripper-mounted target composes as $T_{C,T} = T_{C,B} \cdot T_{B,G} \cdot T_{G,T}$, the identity `step_handeye_init_with_seed` closes through the first view when only one of `cam_se3_base` and `gripper_se3_target` is seeded (see [Manual Initialization](manual_init.md#hand-eye-seeds)).

## Complete Example

```rust,no_run
use vision_calibration::session::CalibrationSession;
use vision_calibration::single_cam_handeye::*;
# fn main() -> anyhow::Result<()> {
# fn load_views() -> Vec<SingleCamHandeyeView> { unimplemented!("load data") }

let views: Vec<SingleCamHandeyeView> = load_views();
let input = SingleCamHandeyeInput::new(views)?;

let mut session = CalibrationSession::<SingleCamHandeyeProblem>::new();
session.set_input(input)?;

step_intrinsics_init(&mut session, None)?;
step_intrinsics_optimize(&mut session, None)?;
step_handeye_init(&mut session, None)?;
step_handeye_optimize(&mut session, None)?;

let export = session.export()?;
println!("Camera: {:?}", export.camera); // CameraParams, in the configured model
println!("Hand-eye and target: {:?}", export.handeye);
println!("Reprojection error: {:.4} px", export.mean_reproj_error);
# Ok(())
# }
```

### Reading the Export

```rust,no_run
use vision_calibration::single_cam_handeye::{SingleCamHandeyeExport, SingleCamHandeyeSolution};
# fn main() {
# let export: SingleCamHandeyeExport = unimplemented!("a hand-eye calibration's export");

match export.handeye {
    SingleCamHandeyeSolution::EyeInHand { gripper_se3_cam, base_se3_target } => {
        // gripper_se3_cam: T_G_C, base_se3_target: T_B_T
    }
    SingleCamHandeyeSolution::EyeToHand { cam_se3_base, gripper_se3_target } => {
        // cam_se3_base: T_C_B, gripper_se3_target: T_G_T
    }
}
# }
```

`export.handeye` holds exactly the two poses of the mode, so an export cannot carry the wrong pose for its mode. In JSON it is the `handeye` object, tagged by `mode`:

```json
"handeye": {
  "mode": "eye_in_hand",
  "gripper_se3_cam": { "rotation": [0, 0, 0, 1], "translation": [0.05, 0, 0.1] },
  "base_se3_target":    { "rotation": [0, 0, 0, 1], "translation": [0, 0, 1] }
}
```

In Python, `result.handeye` is a `CameraEyeInHand` or a `CameraEyeToHand`, and `result.handeye.mode` names the mode.

`export.camera` is the calibrated camera (`CameraParams`) in the configured model, `export.robot_refinement` the per-view robot-pose corrections (`deltas`), the corrected robot poses themselves (`corrected_base_se3_gripper`, each view's `base_se3_gripper · exp(δ)`: the poses the solved hand-eye chain goes through, ready to use without applying the corrections) and the robot error they were weighed with (`sigma`, with `unresolved` naming any part of an estimate that is an upper bound under `discount_view_scatter`) when refinement is on, and `export.diagnostics.per_feature_residuals` the per-corner reprojection records (see [Per-Feature Residuals](per_feature_residuals.md)).

The `SingleCamHandeyeInput::new` constructor rejects an empty set of views and any view with fewer than 4 correspondences (the minimum for a homography). Each stage has a `*_with_seed` sibling and a typed step result (`IntrinsicsInitResult`, `HandeyeOptimizeResult`, ...); see [Seeding with Prior Knowledge](manual_init.md).

### From a Dataset Manifest

Instead of assembling the views by hand, a manifest with `topology = "single_cam_handeye"` describes where the images, the target and the robot-pose file live. `vision_calibration::dataset_runner::build_single_cam_handeye_input` runs the (cached) corner detection and returns the `SingleCamHandeyeInput`; see [The Dataset Manifest](manifest.md).

## Camera Models

The camera model is the config's `camera.model`: any distortion kind
(Brown-Conrady by default, rational, thin-prism, division, or none) and an
identity or Scheimpflug sensor. The intrinsics stage dispatches on it like
[Planar Intrinsics](planar_intrinsics.md): Zhang's method embedded into the
model's distortion, and for a tilted sensor the linear tilt sweep followed by
the staged tilt multi-start. A known tilt goes in the intrinsics manual-init
`sensor` seed (`step_intrinsics_init_with_seed`): it replaces the linear tilt
sweep, and the intrinsics solve starts from it, within bounds around it (see
[Manual Initialization](manual_init.md)). A tilt seed for an untilted camera
must be zero. `camera.fix` names the parameters both solves hold.

## Practical Considerations

- **Rotation diversity** is critical for Tsai-Lenz initialization. Include rotations around at least 2 axes.
- **5-10 views minimum**, with 10-20 recommended for robustness.
- **Robot accuracy**: If the robot's reported poses have errors > 1mm or > 0.1°, enable robot pose refinement.
- **Initialization failure**: If Tsai-Lenz produces a poor estimate (large reprojection error after optimization), the most likely cause is insufficient rotation diversity.

> **OpenCV equivalence**: `cv::calibrateHandEye` provides the linear initialization step. calibration-rs adds joint non-linear refinement and optional robot pose correction.

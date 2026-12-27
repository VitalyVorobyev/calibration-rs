# Planar Intrinsics Calibration

This is the most common calibration workflow: estimate camera intrinsics and lens distortion from multiple views of a planar calibration board. It combines Zhang's linear initialization with Levenberg-Marquardt bundle adjustment.

![Calibration Studio showing a chessboard image with an arrow at every corner: the reprojection error of the calibrated camera](img/studio-residuals.png)

*The reprojection errors a calibration minimizes, on one view of OpenCV's stereo sample (Apache-2.0): each arrow points from the observed corner, along observed − projected, magnified.*

## Problem Formulation

**Parameters**:
- Intrinsics: $K = (f_x, f_y, c_x, c_y)$ — 4 scalars
- Distortion: $\mathbf{d} = (k_1, k_2, k_3, p_1, p_2)$ — 5 scalars
- Per-view poses: $\{T_v\}_{v=1}^M$ — $M$ SE(3) transforms (6 DOF each)

**Total**: $9 + 6M$ parameters.

**Observations**: For each view $v$ and board point $j$:
- Known 3D position $\mathbf{P}_j$ (on the board, at $Z = 0$)
- Observed pixel $\mathbf{p}_{vj}$

**Objective**: Minimize total reprojection error:

$$\min_{K, \mathbf{d}, \{T_v\}} \sum_{v=1}^{M} \sum_{j=1}^{N_v} \left\| \pi(K, \mathbf{d}, T_v, \mathbf{P}_j) - \mathbf{p}_{vj} \right\|^2$$

where $\pi$ is the full camera projection pipeline: SE(3) transform → pinhole → distortion → intrinsics.

With robust loss $\rho$:

$$\min_{K, \mathbf{d}, \{T_v\}} \sum_{v=1}^{M} \sum_{j=1}^{N_v} \rho\left( \left\| \pi(K, \mathbf{d}, T_v, \mathbf{P}_j) - \mathbf{p}_{vj} \right\|^2 \right)$$

with $\rho$ acting on the squared residual norm, as in [Robust Loss Functions](robust_loss.md).

## Two-Step Pipeline

### Step 1: Linear Initialization (`step_init`)

1. **Homographies**: Compute $H_v$ for each view via DLT (from board points at $Z = 0$ to observed pixels)
2. **Intrinsics**: Estimate $K$ from homographies using Zhang's method, iteratively refined with distortion estimation (see [Iterative Intrinsics](iterative_intrinsics.md))
3. **Distortion**: Estimate $(k_1, k_2, p_1, p_2)$ from homography residuals (see [Distortion Fit](distortion_fit.md))
4. **Poses**: Decompose each homography to recover $T_v$ (see [Pose from Homography](planar_pose.md))

After initialization, intrinsics are typically within 10-40% of the true values.

### Step 2: Non-Linear Refinement (`step_optimize`)

Constructs the optimization problem as IR:

- **Parameter blocks**: `"cam"` (4D, Euclidean), `"dist"` (the distortion model's coefficients, Euclidean; absent for no distortion), `"sensor"` (`tilt_x, tilt_y`, Scheimpflug sensor only), `"pose/0"`...`"pose/M-1"` (7D, SE3)
- **Residual blocks**: One `ReprojPoint { model, chain: SinglePose, pw, uv, sqrt_info }` per observation (2D residual), where `model` is the configured `CameraModelSpec` (pinhole with Brown-Conrady by default) and `sqrt_info` is the identity, or the whitening of the point's stated covariance (see the [Factor Catalog](factor_catalog.md))
- **Solver**: the Levenberg–Marquardt loop on the backend `solver.backend` selects (`tiny_solver` by default; see [Solver Backends](solver_backends.md))

After optimization, expect <2% intrinsics error and <1 px mean reprojection error.

## Configuration

`intrinsics_init` and `solver` are shared sub-structs reused by every
intrinsics-bearing problem type; `camera` names the camera model and its fixed
parameters:

```rust,ignore
pub struct PlanarIntrinsicsConfig {
    // The camera model and the parameters held fixed.
    pub camera: CameraConfig,
    // { model: CameraModelSpec { projection, distortion, sensor },
    //   fix: CameraFix { intrinsics, projection, distortion, sensor } }

    // Linear-initialization stage settings.
    pub intrinsics_init: IntrinsicsInitConfig,
    // { iterations: usize = 2, fix_k3: bool = true,
    //   hold_fixed_k1_k2: bool = false }; it fits only the
    //   distortion terms the camera's solves estimate

    // Non-linear refinement stage.
    pub optimize: PlanarOptimizeConfig,
    // { reprojection_loss: RobustLoss = None,   // robust loss on the corners
    //   fix_poses: Vec<usize> = [] }            // view poses held fixed

    // Solver engine.
    pub solver: SolverConfig,
    // { max_iters: usize = 120, verbosity: usize = 0, backend: SolverBackend }

    // The target beyond its points. Default: the pattern seen directly.
    pub target: TargetConfig,
    // { cover: Option<TargetCoverSpec>,       // a transparent layer over the pattern
    //   blur_shift: Option<BlurShiftConfig> } // feature centres that move with blur
}
```

`target` is for a pattern behind glass, such as a display's front
([A Target Behind Glass](target_cover.md); one camera takes the thickness as
stated), and for feature centres that move with blur
([Feature Centres That Move With Blur](blur_shift.md)).

`solver.max_iters` is sized for a tilted sensor's tilt valley; the solver stops
at convergence, so the cap only bounds runs that do not converge.

### Camera Model

`camera.model` names one kind per slot. The default is a pinhole projection,
Brown-Conrady distortion and an identity (untilted) sensor.

`camera.model.distortion` selects the lens model that is fitted: Brown-Conrady (default), rational (`Rational8`), thin-prism (`ThinPrism9`), division (`Division1`) or none.

```rust
use vision_calibration::core::DistortionKind;
# use vision_calibration::planar_intrinsics::PlanarIntrinsicsProblem;
# use vision_calibration::session::CalibrationSession;
# fn main() -> anyhow::Result<()> {
# let mut session = CalibrationSession::<PlanarIntrinsicsProblem>::new();

session.update_config(|c| c.camera.model.distortion = DistortionKind::Rational8)?;
# Ok(())
# }
```

`camera.fix` lists, per slot (`intrinsics`, `distortion`, `sensor`), the parameter names held fixed during the non-linear solve; a slot left `None` keeps the model's default (`k3` for Brown-Conrady). The models, their packed layouts, the defaults and when a richer model helps are in [Choosing a Distortion Model](distortion_selection.md).

`camera.model.sensor = SensorKind::Scheimpflug` calibrates a tilted sensor
as well; see [Tilted (Scheimpflug) Sensor](#tilted-scheimpflug-sensor) below.

## Tilted (Scheimpflug) Sensor

With `camera.model.sensor = SensorKind::Scheimpflug` the same workflow also
estimates the sensor tilt `tilt_x, tilt_y` (radians). The tilt trades off
against the principal point and radial distortion, so the sensor changes three
defaults and both steps:

- The default fix list leaves only the low-order radial terms free.
- The linear stage holds the tangential terms while the tilt is
  estimated: a free tangential term is ill-posed next to the tilt there.
- A free tilt needs a lens distortion to determine it: without distortion a
  tilted camera is exactly a pinhole with a shifted principal point and
  rotated poses, from any views. A Scheimpflug sensor with
  `DistortionKind::None` and a free tilt is a configuration error, in every
  workflow; with every distortion term held, the optimize step refuses the
  tilt before solving when the held values are zero (held at known non-zero
  values, they determine it). The ways out: free a radial term (`k1`), or
  hold the tilt (`fix.sensor = ["tilt_x", "tilt_y"]`).

`step_init_with_seed` takes an optional `sensor` seed in `IntrinsicsManualInit`
(a typed error for an untilted camera). With a **seeded tilt** — the nominal
mount angle, plus a coarse focal — `step_optimize` trusts that basin: it sweeps
the leading radial coefficient over `{0, -0.20, -0.40}` with intrinsics and
tilt held, then runs a joint solve bounded around the seed (focals
`[0.75, 1.5]×`, principal point `±0.15·f`, tilt `±0.35` rad: a mount's
nominal tilt can be off by more than 0.1 rad). A single camera's views
often pin the tilt poorly, as it trades with the principal point; the
result's covariance shows it, and a rig's joint solve (`refine_sensor`)
determines it far better. Without a tilt
seed (**cold start**, experimental) it runs a staged multi-start: a cheap
tilt sweep with the principal point frozen, a refine of the winning basin,
and a bounded joint refine. Either way a parameter `camera.fix` holds keeps
its initial value: a held `k1` (or `lambda`) is not swept, a held `k2` stays
out of the radial pre-fit, and a held tilt component is not swept. The init
log warns when the intrinsics are not seeded, because a from-scratch start
can settle in a wrong tilt/focal basin.

```rust,no_run
use vision_calibration::common::IntrinsicsManualInit;
use vision_calibration::core::{FxFyCxCy, PlanarDataset, ScheimpflugParams, SensorKind};
use vision_calibration::planar_intrinsics::{
    PlanarIntrinsicsConfig, PlanarIntrinsicsProblem, step_init_with_seed, step_optimize,
};
use vision_calibration::session::CalibrationSession;
# fn main() -> anyhow::Result<()> {
# let dataset: PlanarDataset = unimplemented!("the observed views");

let mut config = PlanarIntrinsicsConfig::default();
config.camera.model.sensor = SensorKind::Scheimpflug;
let mut session = CalibrationSession::<PlanarIntrinsicsProblem>::new();
session.set_config(config)?;
session.set_input(dataset)?;

let mut seed = IntrinsicsManualInit::default();
seed.intrinsics = Some(FxFyCxCy { fx: 1050.0, fy: 1050.0, cx: 360.0, cy: 270.0 });
seed.sensor = Some(ScheimpflugParams { tilt_x: -0.087, tilt_y: 0.0 }); // nominal mount tilt
step_init_with_seed(&mut session, seed, None)?;
step_optimize(&mut session, None)?;
# Ok(())
# }
```

The export is the same `PlanarIntrinsicsExport`; `camera.sensor` holds
the calibrated tilt and the covariance reports `tilt_x ± σ`. A device spec
derives the seed with `device_seed::scheimpflug_seed`.

## Complete Example

```rust,no_run
use vision_calibration::core::PlanarDataset;
use vision_calibration::optim::RobustLoss;
use vision_calibration::session::CalibrationSession;
use vision_calibration::planar_intrinsics::{PlanarIntrinsicsProblem, step_init, step_optimize};
# fn main() -> anyhow::Result<()> {
# let dataset: PlanarDataset = unimplemented!("the observed views");

let mut session = CalibrationSession::<PlanarIntrinsicsProblem>::new();
session.set_input(dataset)?;

// Optional: customize configuration
session.update_config(|c| {
    c.solver.max_iters = 80;
    c.optimize.reprojection_loss = RobustLoss::Huber { scale: 2.0 };
})?;

// Run pipeline
// Inspect initialization
let init = step_init(&mut session, None)?;
println!("Init fx={:.1}, fy={:.1}", init.camera.intrinsics.fx, init.camera.intrinsics.fy);

step_optimize(&mut session, None)?;

// Export results
let export = session.export()?;
let k = export.camera.intrinsics;
println!("Final fx={:.1}, fy={:.1}", k.fx, k.fy);
println!("Reprojection error: {:.4} px", export.mean_reproj_error);
# Ok(())
# }
```

## Filtering (Optional Step)

After optimization, views or individual observations with high reprojection error can be filtered out:

```rust,no_run
use vision_calibration::planar_intrinsics::{
    IntrinsicsFilterOptions, PlanarIntrinsicsProblem, step_filter, step_init, step_optimize,
};
use vision_calibration::session::CalibrationSession;
# fn main() -> anyhow::Result<()> {
# let mut session = CalibrationSession::<PlanarIntrinsicsProblem>::new();

let mut filter_opts = IntrinsicsFilterOptions::default();
filter_opts.max_reproj_error = 2.0;      // Remove observations > 2 px
filter_opts.min_points_per_view = 10;    // Minimum points to keep a view
filter_opts.remove_sparse_views = true;  // Drop views below threshold
let filtered = step_filter(&mut session, Some(filter_opts))?;
println!(
    "removed {} points and views {:?}; kept {} points in {} views",
    filtered.points_removed, filtered.views_removed, filtered.points_kept, filtered.views_kept
);

// Filtering edits the input, which clears the computed state: run both steps again
step_init(&mut session, None)?;
step_optimize(&mut session, None)?;

// Or, in one call: run_calibration_with_filtering(&mut session, Some(filter_opts))?
# Ok(())
# }
```

> **OpenCV equivalence**: `cv::calibrateCamera` performs both initialization and optimization internally. calibration-rs separates these steps for inspection and customization.

## Accuracy Expectations

| Stage | Intrinsics error | Reprojection error |
|-------|-----------------|-------------------|
| After `step_init` | 10-40% | Not computed |
| After `step_optimize` | <2% | <1 px mean |
| After filtering + re-optimize | <1% | <0.5 px mean |

## Input Requirements

- **Minimum 3 views** (for Zhang's closed form)
- **Minimum 4 points per view** (for homography estimation)
- **View diversity**: Views should include rotation around both axes and vary in distance
- **Board coverage**: Points should span the full image area for good distortion estimation

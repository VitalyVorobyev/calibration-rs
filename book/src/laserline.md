# Laserline Device Calibration

Laserline calibration jointly estimates camera parameters and a laser plane from observations of both a calibration board and laser line projections on the board. This is used in laser triangulation systems where a camera and laser are rigidly mounted together.

![The frames of a camera and a laser: cam_se3_target maps the target into the camera frame, and the laser plane is given in the camera frame](img/frames-laser.svg)

## Problem Formulation

### Parameters

- Camera intrinsics: $K = (f_x, f_y, c_x, c_y)$
- Distortion: the coefficients of the configured model, e.g.
  $\mathbf{d} = (k_1, k_2, k_3, p_1, p_2)$ for Brown-Conrady
- Sensor tilt: $(\tau_x, \tau_y)$ (Scheimpflug cameras only)
- Per-view poses: $\{T_v\}$ (target-to-camera SE(3))
- Laser plane: normal $\hat{\mathbf{n}} \in S^2$, distance $d \in \mathbb{R}$

### Observations

Each view provides two types of observations:

1. **Calibration points**: 2D-3D correspondences from the chessboard (same as planar intrinsics)
2. **Laser pixels**: 2D pixel positions where the laser line appears on the target

The input is a `LaserlineDataset` (the problem's `LaserlineDeviceInput`): its
`views`, each a `LaserlineView` pairing the correspondences with the
`LaserlineMeta` laser pixels. `LaserlineDataset::new(views)` rejects an empty
list, a view with fewer than four correspondences, and a view without laser
pixels or with laser weights that do not match them. In JSON it is
`{"views": [{"obs": …, "meta": {"laser_pixels": …}}, …]}`.

### Objective

The cost function has two terms:

$$F = w_c \sum_{\text{calib}} \rho_c\left(\| \pi(K, \mathbf{d}, S, T_v, \mathbf{P}_j) - \mathbf{p}_{vj} \|\right) + w_l \sum_{\text{laser}} \rho_l\left( r_{\text{laser}}(\cdot) \right)$$

where $w_c, w_l$ are weights, $\rho_c, \rho_l$ are (possibly different) robust loss functions, and $r_{\text{laser}}$ is the laser residual.

## Laser Residual Types

Two approaches are implemented for the laser residual, selectable via configuration.

### PointToPlane (3D Distance)

**Algorithm**:
1. Undistort laser pixel to normalized coordinates
2. Back-project to a ray in camera frame
3. Intersect the ray with the target plane (at $Z_{\text{target}} = 0$, transformed by pose $T_v$) to get a 3D point $\mathbf{P}_c$
4. Compute signed distance from $\mathbf{P}_c$ to the laser plane:

$$r = \sqrt{w} \cdot (\hat{\mathbf{n}}^T \mathbf{P}_c + d)$$

**Residual dimension**: 1 (meters)

### LineDistNormalized (2D Line Distance) — Default

**Algorithm**:
1. Compute the 3D intersection line of the laser plane and the target plane (in camera frame)
2. Project this 3D line onto the $Z = 1$ normalized camera plane
3. Undistort the laser pixel to normalized coordinates (done once, not per-iteration)
4. Measure the perpendicular distance from the undistorted pixel to the projected line
5. Scale by $\sqrt{f_x \cdot f_y}$ for pixel-comparable units:

$$r = \sqrt{w} \cdot d_\perp \cdot \sqrt{f_x f_y}$$

**Residual dimension**: 1 (effective pixels)

### Comparison

| Property | PointToPlane | LineDistNormalized |
|----------|--------------|--------------------|
| Residual units | meters | pixels |
| Undistortion | Per-iteration | Once per pixel |
| Geometry | Ray-plane intersection | 2D line distance |
| Speed | Slower | Faster |
| Recommended | Alternative | **Default** |

Both approaches yield similar accuracy in practice (<6% intrinsics error, <5° plane normal error in synthetic tests).

## Derivation: Line-Distance Residual

### Plane-Plane Intersection Line

The laser plane $\hat{\mathbf{n}}^T \mathbf{P} + d = 0$ and the target plane $\hat{\mathbf{m}}^T \mathbf{P} = e$ (derived from pose $T_v$) intersect in a 3D line with:

$$\text{direction: } \hat{\mathbf{l}} = \hat{\mathbf{n}} \times \hat{\mathbf{m}}$$

$$\text{origin: solved from } \begin{bmatrix} \hat{\mathbf{n}}^T \\ \hat{\mathbf{m}}^T \end{bmatrix} \mathbf{P}_0 = \begin{bmatrix} -d \\ e \end{bmatrix}$$

### Projection onto Normalized Plane

Project the 3D line to the $Z = 1$ plane:

$$\mathbf{p}_0 = \text{point on line at } Z = 1$$
$$\hat{\mathbf{d}}_{\text{2D}} = \text{direction projected to } Z = 1 \text{ plane}$$

### Perpendicular Distance

For an undistorted pixel $\mathbf{q}$ in normalized coordinates, the perpendicular distance to the 2D line is:

$$d_\perp = \frac{|(\mathbf{q} - \mathbf{p}_0) \times \hat{\mathbf{d}}_{\text{2D}}|}{|\hat{\mathbf{d}}_{\text{2D}}|}$$

## Configuration

`intrinsics_init` and `solver` are the shared sub-structs, `camera` the camera model
and its fixed parameters (as in [Planar Intrinsics](planar_intrinsics.md)),
and `optimize` groups the laser-specific bundle-adjustment settings:

```rust,ignore
pub struct LaserlineDeviceConfig {
    // Per-camera linear-initialization stage settings.
    pub intrinsics_init: IntrinsicsInitConfig,
    // { iterations: usize = 2, fix_k3: bool = true,
    //   hold_fixed_k1_k2: bool = false }; it fits only the
    //   distortion terms the bundle adjustment estimates

    // The camera model (any distortion kind, an identity or Scheimpflug
    // sensor) and the parameters the bundle adjustment holds fixed, named per
    // slot; a slot left out keeps the model's default (`k3` for Brown-Conrady;
    // everything but the low-order radial terms under a Scheimpflug sensor).
    pub camera: CameraConfig, // { model: CameraModelSpec, fix: CameraFix }

    // Solver engine: engine settings only; the robust losses are in `optimize`.
    pub solver: SolverConfig, // { max_iters: usize = 50, verbosity: usize = 0, backend }

    // Bundle-adjustment options.
    pub optimize: DeviceOptimizeConfig,

    // The target beyond its points: a transparent cover of a stated thickness
    // over the pattern, with where the laser line scatters on it
    // (`cover.laser_scatter`: `cover_top` or `pattern`). Default: none.
    pub target: TargetConfig,

    // The apex of the laser's fan in the camera frame, metres. Required for a
    // line that scatters on the pattern under a cover, unused otherwise.
    pub laser_apex: Option<[f64; 3]>,
}

pub struct DeviceOptimizeConfig {
    pub reprojection_loss: RobustLoss, // Corner residuals. Default: Huber { scale: 1.0 }
    pub laser_loss: RobustLoss,        // Laser residuals. Default: Huber { scale: 1.0 }, in the residual's unit
    pub reprojection_weight: f64,      // Weight for corner residuals (default: 1.0)
    pub laser_weight: f64,             // Weight for laser residuals (default: 1.0)
    pub fix_poses: Vec<usize>,         // Default: empty (each pose is set by its own corners)
    pub fix_plane: bool,
    pub laser_residual_type: LaserlineResidualType, // Default: LineDistNormalized
}
```

The line-distance residual needs a projection that keeps lines straight
(the pinhole); the configuration is checked before the solve.

A target behind a transparent cover (a display's front glass, a protective
plate) needs `target.cover`, and the cover must say where the laser line
scatters: on its top surface, or on the pattern under it, which also needs
`laser_apex`. The choice moves the fitted plane by more than a tenth of the
cover's thickness; [A Target Behind Glass](target_cover.md#laser-lines-on-a-covered-target)
has the model and how to tell the two apart, and
[A Laser Rig on a Covered Target](covered_laser_rig.md) the whole procedure for
a rig. One camera takes the thickness as stated:

```rust
use vision_calibration::dataset::{LaserScatter, TargetCoverSpec};
use vision_calibration::laserline_device::LaserlineDeviceProblem;
use vision_calibration::session::CalibrationSession;
# fn main() -> anyhow::Result<()> {
let mut session = CalibrationSession::<LaserlineDeviceProblem>::new();

// A 1.5 mm clear front glass; the line scatters on the pattern under it.
let cover = TargetCoverSpec::stated(0.0015).with_laser_scatter(LaserScatter::Pattern);

// The pattern needs the apex of the laser's fan: refused without it.
assert!(session
    .update_config(|c| c.target.cover = Some(cover.clone()))
    .is_err());

session.update_config(|c| {
    c.target.cover = Some(cover);
    // The laser's exit window in the camera frame, metres (here 50 mm below
    // the lens), from the device's mechanical design.
    c.laser_apex = Some([0.0, 0.05, 0.0]);
})?;
# Ok(())
# }
```

The export repeats the cover and the surface as `target_cover` and
`laser_scatter`. Without `target.cover` the line is taken on the pattern
itself, seen directly.

The two robust losses are independent: `reprojection_loss` applies to the
target corners, `laser_loss` to the laser residuals, each in its own unit. The
initial camera-only tilt solve of a Scheimpflug sensor started from scratch is
plain least squares; the losses apply from the bundle adjustment on (see
[Robust Loss Functions](robust_loss.md)).

### Weight Balancing

Since calibration residuals (in pixels) and laser residuals may have different scales, the weights allow balancing their relative influence. A common starting point is `reprojection_weight = 1.0` and `laser_weight = 1.0`, adjusting if one term dominates.

## Complete Example

```rust,no_run
use vision_calibration::session::CalibrationSession;
use vision_calibration::laserline_device::*;
# fn main() -> anyhow::Result<()> {
# let views: Vec<LaserlineView> = unimplemented!("the observed views");

let mut session = CalibrationSession::<LaserlineDeviceProblem>::new();
session.set_input(LaserlineDataset::new(views)?)?;

run_calibration(&mut session)?;

let export = session.export()?;
println!("Plane normal: {:?}", export.laser_plane.normal());
println!("Plane distance: {:.4}", export.laser_plane.distance());
println!("Reprojection error: {:.4} px", export.mean_reproj_error);
println!("Laser error: {:.4}", export.stats.mean_laser_error);

// The plane's uncertainty, from corner and laser residuals together.
if let Some(cov) = export.uncertainty.covariance() {
    println!("Plane distance σ: {:.2e} m", cov.std_dev("plane.d").unwrap());
}
# Ok(())
# }
```

`export.camera` is the calibrated camera in its model
(`CameraParams`), `export.cam_se3_target` the per-view target poses and
`export.laser_plane` the laser plane in the camera frame. The export's `uncertainty` covers the camera's free
parameters (intrinsics, distortion and, for a tilted sensor, the tilt) and the
laser plane (`plane.nx`, `plane.ny`, `plane.nz`, `plane.d`, in the camera
frame), with each view's target pose as a per-view block; see
[Parameter Uncertainty](uncertainty.md). The rig laserline result labels
each camera's plane `cam<i>.plane.nx` … and lists, in front of them, the
upstream calibration's camera parameters and extrinsics when the upstream
carries its covariance; the joint rig hand-eye laserline result adds the
planes to the rig hand-eye labels.

## Scheimpflug Support

Laser profilers usually tilt their sensor. Select it in the camera model:

```rust
use vision_calibration::common::config::CameraConfig;
use vision_calibration::core::{CameraModelSpec, DistortionKind, SensorKind};
use vision_calibration::laserline_device::LaserlineDeviceConfig;

let mut config = LaserlineDeviceConfig::default();
config.camera = CameraConfig::new(CameraModelSpec::pinhole(
    DistortionKind::BrownConrady5,
    SensorKind::Scheimpflug,
));
```

A laser profiler's mount tilt is a hardware property, measured separately,
so the device holds it by default: give it in the manual-init `sensor` seed
(`step_init_with_seed`; zero when unseeded), and the camera initializes as an
untilted one with the tilt attached. To estimate the tilt instead, list the
sensor parameters to hold explicitly: `camera.fix.sensor = Some(vec![])`
refines both angles. Without a seed, `step_init` then estimates the tilt with
the linear tilt sweep and refines the camera alone through the staged tilt
multi-start before it fits the laser plane, because a cold `tilt = 0` start
falls into the tilt / principal-point / distortion degeneracy. A tilt seed for
an untilted camera must be zero.

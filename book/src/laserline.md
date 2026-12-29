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
    // line that scatters on the pattern under a cover and for a bend, unused
    // otherwise.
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
    pub estimate_bend: bool,           // The bend of the laser's sheet, below. Default: false
    pub estimate_shape: bool,          // Its shape beyond the bend, below. Default: false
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

## A Bent Laser Sheet

A line laser's light is a plane only if the beam meets the line-forming lens at
a right angle. Otherwise the lens spreads it over a very flat cone, and the
line on a flat target is an arc: on one sensor with six lasers the sheets left
their planes by up to 0.1 mm at the ends of the line, which was up to 0.2 mm of
height. `optimize.estimate_bend` estimates this **bend**, one more number per
laser.

With the plane $\hat{\mathbf{n}}^T \mathbf{p} + d = 0$, the foot $\mathbf{a}$ on
it of the laser's apex and $\mathbf{q} = \mathbf{p} - \mathbf{a}$, a point of the
sheet satisfies

$$\hat{\mathbf{n}}^T \mathbf{p} + d = \kappa \left( |\mathbf{q}| - \mathbf{g}^T \mathbf{q} \right)$$

This is a circular cone with its tip at $\mathbf{a}$. $\kappa$ is the bend, in
radians. $\mathbf{g}$ is a fixed vector in the plane, not an estimate: it is
chosen so that the plane is the one closest to the sheet over the laser
points. The result's plane is therefore nearly the plane a fit without the bend
gives.

### When to use it

When the laser's line on a flat target is an arc in the same direction in
every view, after the lens distortion is taken out: the laser residuals along
a line then have the same bowl shape in all views of one camera. It needs:

- **the laser's apex** (`laser_apex`, for a rig `laser_apexes_cam`) in the
  camera frame, also on a target without a cover. A few millimetres of accuracy
  are plenty: 5 mm of error moved the measured points by 1 µm at a bend of
  10 mrad.
- **a fan wide enough**, seen from the apex: the lines of a narrow fan do not
  tell a bend from a tilt of the plane. On synthetic rigs at 0.3 px of noise and
  8 views, fans 6° wide were always refused, the first accepted ones were 10° to
  12° wide, and 14° always served. Less noise and more views allow a narrower
  fan. A camera that is refused is an error with the uncertainty its bend would
  have, never silently a plane. The option holds for all cameras of a rig, so
  one such camera needs a longer line, or the whole rig is fitted with planes.

`fix_plane` cannot be combined with it, and the joint rig hand-eye laserline
workflow does not support it.

```rust
use vision_calibration::laserline_device::LaserlineDeviceProblem;
use vision_calibration::session::CalibrationSession;
# fn main() -> anyhow::Result<()> {
let mut session = CalibrationSession::<LaserlineDeviceProblem>::new();

// The bend needs the apex of the laser's fan: refused without it.
assert!(session.update_config(|c| c.optimize.estimate_bend = true).is_err());

session.update_config(|c| {
    c.optimize.estimate_bend = true;
    c.laser_apex = Some([0.0, 0.05, 0.0]);
})?;
# Ok(())
# }
```

### Where it holds

The bend, like the plane, is known where the calibration's lines were: inside
the part of the fan and the range of distances they covered. **Outside the fan it is
worse than the plane**, because its error grows with the square of the angle and
the plane's only in proportion. On a synthetic flat sheet, calibrated from lines
over a fan of 12° at 0.3 px and 8 views, the median error 0.2 m from the apex
was:

| Angle from the fan's middle | Plane | With the bend |
|---|---:|---:|
| 6°, the end of the lines | 4–6 µm | 7–8 µm |
| 14.5° | 8–10 µm | 34–42 µm |
| 29° | 16–17 µm | 144–175 µm |

So let the calibration's lines cover the whole part of the fan you measure with.

### Lines partly on another surface

On a display with a clear cover, a part of a line may not lie on the pattern:
near the laser's mirror direction the light scattered at the cover's top
outshines the pattern's line, and the extractor finds a mix of the two; a frame
around the display carries a line of its own. The mix is off by a pixel or less,
where the default Huber loss of 1 px still lets it pull. With the bend, use a
loss that ignores such points:

```json
"estimate_bend": true,
"laser_loss": { "kind": "arctan", "scale": 0.09 }
```

The scale of the arctan loss is in the **squared** unit of the residual
([Robust Loss Functions](robust_loss.md)): 0.09 px² starts to ignore points at
about 0.3 px from the sheet's line. Set that distance to a few times the scatter of
your good points. On the six-laser sensor 0.03, 0.09 and 0.25 px², that is 0.17 to
0.5 px, gave nearly the same result.

There the sheets were calibrated on 16 tilted views, some with such sections, and
compared with sheets from 4 views without any (root mean square distance along
the lines, five captures):

| Line extractor | Huber, 1 px | Arctan, 0.09 px² |
|---|---:|---:|
| Drops the dim parts of a line | 89 µm | 59 µm |
| Keeps the brightest light | 90 µm | 50 µm |

- **Not without the bend.** The fit then takes the ends of an arc for wrong points
  and ignores them. On that sensor the planes got worse.
- **It gives no warning.** When the same part of a line is wrong in
  most views, or about a quarter of all points are, the sheet follows them, and the
  residuals look normal. It cannot tell a wrong `laser_scatter` either. Compare
  heights on views left out, as below, and prefer views where the line is
  free of glare over its whole length.
- The points it ignores stay in the residual records, with their large
  residuals.

### Checking that it helps

A bend also takes up other errors of the same shape: a line extraction that is
biased differently along the image's columns, or distortion the camera model
misses. A lower residual on the fitted views proves nothing, because one more
parameter always lowers it. Judge it on views the fit did not see:

1. Leave out one or more views, and calibrate twice, with and without the bend.
2. In the views left out, turn each laser pixel into a point with each result,
   and take its height above the target, whose pose the corners give (on a covered
   target, above the surface the line scatters on).
3. Compare the root mean square of the heights. Keep the bend if it is
   clearly lower for most cameras and views. On that six-laser sensor it fell from
   113–153 µm to 54–73 µm over five captures (heights averaged over 60 columns
   first, to take out the extraction's noise).

Then compare the bends of two captures: a bend is a property of the laser and
should repeat. On that sensor it did within about 2 mrad on one target, and
within 3 mrad between two different targets for five lasers; the sixth, with few
lines on one target, differed by 7 mrad. If the arc comes from the extraction, the correction holds
only for surfaces that look like the target. A known flat part of the material
you scan tells: measure it with both results.

### Reading the result

The plane carries its bend: `LaserPlane::bend()` in Rust, `bend` in Python and
in the JSON, with `apex`, `gradient` ($\mathbf{g}$) and `bend_rad` ($\kappa$).

- **Measure through the library**: `mvg::laser::triangulate_laser`, or
  `LaserPlane::intersect` and `LaserPlane::point_distance`. They follow the bent
  sheet. In Python: `plane.intersect(origins, directions)` with the rays of
  `CameraModel.unproject`.
- `normal` and `distance` alone are a plane as good as the one a fit without the
  bend gives, no better. Versions of the library before the bend read
  the result and measure with that plane; they reject a config or a session that
  has the option on (unknown field `estimate_bend`).
- The covariance lists the bend after the plane as `plane.bend`
  (`cam<i>.plane.bend` for a rig), radians. **Its σ is optimistic when the
  errors along a line are correlated**, as those of a real extraction are: the
  σ takes the pixels as independent. On the six-laser sensor a bootstrap over views gave
  2 to 4 times the σ from the pixels' noise. Use the spread between captures.

### The sheet's shape beyond the bend

After the bend, a real line may still leave the sheet in the same places in
every view: on two sensors with six lasers each, by 40 to 55 µm of height (root
mean square), with peaks of 90 µm. `optimize.estimate_shape`, together with
`estimate_bend`, adds four numbers per laser that describe this **shape**.
With $\varphi$ the angle of $\mathbf{q}$ in the plane from the middle of the
fan, the sheet becomes

$$\hat{\mathbf{n}}^T \mathbf{p} + d = \kappa \left( |\mathbf{q}| - \mathbf{g}^T \mathbf{q} \right) + |\mathbf{q}| \sum_{k=3}^{6} c_k P_k(t), \qquad t = \varphi / h$$

with the Legendre polynomials $P_k$ and half the fan's angle $h$. Orders 0 to 2
are the plane and the bend, so the sum starts at 3. The fan is where the
calibration's lines were: from the third line start to the third-last line end.
**Beyond it the correction keeps its value at the fan's end** (it is rounded
off from 95 to 105 % of $h$), because a polynomial left to run is millimetres
off within a few degrees.

On seven captures of those two sensors, on views left out of the fit:

| Root mean square | Plane | Bend | Bend and shape |
|---|---:|---:|---:|
| Height above the target | 136–164 µm | 95–120 µm | 85–108 µm |
| Distance of two lasers' lines where they cross | 87–194 µm | 60–74 µm | 44–57 µm |

The heights leave out points more than 0.7 mm off the target, fewer than one in
200; with every point they are 98–143 µm with a bend and 89–133 µm with the
shape.

**It corrects the camera and the laser together, not the laser alone.** An
error of the line's row that depends only on the image column draws the same
shape, and the calibration cannot tell the two apart: distortion the lens
model misses, or a biased line extraction. So:

- use the result with the camera, the lens setting and the line extraction it
  was calibrated with;
- the shape of one sensor is of no use to another, even of the same type. It
  repeated between captures of one sensor;
- on a surface where the extraction behaves differently than on the target, the
  part of the shape that comes from the extraction does not hold.

**When to use it:** after the bend, when the laser residuals along the line
still have the same waves in all views of a camera, and only if it lowers the
heights on views left out, as [above](#checking-that-it-helps): compare the bend
against the bend with the shape. Four more numbers follow noise as well as a
sheet: on a synthetic sheet without a shape, the points became about 1.4 times
as wrong as with the bend alone, a few micrometres.

**What it needs** beyond the bend's needs: at least three lines in every part of
the fan (each eighth of it). Fewer, or lines too noisy for four more numbers, are an
error that names the camera (`Error::ShapeUndetermined` of the optimization
crate), never silently a bend. Lines that span the whole fan serve best: when
most lines end well inside it, the shape near its ends rests on a few of them.

```rust
use vision_calibration::laserline_device::LaserlineDeviceProblem;
use vision_calibration::session::CalibrationSession;
# fn main() -> anyhow::Result<()> {
let mut session = CalibrationSession::<LaserlineDeviceProblem>::new();
session.update_config(|c| {
    c.laser_apex = Some([0.0, 0.05, 0.0]);
    c.optimize.estimate_bend = true;
    c.optimize.estimate_shape = true;
})?;
// The shape is an addition to the bend: refused without it.
assert!(session.update_config(|c| c.optimize.estimate_bend = false).is_err());
# Ok(())
# }
```

**Reading it.** The bend carries its shape: `LaserBend::shape()`, `shape` in
Python and in the JSON, with `middle` (a unit vector in the plane, $\varphi$ is
positive from it toward $\hat{\mathbf{n}} \times$ `middle`), `half_angle_rad`
($h$) and `coefficients_rad` ($c_3$ to $c_6$). `triangulate_laser`, `intersect`
and `point_distance` follow it. A version of the library before the shape reads
the plane and the bend, which measure as a fit of the bend alone does (within
3 µm of height on those captures). The coefficients belong to their fan: compare
the shapes of two calibrations through [a comparison](comparing_calibrations.md)
or the points they measure, not number by number.

The covariance lists `plane.shape3` to `plane.shape6` after the bend, radians.
The errors along a real line are correlated and look like a shape: from view to
view the coefficients varied 3 to 5 times as much as the pixels' noise explains.
From six views on, the covariance is scaled up by what the views scatter
(`view_scatter`, [Parameter Uncertainty](uncertainty.md)), which covers most of
that: on synthetic lines with smooth errors of their own, ten views, the σ was up
to 1.3 times too small instead of 2.5, and the shapes of two captures of one real
sensor differed by less than their stated σ. With fewer views the σ is the pixels'
alone and too small. An error that is the same in every view, of the lens or the
extraction, is never part of it.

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
frame, and `plane.bend` and `plane.shape3` to `plane.shape6` if a bend and a shape were estimated), with each view's target pose as a per-view block; see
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

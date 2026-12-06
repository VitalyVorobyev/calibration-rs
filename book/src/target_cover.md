# A Target Behind Glass

A pattern shown on a display, or printed under a protective plate, is seen
through a transparent layer. Each camera sees every feature displaced by
refraction toward its own foot point on the target, by an amount that grows
with the angle it looks at the target from. The calibration can model this
layer: a plane-parallel **cover** of thickness $t$ and refractive index $n$
over the pattern.

## The model

For a pattern point $P$ (on the plane $z = 0$ of the target frame) and a
camera centre $C$, the ray from $C$ refracts at the cover's top surface,
$z = \pm t$ on the camera's side, and leaves it at the exit point $Q$ that
satisfies Snell's law, $\sin\theta_\text{air} = n \sin\theta_\text{cover}$.
The camera projects $Q$ instead of $P$. $Q$ is found by four Newton steps in a
variable that is smooth at normal incidence; the camera centre comes from the
current target pose, so the term is evaluated at the model's own geometry,
never at the observed pixel.

At normal incidence the pattern appears raised by $t\,(1 - 1/n)$; that part
of the displacement is the same for every viewing direction and is
indistinguishable from moving the target along its normal, which the target
pose takes up. What remains grows with the incidence angle. Hence:

- **One camera does not see the cover.** With its own pose per view, the
  pose absorbs almost all of it. A planar calibration takes the thickness as
  stated, and refuses to estimate it.
- **A rig does.** Cameras that see one target pose from different
  directions disagree about where the pattern is unless the cover is
  modelled; left out, it bends the rig's extrinsics. Rig extrinsics and rig
  hand-eye calibrations estimate the thickness when two or more cameras see
  the target in one view.
- **The index is given, not estimated.** Fits at $n = 1.33$ and $n = 2$ of
  the same data reach the same residual to within 0.001 px; a wrong index
  changes the fitted thickness by up to about 16 %, not the calibration. The
  default, 1.5, suits glass and acrylic.
- **Scale and plane offset are gauges.** Moving the pattern along its
  normal, or scaling the whole scene, leaves the fit unchanged (the
  thickness scales with the scene).

## Declaring a cover

The cover belongs to the target, in the config's `target` group (or the
manifest's `target_cover`). Its thickness is either **stated**, held fixed,
or **estimated** from an initial value:

```rust
use vision_calibration::dataset::TargetCoverSpec;
use vision_calibration::rig_extrinsics::RigExtrinsicsConfig;

let mut config = RigExtrinsicsConfig::default();
// Estimate the thickness, starting from zero; the index stays 1.5.
config.target.cover = Some(TargetCoverSpec::estimated(0.0));
// Or: a known 1.1 mm plate of index 1.52, held fixed.
config.target.cover = Some(TargetCoverSpec::stated(0.0011).with_refractive_index(1.52));
# let json = serde_json::to_value(&config).unwrap();
# assert_eq!(json["target"]["cover"]["thickness"]["kind"], "stated");
```

A whole `target` group is built the same way:

```rust
use vision_calibration::dataset::TargetCoverSpec;
use vision_calibration::planar_intrinsics::PlanarIntrinsicsConfig;
use vision_calibration::common::config::TargetConfig;

let mut config = PlanarIntrinsicsConfig::default();
config.target = TargetConfig::default().with_cover(TargetCoverSpec::stated(0.0011));
# assert!(!config.target.is_default());
```

In JSON, the same group:

```json
"target": {
  "cover": {
    "thickness": { "kind": "estimate", "initial_m": 0.0 },
    "refractive_index": 1.5
  }
}
```

and in Python:

```python
from vision_calibration import RigExtrinsicsConfig, TargetCoverSpec

config = RigExtrinsicsConfig()
config.target.cover = TargetCoverSpec.estimated(0.0)
# Or a known thickness, held fixed:
config.target.cover = TargetCoverSpec.stated(0.0011, refractive_index=1.52)
```

A dataset manifest declares it as `target_cover`, with the same fields; a
dataset run passes it to a config without one, and refuses a config that
declares a different cover. The `rig_extrinsics` and `rig_handeye`
topologies accept a cover, `planar_intrinsics` a stated one; the others
refuse it, before any image is read.

## What the stages do

The per-camera stages hold the cover at its stated or initial thickness. The
rig bundle adjustment estimates it when asked; the hand-eye bundle
adjustment starts from the rig stage's value and refines it. Estimating it
where no view shows the target to two cameras is an error at the first
step.

The export carries the cover it modelled as `target_cover`; an estimated
thickness has its standard deviation in the covariance under
`target.cover_thickness`, and a stated one is listed among the fixed
parameters. On a synthetic four-camera rig, each camera 35° off the target
normal at 0.2 m with 0.1 px of noise, a 1.5 mm cover is recovered as
1.496 ± 0.009 mm, and over 200 noise draws the scatter of the estimate
matches the stated standard deviation to within 4 %. On synthetic data
without a cover, the estimate is zero within its standard deviation and the
held-out residual does not change.

Real data differ: the thickness also takes up any other error that changes
with the viewing angle, such as a bias of the detected feature centres, so
on a target with no cover the estimate can come out small but clearly
nonzero, even negative, and the residual can still drop a little. Declare a
cover only for a target that has one, state its thickness when it is known,
and read an estimate's standard deviation as the noise part of its error,
not the whole.

The per-feature residuals and reports of a run include the cover. Analyses
that give each camera its own pose per view (the intrinsic floor of a
reprojection report, next-view planning) leave it out, for the reason
above.

## Limits

A laser line on the target scatters at the cover's top surface, not at the
pattern; the laser workflows do not model a cover yet and refuse one, as
does the single-camera hand-eye calibration.

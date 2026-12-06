# Feature Centres That Move With Blur

A detector localizes a blurred feature less well than a sharp one, and not
only by more noise: the centre it reports can sit off the true image of the
target point by an amount that grows with the blur, in a direction set by
the optics. Behind a tilted (Scheimpflug) sensor, for example, the blur is
asymmetric across the image, and a photometric ring centre follows it. The
calibration can model this as a **blur shift**: the observed centre of a
feature of blur width $\sigma$ (pixels) is

$$
u_\text{obs} = \pi(\theta;\, T \cdot P) + \sigma\, c + \text{noise},
$$

with $\pi$ the camera's projection and $c = (c_u, c_v)$ the shift per pixel
of blur, one per camera. The term is evaluated at the model's prediction:
$\sigma$ is the blur the detector measured for that feature, and $c$ is
estimated with the camera.

## What determines it

- **The shift at the mean blur is a principal-point shift.** Adding
  $\bar\sigma\, c$ to every feature moves the image by a constant, which the
  principal point takes up. Only the deviations $\sigma - \bar\sigma$
  separate $c$ from $(c_x, c_y)$. With a relative spread
  $r = \operatorname{std}(\sigma)/\bar\sigma$ of the blur widths, the
  correlation between the two is $1/\sqrt{1 + r^2}$ and the variance of $c$
  is inflated by $1 + 1/r^2$; below $r = 0.05$ (correlation 0.9988,
  inflation 401) a calibration refuses to estimate $c$.
- **It needs a blur on every feature.** The ring-grid detector measures
  each ring's blur; a calibration that models the shift refuses features
  without one, naming the camera, before any work.
- **It is not a camera property.** It belongs to the pairing of a camera
  with a target and a detector (it changes with the feature's size), so it
  is exported next to the camera, not in it.

## Declaring it

The shift is part of the config's `target` group, next to a
[cover](target_cover.md):

```rust
use vision_calibration::common::config::BlurShiftConfig;
use vision_calibration::planar_intrinsics::PlanarIntrinsicsConfig;

let mut config = PlanarIntrinsicsConfig::default();
config.target.blur_shift = Some(BlurShiftConfig::new());
# let json = serde_json::to_value(&config).unwrap();
# assert_eq!(json["target"]["blur_shift"], serde_json::json!({}));
```

In JSON, `"target": { "blur_shift": {} }`; in Python:

```python
from vision_calibration import BlurShiftConfig, RigExtrinsicsConfig

config = RigExtrinsicsConfig()
config.target.blur_shift = BlurShiftConfig()
```

The planar intrinsics, rig extrinsics and rig hand-eye calibrations take
it; the joint laser calibration refuses it.

## What the stages do

Each camera's own solve first runs without the term (a tilted sensor's
multi-start included), then a last joint solve adds the shift from zero.
A rig or hand-eye bundle adjustment starts from those shifts and refines
them when it refines the intrinsics (the shift and the principal point
move together); when it holds the intrinsics it holds the shifts too.

The export carries the shifts it modelled: `blur_shift`, one `{u, v}`, for a
planar calibration; `blur_shifts`, one per camera, for a rig. Their
standard deviations are `blur_shift.u` and `blur_shift.v` in a planar
result's covariance, `cam<i>.blur_shift.u` and `cam<i>.blur_shift.v` in a
rig's. The per-feature residuals and reprojection errors are against the
shifted prediction.

```rust,no_run
# use vision_calibration::planar_intrinsics::{PlanarIntrinsicsExport};
# fn show(export: &PlanarIntrinsicsExport) {
if let Some(shift) = export.blur_shift {
    let sigma_u = export
        .uncertainty
        .covariance()
        .and_then(|c| c.std_dev("blur_shift.u"));
    println!("c = ({:.3}, {:.3}), σ(c_u) = {sigma_u:?}", shift.u(), shift.v());
    // The shift of a feature blurred by 2 px:
    let [du, dv] = shift.shift_px(2.0);
    println!("{du:.3}, {dv:.3} px");
}
# }
```

## Evidence

On synthetic views of a tilted camera (14 views of a 9 × 7 board turned up
to ±0.5 rad, blur widths from defocus between 0.6 and about 3 px, 0.1 px of
noise), an injected $c = (0.12, -0.20)$ is recovered within its stated
standard deviation (about 0.02 per component) on both solver backends, and
over 200 noise draws the scatter of the estimate matches the stated
standard deviation to within 6 %. Left out, the same shift biases the
principal point by up to 1.2 px and the tilt by 0.05° on noiseless data,
1.2 and 1.5 of their standard deviations at this noise; the bias stays as
the standard deviations shrink with more data. On synthetic data without a
shift, the estimate is zero within its standard deviation, the camera moves
by a fraction of its standard deviation, and the held-out residual does not
drop.

Use it where the blur varies strongly across a camera's features, as behind
a tilted sensor or with a shallow depth of field; where every feature is
sharp, the term has nothing to work with and only widens the principal
point's standard deviation. Like any added term it also takes up other
errors that happen to correlate with the blur, so compare the held-out
residual with and without it before keeping it, and read a camera's moved
principal point and tilt against their standard deviations.

# A Target Behind Glass

A pattern shown on a display, or printed under a protective plate, is seen
through a transparent layer. Each camera sees every feature displaced by
refraction toward its own foot point on the target, by an amount that grows
with the angle it looks at the target from. The calibration can model this
layer: a plane-parallel **cover** of thickness $t$ and refractive index $n$
over the pattern.

No cover is the default: a config that declares none sees the pattern
directly, and its export carries no cover. Declare one when the pattern lies
under glass or plastic:

| You calibrate | Declare | Where |
|---|---|---|
| One camera (planar intrinsics, single-camera hand-eye) | the cover with its thickness **stated** | [Declaring a cover](#declaring-a-cover) |
| A rig (rig extrinsics, rig hand-eye) | the cover, its thickness stated or **estimated** | [Declaring a cover](#declaring-a-cover) |
| A laser device or laser rig | the cover, **where the laser line scatters** (`cover_top` or `pattern`), and for `pattern` each laser's apex | [Laser lines on a covered target](#laser-lines-on-a-covered-target) |

[A Laser Rig on a Covered Target](covered_laser_rig.md) is a complete recipe for
a multi-camera laser rig on a robot: the capture, the files, the script and the
checks.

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
  pose absorbs almost all of it. A planar calibration and a single-camera
  hand-eye calibration take the thickness as stated, and refuse to estimate
  it. In a hand-eye calibration the poses are tied to the robot, so the
  cover is not absorbed: on a synthetic camera with exact robot poses, a
  1.5 mm cover left out puts the target 0.67 mm off along its normal and
  raises the reprojection error from 0.126 to 0.164 px.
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

A configuration file for `vcal run -c` holds the same group, and a dataset
manifest declares the cover as `target_cover`, with the same fields:

```rust
use vision_calibration::dataset::{DatasetSpec, ProblemKind, validate};
use vision_calibration::dataset_runner::{CalibrationConfig, ConfigPatch};
# fn main() -> Result<(), Box<dyn std::error::Error>> {

// cover.toml, for `vcal run <dataset> -c cover.toml`.
let patch = ConfigPatch::from_toml_str(
    r#"
    [target.cover]
    thickness = { kind = "stated", thickness_m = 0.0011 }
    refractive_index = 1.52
    "#,
)?;
CalibrationConfig::patched(ProblemKind::SingleCamHandeye, &patch)?;

// One camera cannot estimate the thickness: refused when the config is read.
let estimated = ConfigPatch::from_toml_str(
    r#"
    [target.cover]
    thickness = { kind = "estimate", initial_m = 0.0 }
    "#,
)?;
assert!(CalibrationConfig::patched(ProblemKind::SingleCamHandeye, &estimated).is_err());
CalibrationConfig::patched(ProblemKind::RigExtrinsics, &estimated)?;

// The same cover in a dataset manifest (dataset.toml).
let manifest: DatasetSpec = toml::from_str(
    r#"
    version = 1
    topology = "planar_intrinsics"

    [target]
    kind = "chessboard"
    rows = 7
    cols = 10
    square_size_m = 0.012

    [target_cover]
    thickness = { kind = "stated", thickness_m = 0.0011 }
    refractive_index = 1.52

    [[cameras]]
    id = "cam0"
    images = { kind = "glob", pattern = "*.png" }
    "#,
)?;
validate(&manifest)?;
# Ok(())
# }
```

A dataset run passes the manifest's cover to a config without one, and
refuses a config that declares a different cover. The `rig_extrinsics`, `rig_handeye` and
`rig_handeye_laserline` topologies accept a cover, `planar_intrinsics`,
`single_cam_handeye` and `laserline_device` a stated one; the others refuse
it, before any image is read.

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

## Laser lines on a covered target

Where a laser line projected on a covered target scatters depends on the
cover, and the calibration has to be told: the cover states it as
`laser_scatter`, and there is no default. A laser workflow refuses a cover
without `laser_scatter`; the other workflows do not use it, and pass it on to
the laser calibrations built on their result. So state it already in the rig
hand-eye calibration a rig laserline device will be built on: that run does not
miss it, the laser run does.

| `laser_scatter` | Where the line is | Choose it for |
|---|---|---|
| `cover_top` (`LaserScatter::CoverTop`) | On the cover's top surface, seen directly, without refraction: the laser points lie on the plane $z = \pm t$ of the target frame, on the camera's side. | A matte or anti-glare top, which scatters the light before it enters the cover. |
| `pattern` (`LaserScatter::Pattern`) | On the pattern under the cover: the sheet refracts entering the cover, scatters on the pattern, and the camera sees the line through the cover, refracted again. | A clear cover over a diffuse pattern, such as the front glass of an e-ink display. |

The corners are seen through the cover either way.

**The pattern model.** A camera ray meets the cover's top surface at $X$ with
the unit direction $u$, refracts, and reaches the pattern point

$$P = X + \frac{t\,u_\parallel}{\sqrt{n^2 - |u_\parallel|^2}} - t\,\hat{z}\,s,$$

with $u_\parallel$ the part of $u$ in the surface and $s = \pm 1$ the
camera's side. The light that lit $P$ left the laser's **apex** $A$ (the point
the fan's rays spread from) and entered the cover at the point $E$ of the top
surface that satisfies Snell's law between $A$ and $P$: the same exit-point
map as a corner's, with the apex in place of the camera centre. The laser
plane $(n, d)$ holds $A$ and $E$, so the residual is the distance of $E$ from
the plane, $n \cdot E + d$, in metres, or the distance in pixels to the line
the plane draws on the top surface once moved by $n \cdot (E - X)$. Both are
zero exactly on the refracted stripe.

The laser and the camera look at the cover from the same side, so the two
refractions partly cancel: $E - X = t\,(\tan\theta'_l\,\hat{h}_l -
\tan\theta'_c\,\hat{h}_c)$, with the angles inside the cover and $\hat{h}$ the
horizontal directions toward the laser and the camera. A laser on the
camera's own line of sight would enter exactly where the line is seen.

**The apex.** A fan of rays does not stay a plane inside the cover (a ray
along the line refracts more steeply than one across it), so the pattern
model needs where the rays come from: one apex per laser, in its camera's
frame, in metres. It is a property of the device and has no default.

- **What it is.** The point the laser's rays spread from: for a line
  generator (a Powell or cylindrical lens in front of a diode), the lens at
  the laser's exit window, to within its own size.
- **How to get it.** From the device's mechanical design: the position of
  the laser's exit window relative to the camera, written in the camera
  frame ($+x$ right and $+y$ down in the image, $+z$ along the viewing
  direction, origin at the centre of projection, inside the lens). A
  measurement with a ruler serves equally.
- **How well.** Only its position within the laser plane matters (the
  calibration uses its foot on the fitted plane), and weakly: on the
  synthetic rig below, apexes 5 mm off at 0.2 m move the planes by 1 to
  2 µm, and a 2 mm cover under a wide fan by about 5 µm. It is therefore
  stated, never estimated.
- **When it is read.** Only with `laser_scatter: pattern`, which is refused
  without it: by a laserline device and by the joint calibration before any
  image is read, by a rig laserline device, whose cover comes from its
  upstream calibration, once its target and laser features are found. With
  `cover_top` or no cover a stated apex is checked (finite, one per camera)
  and not used. Whether it is in metres and in the right frame is not
  checked: compare it with the fitted plane, which must pass near it
  ([The laser apex](covered_laser_rig.md#the-laser-apex)).

- The **joint rig hand-eye laser calibration** takes the cover from its
  hand-eye stage, `handeye.target`, and the apexes from
  `laserline.laser_apexes_cam`. An estimated thickness is refined in the
  joint stage, where the laser residuals inform it too, and the export
  states it with its standard deviation.
- A **laserline device** (one camera) takes a stated thickness in its
  `target` group, as a planar calibration does, and the apex as
  `laser_apex`.
- A **rig laserline device** takes the cover of its upstream calibration
  (`target_cover` and `laser_scatter` of the rig hand-eye export it is
  built from, or `RigUpstreamCalibration::with_target_cover` and
  `with_laser_scatter`); its manifest declares none. Its apexes are its
  config's `laser_apexes_cam`. An estimated upstream thickness's standard
  deviation enters the planes' covariance with the other upstream
  parameters.

```rust
use vision_calibration::dataset::{LaserScatter, TargetCoverSpec};
use vision_calibration::laserline_device::LaserlineDeviceConfig;
use vision_calibration::rig_handeye_laserline::RigHandeyeLaserlineConfig;

// A matte cover of known thickness over one camera's target.
let mut device = LaserlineDeviceConfig::default();
device.target.cover =
    Some(TargetCoverSpec::stated(0.0015).with_laser_scatter(LaserScatter::CoverTop));

// A clear cover over a display, its thickness estimated by a two-camera rig;
// each laser's apex in its camera's frame, in metres.
let mut joint = RigHandeyeLaserlineConfig::default();
joint.handeye.target.cover =
    Some(TargetCoverSpec::estimated(0.0).with_laser_scatter(LaserScatter::Pattern));
joint.laserline.laser_apexes_cam = vec![[0.0, 0.05, 0.0], [0.0, -0.05, 0.0]];
# assert!(!device.target.is_default());
# let json = serde_json::to_value(&joint).unwrap();
# assert_eq!(json["handeye"]["target"]["cover"]["laser_scatter"], "pattern");
# assert_eq!(json["laserline"]["laser_apexes_cam"][1][1], -0.05);
```

In Python the surface is the cover's `laser_scatter` and the apexes are the
same config fields:

```python
import vision_calibration as vc

# One camera and its laser; the line scatters on the pattern under 1.5 mm.
device = vc.LaserlineDeviceConfig()
device.target.cover = vc.TargetCoverSpec.stated(0.0015, laser_scatter="pattern")
device.laser_apex = (0.0, 0.05, 0.0)

# A two-camera laser rig, the thickness estimated in the joint calibration.
joint = vc.RigHandeyeLaserlineConfig()
joint.handeye.target.cover = vc.TargetCoverSpec.estimated(0.0, laser_scatter="pattern")
joint.laserline.laser_apexes_cam = [(0.0, 0.05, 0.0), (0.0, -0.05, 0.0)]
```

**The surface matters.** On a synthetic three-camera rig with a laser plane
per camera, a 1.5 mm cover of index 1.5, and a line that scatters on the
pattern, with the cameras and target poses known:

| Declared | Plane offset where the line was measured |
|---|---|
| `pattern`, with the apexes | under 0.02 µm (the camera model's own precision) |
| `cover_top` | −199 to −204 µm: the fitted plane lies short of the light, seen from the camera |
| no cover | +170 to +214 µm: the fitted plane lies beyond it |

Each wrong choice costs more than a tenth of the cover's thickness, in
opposite directions, and nothing in the fit shows it: the laser residual
grows by under 10 µm, and an estimated thickness still agrees with the
corners' own. So the surface cannot be chosen by trying both. Look at the
laser images instead:

- If the line's brightness follows the pattern under it (bright over light
  areas, dim over dark ones) and the pattern is lit for a few millimetres
  either side of the line, the light reaches the pattern: `pattern`.
- If the line is equally bright over light and dark areas, it scatters on the
  top: `cover_top`.
- A strip of matte tape or a sheet of paper on the cover, crossing the line,
  shows both at once: the line on the tape is on the top surface, and its
  offset from the line beside it is $E - X$.

When the line is on the pattern, extract it where the pattern is light, or
show a blank light screen for the laser frames: over dark areas the line is
dimmer and its centre moves toward the faint reflection of the top surface,
by 0.15 to 0.23 px on a display capture of ours.

With 0.1 px of noise on the corners and the laser pixels, the joint
calibration of that rig recovers the thickness within its standard deviation
on either surface, and over 300 noise draws the scatter of the thickness and
of the planes matches their stated standard deviations to within 4 % on
either surface.

## A display is a stack of layers

A reader's or a tablet's front is not one sheet: a cover lens, perhaps a
touch sensor and a light guide, adhesive, sometimes an air gap, and the
display film's own protective sheet lie over the pattern. One cover with one
thickness and one index is still the right model, for three reasons that
follow from Snell's law through parallel layers.

- **Layers add.** A ray that arrives at the tangent $u = \tan\theta$ runs
  sideways by $\sum_i t_i \tan\theta_i$ through the stack, with
  $\tan\theta_i = u / \sqrt{n_i^2 + (n_i^2 - 1)\,u^2}$ in layer $i$; the
  order of the layers does not matter.
- **The target pose takes the part proportional to $u$.** That part is the
  same as moving the pattern along its normal, so the apparent rise
  $\sum_i t_i (1 - 1/n_i)$ is never seen. What the data see starts at
  $u^3$, with the coefficient $\sum_i t_i (n_i^2 - 1) / (2 n_i^3)$. For
  glass, acrylic and optical adhesives ($n$ from 1.47 to 1.6) the factor
  after $t_i$ is 0.183 to 0.190, so the fitted thickness is the total
  thickness of the solid layers within a few per cent, whatever they are
  made of. The same near-equality is why the index cannot be estimated and
  is stated.
- **An air gap is invisible.** In air the ray keeps its direction, so a gap
  adds the same sideways run as free space: it changes neither the corners
  nor a laser line on the pattern, exactly. It does raise the top surface,
  so with a gap a line on a matte top (`cover_top`) lies higher than the
  fitted thickness says; state the full height for such a target.

Numerically, the best single cover at $n = 1.5$ reproduces a 0.7 mm glass,
0.5 mm acrylic and 0.2 mm adhesive stack to 0.02 µm on the pattern for
incidence up to 50° (0.05 µm up to 60°), with or without an air gap; stacks
with a high-index layer ($n$ 1.59 to 1.6) to 0.6 µm (1.7 µm up to 60°).
The cover's own observable part there is 115 µm, and a pixel is tens of
micrometres on the target, so a second layer could not be told from the
first. The library therefore has no multi-layer cover.

On display captures of ours (an e-ink reader with a front light and a touch
layer, a six-camera tilted rig and a three-camera rig, incidence up to 54°),
the residual left by one stated cover shows no trend with the incidence
angle or its azimuth beyond 4 µm on the target (0.02 px), and the thickness
agrees between the corners of six captures and the laser lines of two:
about 1.55 mm from every one of them.

## What it buys on real captures

On the six-camera rig above, on two captures of the display (the first row
is the rig stage of a rig hand-eye calibration, the others a rig laserline
device on its result):

| | No cover | Cover declared |
|---|---|---|
| RMS reprojection error of views held out of the fit | 0.242 and 0.176 px | 0.174 and 0.123 px (28 % and 30 % lower), stated or estimated alike |
| Mean laser residual, line on light areas | 0.27 and 0.32 px | 0.14 and 0.15 px as `cover_top`, 0.12 and 0.14 px as `pattern` |
| Laser planes, against `pattern` | 0.15 to 0.17 mm off | 0.23 to 0.24 mm off as `cover_top` |

On the three-camera rig the held-out error falls by 9 to 17 %. The laser
line of that display is on the pattern (its brightness follows
the ink under it), and the plane shifts agree with the synthetic table
above in size and direction. A lower residual is a closer fit, not by
itself a closer plane: no capture here has an independent measurement of
the planes.

## Limits

The cover is one flat, plane-parallel slab of one index, and a laser line
scatters on exactly one surface. Not modelled:

- **A second return from the top face.** A clear cover also reflects some of
  the laser at its top, on the laser's side of the pattern's line. How much
  depends on the surface and the angles. On some captures it was a shoulder of
  3 to 4 % of the line's brightness over light areas, which over dark areas,
  where the main line is dim, pulls an extracted centre toward it by 0.15 to
  0.23 px. On others it was a separate line about 2 px away, often brighter
  than the pattern's and saturated. Show a blank light screen for the laser
  frames, look at a few columns, and make the extractor take the line farther
  from the laser when there are two
  ([Two lines and a visible pattern](covered_laser_rig.md#two-lines-and-a-visible-pattern)).
- **The halo.** Light spreads in the cover and the pattern's top layers and
  lights the pattern for a few millimetres either side of the line, at
  under 1 % of the peak. An extraction threshold above that leaves it out.
- **An air gap under a matte top.** A gap changes nothing for the corners
  or for a line on the pattern, but it raises the top surface: with
  `cover_top`, state the full height of the top above the pattern, gap
  included, not the thickness of the solid layers.
- **A line partly on each surface** (a lightly frosted cover), a cover that
  is wedged or curved, and a different index for the laser's wavelength
  than for the light the corners are seen in. None of these has a model,
  and none has been measured.
- **Several layers** are one cover ([above](#a-display-is-a-stack-of-layers)).

The factrs solver cannot take a covered laser line together with per-view
robot pose corrections (the residual would have seven parameter blocks);
the joint laser calibration refuses that combination on factrs when the
config is set, and runs it on the default solver.

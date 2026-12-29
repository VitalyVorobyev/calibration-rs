# Judging a Result

A calibration can finish without error and still not be fit to use: the
views may leave a parameter undetermined, cover one corner of the image, or
include a misdetected board. `assess` reads any calibration result and says
so, as a verdict — `pass`, `warn` or `fail` — and the checks behind it. It
builds on the result's [uncertainty](uncertainty.md) and residuals; it does
not re-run the calibration.

```rust,no_run
use vision_calibration::analysis::{CheckStatus, QualityThresholds, assess};
# use vision_calibration::planar_intrinsics::PlanarIntrinsicsProblem;
# use vision_calibration::session::CalibrationSession;
# fn main() -> anyhow::Result<()> {
# let session: CalibrationSession<PlanarIntrinsicsProblem> = unimplemented!("a calibrated session");

let export = session.export()?;
let mut thresholds = QualityThresholds::default();
thresholds.expected_feature_noise_px = Some(0.2); // the detector's σ per axis
let report = assess(&export, &[[1280, 1024]], &thresholds)?;
println!("verdict: {:?}", report.verdict);
for check in &report.checks {
    if check.status != CheckStatus::Pass {
        println!("{:?} {:?}: {}", check.kind, check.status, check.message);
    }
}
# Ok(())
# }
```

```python
report = vc.assess(
    result,
    vc.QualityThresholds(expected_feature_noise_px=0.2),
    image_sizes=[(1280, 1024)],
)
print(report.verdict)
for check in report.checks:
    if check.status != "pass":
        print(check.kind, check.camera, check.status, check.message)
```

`image_sizes` gives each camera's `[width, height]` in pixels, in camera
order; pass an empty list (Python: `None`) when the result's image manifest
records them. The thresholds' defaults suit a perspective camera; every one
can be changed, and in JSON they reject unknown fields.

## The checks

| Check | Per | Fails when | Warns when |
|---|---|---|---|
| `observability` | result | the data does not determine some parameters (`rank_deficient`), or there is no redundancy | a parameter ended on a bound |
| `convergence` | result | the final solve stopped on its iteration budget or stalled | — |
| `variance_factor` | noise level | σ̂²/σ₀² (σ̂₀² with stated point covariances) is above its χ² range | it is below the range |
| `projection_sigma` | camera | — | σ somewhere in the image exceeds 1 px |
| `feature_coverage` | camera | features reached under 30 % of the image | under 50 % |
| `view_outliers` | camera | — | a view's mean residual exceeds 3 σ̂ |
| `parameter_correlation` | camera | — | two parameters correlate above 0.99 |
| `covariance_linearity` | result | — | a combination of the shared parameters is predicted to scatter more than 1.2× its σ |
| `parameter_conditioning` | camera | — | a parameter's σ is inflated more than 7× by its correlations with the camera's other parameters |
| `laser_crossing` | result | two cameras' laser lines are farther apart where they cross than `laser_crossing_fail_m` | farther apart than `laser_crossing_warn_m` |

`laser_crossing` is in the report only when you set one of its two limits.

Each check carries its status, the measured value with its unit and the
threshold it was compared to (`measurement`), what it names (`subjects`:
parameter labels, parameter pairs such as `fx/cx`, camera pairs such as
`cam1/cam2`, or views such as `view 3`) and a one-sentence `message`.

- **Observability** reads the uncertainty's status. A `rank_deficient`
  result names the parameters the views do not separate, such as a sensor
  tilt and the principal point; add views that differ in the way those
  parameters need, or fix one of them.
- **Convergence** fails a solve that ran out of iterations, or stalled
  (made no headway short of its minimum): its numbers are not a minimum,
  and the result has no covariance. Raise `solver.max_iters` if it was
  still moving; a solve that crawls along a long valley of a weakly
  determined parameter does not reach the minimum at any budget. The
  export then records the covariance at the solve's last iterate
  (`diagnostics.last_iterate_covariance`, a diagnostic, not an
  uncertainty), and `parameter_conditioning` reads it, saying it is
  evaluated at the last iterate, so the parameters that trade are still
  named (planar intrinsics records it).
- **Variance factor.** σ̂ is the noise level the residuals imply (see
  [noise](uncertainty_reading.md#what-is-reported)); σ₀ is the noise you expect from
  the detector, `expected_feature_noise_px`. There is no universal value, so
  the check is not applicable until you state one. Then σ̂²/σ₀² is tested
  against the χ² distribution at the residuals' degrees of freedom, two-sided
  at `variance_test_alpha` (0.01). Above the range, the residuals exceed what
  the detector explains: a wrong model, a board that is not flat, or bad
  detections. Below it, σ₀ was overstated. Because σ̂ is a median-based
  estimate, which scatters more than a sample variance, the test uses 37 % of
  the degrees of freedom, the estimate's efficiency under Gaussian noise.
  When the observations state a covariance per point, the residuals are
  whitened and their level is σ̂₀, which is 1 when the stated covariances
  hold: the check then tests σ̂₀² against 1 and needs no
  `expected_feature_noise_px` ([Per-Point Pixel
  Covariance](uncertainty_point_covariance.md)).
- **Projection σ** is the largest value of the camera's
  [projection-uncertainty map](uncertainty_projection.md), over
  the grid and its corners. It exceeds a pixel where the views did not reach
  and the distortion is extrapolated. The map is conservative for uses that
  re-estimate the camera's pose, so this check only warns.
- **Feature coverage** splits the image into 8 × 6 cells and counts those
  holding at least one observed feature. Views bunched in one part of the
  image leave the rest to extrapolation; add views with the board near the
  empty cells, corners first.
- **View outliers** averages `|r| / σ̂` per view and camera (with stated
  point covariances, each feature's whitened error over σ̂₀). Over Gaussian
  inliers that mean is about 1.25; a view above 3 has residuals well over
  twice the typical ones, as from a misdetection, motion blur or a wrong
  robot pose. Inspect or drop the named views.
- **Parameter correlation** looks at the camera's own parameters
  (intrinsics, distortion, tilt). Above 0.99 the data determines a
  combination of the pair, not each. `fx` and `fy` are left out: the board's
  distance scales both, so they correlate almost fully in every planar
  calibration while their ratio is well determined.
- **Parameter conditioning** catches what a pairwise correlation misses: a
  camera parameter the data cannot tell from a combination of two or more
  of the camera's other parameters. Its measure is the σ inflation
  `1/√(1 − R²)`, with `R` the multiple correlation of one camera parameter
  with the camera's other parameters: how many times larger its σ is than
  it would be if they were known. It reads the camera's own block of the
  covariance, in which the board poses, a rig's extrinsics, a hand-eye and
  a laser plane are already accounted for; trade-offs with those show in
  their own σ, and nothing done to the camera model changes them. A pair
  at the correlation limit 0.99 inflates both by 7.1; the check warns
  above `max_sigma_inflation` (7), never fails, and `measurement` holds
  the camera's largest inflation. Each named parameter comes with its
  *partners*, the camera's parameters whose partial correlation with it
  reaches 0.87: leaving any one of them out of the trade-off would at
  least halve its σ. The message reads, for example, `tilt_x ×42 (with
  cy), …`, or for another parameter `cy ×42 (with tilt_x): the data
  determines their combination, not each`. `fx` and `fy` are each
  measured without the other, as in the correlation check, and a radial
  coefficient (`k1` … `k6`) without the camera's other radial
  coefficients: the terms of one polynomial trade off by construction,
  the correlation check names a pair that does, and the remedy is a model
  with fewer terms rather than another capture. They stay in the
  trade-off of every other parameter.

  A Scheimpflug tilt is determined only through the lens distortion it
  decentres, so a flagged `tilt_x` or `tilt_y` gets its cause:

  - *Weak or unobserved distortion*, with the tilt's σ in degrees: `tilt_x
    ×42 (with cy), σ 0.60°: a Scheimpflug tilt is told apart from the
    principal point only by the lens distortion it decentres`. Cover the
    image corners, where the distortion is, or hold the tilt at the known
    mount angle (`camera.fix.sensor`).
  - *Free tangential terms*: `p1, p2` absorb a tilt to first order, as a
    decentred radial distortion is a tangential term. The message states how
    many times holding them would cut the tilt's σ (`holding p1, p2 cuts
    σ(tilt_x) 12×`). Hold them to estimate the tilt, which then also reads a
    real lens decentring as tilt; or hold the tilt and keep them free.
  - *Free thin-prism terms* (`s1..s4`) trade off with a tilt the same way,
    and the message names them.

  The decentring terms are named as the cause when holding them would at
  least halve the tilt's σ; otherwise the distortion is. On a synthetic
  1280×960 camera with a 50° field, 5 % distortion at the corner, a 5° tilt
  and twenty views over the whole image, the default free set inflates the
  tilt 2.4× and passes; a 20° tilt 3.9×, a 20° field 1.2×, a 90° field
  with 15 % at the corner 1.2×. Distortion of 0.5 % at the corner inflates
  it 42×, freeing `p1, p2` 28×, freeing the thin-prism terms 14×.
- **Covariance linearity** reads the uncertainty's `second_order`
  prediction ([Reading the Covariance](uncertainty_reading.md)). The
  covariance is the error's first-order term. When the views pin a
  combination of parameters down only through larger errors of others that
  cancel in it, the error's second-order term can make that combination
  scatter several times its σ while each parameter's σ still holds. A use
  that takes the whole covariance as a Gaussian, such as a calibration
  prior in bundle adjustment, then trusts the combination too much. The
  check warns above `max_second_order_scatter` (1.2) and names the
  combination's parameters, with their weights in units of their σ, in the
  message; `subjects` lists them. The usual cause is a rig whose boards stay
  in the middle of the image with little tilt: one camera's rotation in the
  rig and the principal points then trade off. Tilt the board 15–30° and
  move it into the image corners ([Capturing Calibration
  Images](capture.md#a-rig-needs-its-joint-error-too)). On synthetic stereo
  rigs and single cameras whose error the covariance describes, the
  prediction stayed at or below 1.06; every stereo capture predicted above
  1.3 scattered 1.4 to 3 times its σ along the named combination, and a
  single camera tilted by only 3° (predicted 1.3–1.65) had a heavy tail of
  calibrations far off.
- **Laser crossing** compares the lasers of a rig with each other, where
  their lines cross on the target. See [Laser lines that
  cross](#laser-lines-that-cross).

## Laser lines that cross

This is for a rig with several cameras, each with its own line laser: the
[rig laserline device and joint rig hand-eye laserline](scheimpflug_laser_rigs.md)
workflows.

Where the lines of two lasers cross on a surface, two camera-laser pairs
measure the same point. With an exact calibration they agree. The distance
between the two lines is the error you would see in a scan.
The laser residuals do not show it, because each laser's sheet is fitted to
its own camera's line.

```rust,no_run
use vision_calibration::analysis::{CrossingOptions, laser_snap};
# use vision_calibration::rig_laserline_device::RigLaserlineDeviceExport;
# fn main() -> anyhow::Result<()> {
# let export: RigLaserlineDeviceExport = unimplemented!("a calibration");

let snap = laser_snap(&export, 0, &CrossingOptions::default())?; // view 0
for c in &snap.crossings {
    println!("{:?}: {:+.0} ± {:.0} µm", c.cameras, c.distance_m * 1e6, c.sigma_m * 1e6);
}
# Ok(())
# }
```

```python
snap = vc.laser_snap(result, view=0)
for c in snap.crossings:
    print(c.cameras, f"{c.distance_m * 1e6:+.0f} ± {c.sigma_m * 1e6:.0f} µm")
```

`laser_snap` measures one view of the calibration's own target. It reads the
export only, no images. A cover over the target is accounted for.

**Each crossing** holds:

- `cameras`: the two cameras. Every two lines that cross count, so a ring
  of six lasers can have twelve crossings.
- `distance_m`: the distance between the lines along the surface's normal. It
  is positive when the first camera's line is nearer the rig frame's origin.
- `sigma_m`: the part of the distance that the noise of the points explains.
  A distance of several `sigma_m` is an error of the calibration, or a line
  that is not where the laser hits the surface.
- `angle_deg`: the angle between the two lines.
- `mirror_angle_deg`: how near the crossing is seen to the laser's mirror
  reflection, below.

Near the crossing each line is fitted by a straight line over ±8 mm. There is
no crossing when a line ends before it, when it has fewer than 20 points
there, or when the lines cross at less than 17.5°.

**Each line** (`snap.lines`) also holds the height its laser reads against
the target's calibrated pose, `height_m`, point by point.

**The mirror direction.** A camera that looks into the laser's reflection off
the target sees more than the line. Under a cover, light from the cover's
top joins the line and moves it. The image does not show it, as the two are
about a pixel apart. On one sensor with six lasers, lines seen within 16° of
the reflection read 0.2 to 0.6 mm too high. Such crossings are reported, with their
angle, but the check leaves out those below `min_mirror_angle_deg` (20°). The
angle needs the lasers' apexes (`laser_apexes_cam` in the configuration).
Without them it is absent, and every crossing counts.

**The check** takes the median distance of each pair of cameras over the
views, without its sign, and judges the largest one. It counts only pairs that
cross in three views or more, so one bad view does not decide it. It names the
pairs above the limit, and the views with a crossing above
`laser_crossing_fail_m`. There are no default limits: what is acceptable
depends on what you measure.

```python
report = vc.assess(
    result,
    vc.QualityThresholds(laser_crossing_warn_m=0.0001, laser_crossing_fail_m=0.0002),
)
```

On that sensor, sheets fitted with a [bend](laserline.md#a-bent-laser-sheet)
had 0.07 to 0.13 mm for their worst pair, and planes fitted to the same bent
sheets 0.20 to 0.29 mm.

**What it cannot see.** An error that all lasers share moves all lines
alike, and they still meet: a wrong scale of the target, a wrong thickness of
the cover, or a wrong assumption about where the lines scatter. A pass
says that the lasers agree, not that the heights are right. Measure a
reference part for that. The views are also the ones the sheets were fitted
to, so a new view does a little worse.

**On any object.** `laser_crossings` takes the measured points of each
camera's line in the rig frame, and needs no target. Use
`CrossingOptions::curved()` (Python: `CrossingOptions.curved()`) on curved
surfaces: it fits parabolas over ±12 mm. On a cylinder of 50 mm radius
straight lines read a false 0.18 mm. When the calibration was made with
`line_sigma_px`, correct the pixels of a line on a printed surface first
([Lines That Fall on the Pattern](manifest_laser.md#lines-that-fall-on-the-pattern)).

```python
lines = [vc.LaserLine(camera, points) for camera, points in enumerate(measured)]
crossings = vc.laser_crossings(lines, vc.CrossingOptions.curved())
```

## Does the calibration still hold?

A calibration is judged on its own images. It does not say whether the cameras
have moved since: in transport, after a knock, or when the sensor was mounted.
`check_snap` does, for a rig with two cameras or more. It takes a **snap**: one
new image of the target per camera, all at one pose of the target.

It fits one pose of the target to all cameras, with the calibration held. Then
it compares each camera's own pose of the target with that one, in metres.

```rust,no_run
use vision_calibration::analysis::{CameraOffset, SnapCheckOptions, check_snap};
use vision_calibration::core::RigViewObs;
# use vision_calibration::rig_extrinsics::RigExtrinsicsExport;
# fn main() -> anyhow::Result<()> {
# let export: RigExtrinsicsExport = unimplemented!("a calibration");
# let features: RigViewObs = unimplemented!("the target features of the new images");

let check = check_snap(&export, &features, None, &SnapCheckOptions::default())?;
for c in &check.cameras {
    match &c.offset {
        CameraOffset::Measured { height_m, in_plane_m, .. } => println!(
            "cam{}: height {:+.3} mm, in plane {:.3} mm",
            c.camera, height_m * 1e3, in_plane_m * 1e3,
        ),
        other => println!("cam{}: {other:?}", c.camera),
    }
}
# Ok(())
# }
```

In Python, from the images to an answer, for a folder with `0/cam0.png`,
`0/cam1.png`, …, `4/cam2.png`:

```python
"""Does a rig calibration still hold? check.py export.json snaps/"""

import json
import sys
from pathlib import Path

import numpy as np
import vision_calibration as vc
from PIL import Image

WARN_MM = 0.04  # an example: see below
target = {"kind": "puzzleboard", "layout": "puzzle_40x40", "cell_size_m": 0.002}  # your target

export = json.loads(Path(sys.argv[1]).read_text())
offsets = [[] for _ in export["cameras"]]  # per camera: (height, in plane), mm
for snap in sorted(p for p in Path(sys.argv[2]).iterdir() if p.is_dir()):
    features = []
    for camera in range(len(offsets)):
        image = np.asarray(Image.open(snap / f"cam{camera}.png").convert("L"))
        features.append(vc.detect_target(image, target).to_observation())
    check = vc.check_snap(export, features)
    print(f"snap {snap.name}: {check.reprojection.rms:.3f} px")
    for c in check.cameras:
        if isinstance(c.offset, vc.MeasuredCameraOffset):
            o = c.offset
            offsets[c.camera].append((abs(o.height_m) * 1e3, o.in_plane_m * 1e3))
            print(f"  cam{c.camera}: height {o.height_m * 1e3:+.3f} mm, in plane {o.in_plane_m * 1e3:.3f} mm")
        else:
            print(f"  cam{c.camera}: {c.offset.reason}")

for camera, values in enumerate(offsets):
    if len(values) < 3:
        print(f"cam{camera}: too few snaps")
        continue
    height, in_plane = np.median(values, axis=0)
    verdict = "ok" if max(height, in_plane) < WARN_MM else "OFF"
    print(f"cam{camera}: {verdict}, median height {height:.3f} mm, in plane {in_plane:.3f} mm")
```

The target needs labels that every camera reads alike, such as a PuzzleBoard, a
ChArUco board or a coded ring grid, and the images the size and cut they had in
the calibration. A `target_cover` and the blur shifts of the calibration are
applied. So use the target you calibrated with, or one of the same kind with the
same cover: detectors of different targets place their features a little
differently, and on some sensors the check shows it (see the limits below). With
blur shifts the detector must measure the blur, as in the calibration.

**Each camera** holds:

- `offset`: at the centre of the features the camera sees, how far its own pose
  puts the target from the shared one. `height_m` is along the target's normal,
  positive toward the camera, and `in_plane_m` across it. The σ of each is what
  the noise of the features explains.
- Or a `reason` why there is no offset: too few features (`min_features`, 10),
  features that do not determine a pose, or no other camera to compare with.
- `reprojection`: the distances to the features at the shared pose, pixels.
- `outliers`: bad detections, which are left out. They are found among the
  features of the same camera, so a camera that has moved is not taken for a set
  of bad detections.

### The procedure

When: after the calibration, after mounting, after transport, after a knock, and
at regular intervals.

1. **Take five snaps**, at five different poses. Tilt the target by 10° to 30°
   in some of them. In each snap two cameras or more must see the target, and
   each camera must see a good part of it in three snaps or more. The target
   must not move while the cameras take their images.
2. **Run the check on each snap**, and take for each camera the median of its
   heights, without their sign, and of its in-plane offsets, as the script does.
3. **Compare the medians with your limits.** Above them, take new snaps. When
   they say the same, calibrate again.
4. **Look at a single snap that is far off** the others. The cause is often a
   bad detection or a target that moved. Take it again.

The first check, right after the calibration, gives the numbers of your sensor
in good order. Set the limits from them, at about twice the largest median, and
from the accuracy you need.

**An example of limits**, for one sensor with three cameras at 0.2 m from the
target. Five calibrations of it were each checked on the snaps of the other
four. Then an error was put into one of them, in the first camera, to see what a
sensor that has changed would show:

| | Largest median of five snaps | Largest single value |
|---|---:|---:|
| in good order, 20 checks | up to 0.026 mm | up to 0.108 mm |
| turned by 0.2 mrad | 0.018 to 0.026 mm | 0.071 mm |
| turned by 0.5 mrad | 0.043 to 0.061 mm | 0.121 mm |
| moved sideways by 0.1 mm | 0.050 to 0.073 mm | 0.084 mm |
| moved along its axis by 0.1 mm | 0.037 to 0.076 mm | 0.118 mm |
| focal length 0.1 % too long | 0.070 to 0.102 mm | 0.168 mm |

There, a warning at 0.04 mm finds a turn of 0.5 mrad, and it did not fire in any
of the 20 checks in good order. The single value of 0.108 mm came from a camera
with 53 features in that snap, and no limit on single snaps would tell it from a
real error. A turn of 0.2 mrad is below what five snaps can show.

**The limit belongs to the sensor.** On a rig of six tilted cameras the largest
median in good order was 0.057 mm over 26 pairs of calibrations, so 0.04 mm would
warn half the time or more. A limit of 0.06 mm did not fire in good order, and
found one camera turned by 0.5 mrad in about 80 % of the checks and by 1 mrad in
all. That holds for the kind of target it was calibrated with. Calibrated on rings and
checked on a PuzzleBoard, or the other way round, the medians there reached
0.22 mm with nothing wrong; on the three-camera sensor, the kind of target made
no such difference.

**Which camera has moved?** The shared pose is a compromise of all cameras, so
an offset says that the cameras disagree. With three cameras or more the one
that has moved mostly has the largest offset. Two cameras cannot say it. When
both see the same part of the target from two sides, a sideways motion of one
also moves the point where their rays meet, and both show a height larger than
the motion.

### With lasers

Take the camera part as above. For the lasers, take snaps with the target square
to the sensor, where no laser reflects into its camera. A snap with glare is not
judged: change the pose a little and take it again. Each snap is a target image
and a laser image per camera, and the target must not move between them.

Extract the lines as you did for the calibration, and pass their pixels. If the
calibration was made with `line_sigma_px`, correct the new lines first with
`correct_pattern_shift`, the same value and the snap's own target images
([Lines That Fall on the Pattern](manifest_laser.md#lines-that-fall-on-the-pattern)):

```python
check = vc.check_snap(lasers_export, features, laser_pixels)  # (N, 2) pixels or None per camera
for c in check.crossings:
    print(c.cameras, f"{c.distance_m * 1e3:+.3f} mm")
for line in check.lines:
    print(line.camera, f"{np.median(line.height_m) * 1e3:+.3f} mm")
```

`crossings` and `lines` are those of [laser lines that
cross](#laser-lines-that-cross), here on a view the sheets were not fitted to.
The heights are against the pose the cameras found, so they also show an error
that all lasers share, which the crossings do not. As above, compare with the
numbers right after the calibration. If only the laser part is off, calibrate
the lasers; if the camera part is off, calibrate both.

### What it cannot see

- **An error that moves all cameras alike.** The pose of the target takes it up.
- **The hand-eye.** The robot has no part in the check. Take a few robot poses
  and calibrate the hand-eye again to check that.
- **The size of the target, when it is the one you calibrated with.** An error
  of the calibration's scale shows only on a target whose true size is known
  better.

There is no verdict, and `assess` does not read snaps: what is acceptable
depends on the sensor and on what it measures.

## Not applicable is not a pass

A check whose inputs the result does not carry is `not_applicable`, with the
reason in its message, and does not count toward the verdict:

- no image size for the camera: the projection and coverage checks;
- no stated σ₀ and no stated point covariances: the variance factor;
- no covariance (the uncertainty is unavailable): the checks that read it;
- a camera whose parameters the final solve held fixed — the rig and rig
  hand-eye workflows by default — has no covariance to project or
  correlate;
- no second-order prediction (more than 64 shared parameters, noise-free
  data, or a covariance assembled from others, such as a rig laserline's
  planes with the rig calibration's share): covariance linearity;
- no laser lines of several cameras, none that cross in three views or more,
  or only crossings near the laser's mirror reflection: laser crossing. A
  result of version 1.8.0 or older on a covered target may lack the lasers'
  apexes; calibrate again to add them.

The report's `verdict` is the worst status of the checks that were
assessed. A report in which no check could be assessed is `warn`, since then
nothing vouches for the result.

## Image sizes

A camera's image size comes from the result's image manifest when its frames
are regions of a larger image (all of the same size), and otherwise from
`image_sizes`. Sizes that disagree, regions of different sizes, or a list
with the wrong number of cameras are an error rather than a guess.

## In JSON

The report serializes as

```json
{
  "verdict": "warn",
  "checks": [
    {"kind": "observability", "status": "pass", "message": "..."},
    {"kind": "feature_coverage", "camera": 0, "status": "warn",
     "measurement": {"value": 0.44, "threshold": 0.5, "unit": "fraction"},
     "message": "features reached 21 of 48 cells (8 × 6) of the image, 44 %"}
  ]
}
```

and the thresholds as

```json
{
  "expected_feature_noise_px": null,
  "variance_test_alpha": 0.01,
  "max_projection_sigma_px": 1.0,
  "coverage_warn_below": 0.5,
  "coverage_fail_below": 0.3,
  "max_view_residual": 3.0,
  "max_parameter_correlation": 0.99,
  "max_second_order_scatter": 1.2,
  "max_sigma_inflation": 7.0
}
```

where an absent field takes its default. `laser_crossing_warn_m`,
`laser_crossing_fail_m` (metres) and `min_mirror_angle_deg` are left out
while they have their defaults: none, none and 20.

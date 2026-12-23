# A Laser Rig on a Covered Target

This chapter is a recipe, from the capture to the checked result, for one
common device: several cameras behind tilted lenses (Scheimpflug), each with
its own laser line, on a robot, looking at a pattern on an e-ink display. The
display's front glass, and any protective film on it, lies between the pattern
and everything that looks at it. The recipe accounts for that layer, for where
the laser light scatters on it, and for the point each laser's fan spreads
from.

Every file it needs is on this page, complete. Copy them, change what is
marked, and run one script. The theory is elsewhere and linked where it
matters.

You need `vision-calibration` **1.5.0** or newer (the first version that
models a laser line on the pattern under a cover) and Python 3.11 or newer:

```bash
pip install "vision-calibration>=1.5"
```

The files below were run as they stand on a synthetic three-camera rig: 16
robot poses, 720 × 540 images rendered through a 1.5 mm cover of index 1.5,
known cameras, planes and apexes. Numbers quoted as "on the synthetic rig"
come from it. The dimensions, apexes and thickness in the files are that
rig's, not those of any product: **replace them with your device's**.

## What you need to know beforehand

The library refuses to guess these, or cannot notice that they are wrong.
Collect them before the capture.

| What | Goes in | How to get it |
|---|---|---|
| Target geometry: marker pitch, radii, rows, columns | `[target]` | From the program that drew the pattern: the pitch in display pixels times the display's pixel size. An error here scales everything ([An E-Ink Reader as the Target](display_target.md#drawing-the-pattern)). |
| Cover thickness | `target_cover.thickness` | The total of the **solid** layers over the pattern: front glass, adhesive and the protective film on top, from datasheets or a caliper. One number for the whole stack; do not count an air gap ([A display is a stack of layers](target_cover.md#a-display-is-a-stack-of-layers)). |
| Refractive index | `target_cover.refractive_index` | Leave it at 1.5 for glass, acrylic, PET and optical adhesive. The result hardly depends on it. |
| Where the laser line scatters | `target_cover.laser_scatter` | Look at the laser images: [The scatter surface](#the-scatter-surface). |
| Each laser's apex | `laser_apexes_cam` | From the mechanical design: [The laser apex](#the-laser-apex). |
| The robot's pose convention | `[pose_convention]` | From the robot's manual: which transform, which rotation format, metres or millimetres. |
| The mounting | `handeye_init.handeye_mode` | `eye_in_hand`: the cameras move with the robot and the target stands still. `eye_to_hand`: the target moves with the robot. |

## What to capture

At **every robot pose**, with the robot standing still, record three things:

1. a **target frame** of every camera: the pattern shown, the lasers off;
2. a **laser frame** of every camera: its own laser on and no other line in
   its image, the display showing a **blank light screen**, short exposure, the
   line not saturated;
3. the **robot's pose**.

Do not touch the target between the first pose and the last, and do not move
the robot between the two frames of one pose.

- **15 to 30 poses.** Turn the rig about at least two axes, tilt it 15–30°
  both ways, and move it so that every camera sees the pattern in its whole
  image ([Capturing Calibration Images](capture.md)).
- **Vary the distance** over the depth range the sensor measures in. A laser
  plane is fitted to the lines it draws on the target at different heights
  and tilts; poses at one distance and one tilt draw nearly the same line,
  and leave the plane free to turn about it.
- **Keep the origin dots in view.** A plain ring grid is located by the three
  dots at its centre; a view in which a camera does not see them is lost for
  that camera.
- **Take one extra laser frame with the pattern shown** and a strip of matte
  tape across the line. It is not used in the calibration; it decides the
  scatter surface. Keep it outside the camera folders: a laser frame without a
  target frame of the same number is an error.

The recipe expects this folder. The number in a file name is the pose's id in
`poses.csv`:

```text
my_rig/
  cameras.toml             stage 1: manifest
  cameras_config.toml      stage 1: configuration
  lasers.toml              stage 2: manifest
  lasers_config.toml       stage 2: configuration
  poses.csv                one robot pose per row
  cam0/target_000.png      target frame of camera 0 at pose 000
  cam0/laser_000.png       laser frame of camera 0 at pose 000
  cam0/target_001.png
  ...
  cam1/target_000.png
  ...
calibrate_laser_rig.py     the script below
```

`poses.csv` for this example, millimetres and a quaternion:

```text
id,x,y,z,qx,qy,qz,qw
000,653.976515,172.693561,358.519703,0.769445297,0.534313026,-0.036012339,0.348089982
001,641.320838,193.352129,325.830735,0.628493068,0.694807630,-0.055478617,0.345196965
```

## Why two stages

The calibration runs twice:

1. **`rig_handeye`** calibrates the cameras, their positions in the rig, the
   hand-eye and the target poses from the target frames.
2. **`rig_laserline_device`** holds that result and fits one plane per camera
   to the laser frames.

One workflow, `rig_handeye_laserline`, solves everything at once, but it does
not support the [blur shift](blur_shift.md). Behind a tilted sensor the focus
changes across the image, and the feature centres move with the blur; the
recipe corrects that with `target.blur_shift`, and the joint workflow refuses
it (`handeye.target.blur_shift: the joint laser calibration does not support a
blur shift`). Two stages also let you check the cameras before anything is
built on them. The planes' uncertainty is still complete: stage 2 takes the
covariance of stage 1 along, so each plane's standard deviation includes the
cameras' share. After any change to stage 1, run stage 2 again; the script
always runs both.

## The files

### Stage 1: the cameras

`cameras.toml`, the [manifest](manifest.md): what was captured.

```toml
version = 1
topology = "rig_handeye"

[target]                          # your pattern
kind = "ringgrid"
lattice = "rect"
coding = { plain = { origin_dots = true } }
rows = 28
long_row_cols = 28                # columns, on a rectangular lattice
pitch_m = 0.004                   # metres, like every length named _m
marker_outer_radius_m = 0.0014
marker_inner_radius_m = 0.0007

[target_cover]                    # the glass and film over the pattern
thickness = { kind = "stated", thickness_m = 0.0015 }
refractive_index = 1.5
laser_scatter = "pattern"         # stage 1 only passes it on; stage 2 needs it

[detector]
min_features_per_view = 8

[detector.ringgrid]
center_method = "photometric"
min_confidence = 0.30

[robot_poses]
path = "poses.csv"
format = "csv"

[robot_poses.columns]             # your file's column names
pose_id = "id"
tx = "x"
ty = "y"
tz = "z"
rotation = ["qx", "qy", "qz", "qw"]

[pose_convention]                 # your robot's convention
transform = "t_base_tcp"          # the tool's pose in the base frame
rotation_format = "quat_xyzw"
translation_units = "mm"

[pose_pairing]                    # the number in the file name is the pose's id
kind = "shared_filename_token"
regex = '^(?:target|laser)_(?<view>\d+)\.png$'
group = "view"

[[cameras]]                       # one entry per camera, always in this order
id = "cam0"
images = { kind = "glob", pattern = "cam0/target_*.png" }

[[cameras]]
id = "cam1"
images = { kind = "glob", pattern = "cam1/target_*.png" }

[[cameras]]
id = "cam2"
images = { kind = "glob", pattern = "cam2/target_*.png" }
```

`cameras_config.toml`: how to calibrate it. Only what differs from the
workflow's defaults, plus two defaults worth stating.

```toml
[camera.model]
projection = "pinhole"
distortion = "brown_conrady5"
sensor = "scheimpflug"            # the tilted sensor

[camera.fix]                      # held at zero (the default for a tilted sensor)
distortion = ["k3", "p1", "p2"]

[handeye_init]
handeye_mode = "eye_in_hand"      # the default; "eye_to_hand" if the target moves

[target.blur_shift]               # an empty table switches the correction on
```

Why these settings:

- **`center_method = "photometric"`** fits the blurred ring instead of its
  edges, and measures each ring's blur, which `target.blur_shift` needs.
  Without it the run stops with `a blur shift needs the blur of every
  feature`.
- **`min_confidence = 0.30`** drops the defocused rings, whose centres are off
  systematically. This is advice for laser rigs: on two captures of one real
  rig, calibrated separately, the laser planes were about 0.2 mm apart with
  the detector's own floor and 0.03 mm apart with 0.30, while the laser
  residual was the same. It does not make the cameras predict all markers
  better in general. If it leaves too few rings, lower it, and check with
  [two captures](#compare-two-captures).
- **`min_features_per_view = 8`** drops a camera's view with only a handful of
  rings, which is more likely misread than useful.
- **`p1` and `p2` held**: free tangential distortion imitates a sensor tilt,
  and the principal point then wanders by tens of pixels between captures at
  an unchanged residual ([The camera model](display_target.md#the-camera-model)).
- **`target.blur_shift`** needs the blur to vary across the image, as it does
  behind a tilted sensor. If yours does not, the run says so and you remove
  the table.
- **The cover** is declared once, in `cameras.toml`. Stage 2 reads it from the
  result of stage 1.

If you do not know the thickness, a rig can estimate it: write
`thickness = { kind = "estimate", initial_m = 0.0015 }`, run stage 1, and read
`target_cover` in the result. On the synthetic rig, started from 1.0 mm, it
came out as 1.502 mm. It absorbs other errors of the model too, so prefer a
stated value when you have one, and use the estimate to check it.

### Stage 2: the lasers

`lasers.toml`. The target, detector, robot and pairing tables **must be those
of stage 1**: stage 2 finds each laser frame's target pose by looking up its
view in the result of stage 1. What is new is `upstream_calibration`, `[laser]`
and `laser_images`; what is gone is `[target_cover]`, which this workflow
refuses.

```toml
version = 1
topology = "rig_laserline_device"
upstream_calibration = "cameras_export.json"   # stage 1 writes it

[target]                          # as in cameras.toml
kind = "ringgrid"
lattice = "rect"
coding = { plain = { origin_dots = true } }
rows = 28
long_row_cols = 28
pitch_m = 0.004
marker_outer_radius_m = 0.0014
marker_inner_radius_m = 0.0007

[detector]                        # as in cameras.toml
min_features_per_view = 8

[detector.ringgrid]
center_method = "photometric"
min_confidence = 0.30

[laser]
scan_axis = "cols"                # the line runs left to right; "rows" if up and down
min_points = 100                  # a laser frame with fewer points is left out

[robot_poses]                     # as in cameras.toml
path = "poses.csv"
format = "csv"

[robot_poses.columns]
pose_id = "id"
tx = "x"
ty = "y"
tz = "z"
rotation = ["qx", "qy", "qz", "qw"]

[pose_convention]                 # as in cameras.toml
transform = "t_base_tcp"
rotation_format = "quat_xyzw"
translation_units = "mm"

[pose_pairing]                    # as in cameras.toml: it reads both file names
kind = "shared_filename_token"
regex = '^(?:target|laser)_(?<view>\d+)\.png$'
group = "view"

[[cameras]]                       # the same cameras in the same order
id = "cam0"
images = { kind = "glob", pattern = "cam0/target_*.png" }
laser_images = { kind = "glob", pattern = "cam0/laser_*.png" }

[[cameras]]
id = "cam1"
images = { kind = "glob", pattern = "cam1/target_*.png" }
laser_images = { kind = "glob", pattern = "cam1/laser_*.png" }

[[cameras]]
id = "cam2"
images = { kind = "glob", pattern = "cam2/target_*.png" }
laser_images = { kind = "glob", pattern = "cam2/laser_*.png" }
```

`lasers_config.toml`: the apexes, one `[x, y, z]` per camera in the order of
`[[cameras]]`, in **metres**, each in **its own camera's frame**. Six cameras
need six rows.

```toml
laser_apexes_cam = [
  [ 0.000, 0.060,  0.000],        # cam0: 60 mm from its camera, down in the image
  [ 0.004, 0.058,  0.003],        # cam1
  [-0.003, 0.061, -0.002],        # cam2
]
```

With `laser_scatter = "cover_top"` the apexes are not needed; leave the file
empty.

### Other layouts

- **Files without a number**, or numbers that differ between cameras: use
  `[pose_pairing]` with `kind = "by_index"` and no `regex` or `group`. The
  i-th image of every camera, sorted by name, then belongs to the i-th row of
  the pose file, so every camera needs an image at every pose.
- **All cameras in one strip image**: give every camera the same `pattern` and
  its part of the image as `roi_xywh = [x, y, width, height]`
  ([Laser Datasets](manifest_laser.md)). The calibration then works in the
  coordinates of that part.
- **A nested 4×4 matrix per pose** in a JSON file, or Euler angles: see
  [`robot_poses`](manifest_reference.md#robotposesource) and
  [`rotation_format`](manifest_reference.md#rotationformat).

The manifests can be checked before any detection, without the script:

```bash
vcal check my_rig/cameras.toml
vcal check my_rig/lasers.toml
```

`vcal run my_rig/cameras.toml -c my_rig/cameras_config.toml -o my_rig/stage1`
also runs stage 1, and its `calibration.json` serves as `upstream_calibration`.
Stage 2 cannot run from `vcal`: finding the line in the laser image is the one
step the library leaves to you, so it needs a script.

## The script

`calibrate_laser_rig.py` runs both stages. `LaserLine` is the line extractor.
It is a plain one: background-subtracted centroid per column, saturated
columns skipped. It works on a single bright line over a dark background.
Replace the body of `extract` if you have a better one, and change `name` with
it.

```python
"""Calibrate a laser rig on a covered target: the cameras, then the laser planes.

    python calibrate_laser_rig.py my_rig

Needs Python 3.11 and `pip install "vision-calibration>=1.5"`.
"""

import json
import sys
import tomllib
from pathlib import Path

import numpy as np
import vision_calibration as vc
from vision_calibration.dataset_runner import patched_config


class LaserLine:
    """The laser line's sub-pixel centre: one point per image column (or per
    row, with `scan_axis = "rows"` in the manifest's `[laser]` table)."""

    def __init__(self, min_contrast=30.0, saturated=250, half_window=8, floor=0.2):
        self.min_contrast = min_contrast  # peak above background, gray levels
        self.saturated = saturated  # a column that reaches this level is skipped
        self.half_window = half_window  # px either side of the peak
        self.floor = floor  # part of the peak ignored, which leaves out the halo
        # The detection cache is keyed by this name and the manifest's [laser]
        # table, not by the settings above: they have to be in the name.
        self.name = f"laser-line-v1-{min_contrast}-{saturated}-{half_window}-{floor}"

    def extract(self, image, spec):
        """`image` is (H, W) uint8; returns (N, 2) points (x, y) in pixels."""
        rows = spec["scan_axis"] == "rows"
        values = (image.T if rows else image).astype(float)
        background = np.median(values, axis=0)
        peak = values.argmax(axis=0)
        w = self.half_window
        points = []
        for col, row in enumerate(peak):
            if row < w or row + w >= values.shape[0]:
                continue  # the line is cut by the image border
            window = values[row - w : row + w + 1, col]
            contrast = window[w] - background[col]
            if contrast < self.min_contrast or window[w] >= self.saturated:
                continue
            weight = np.clip(window - background[col] - self.floor * contrast, 0.0, None)
            centre = row + weight @ np.arange(-w, w + 1) / weight.sum()
            points.append((centre, col) if rows else (col, centre))
        return np.array(points, dtype=float).reshape(-1, 2)


def load_config(topology, path):
    """A workflow's defaults with the changes of a TOML file (as `vcal run -c`)."""
    return patched_config(topology, tomllib.loads(path.read_text(encoding="utf-8")))


def calibrate_cameras(folder, cache):
    """Stage 1: cameras, mounts, hand-eye. Writes `cameras_export.json`."""
    run = vc.calibrate_dataset(
        folder / "cameras.toml",
        load_config("rig_handeye", folder / "cameras_config.toml"),
        cache=cache,
    )
    result = run.export
    (folder / "cameras_export.json").write_text(json.dumps(result.to_payload()))

    print(f"cameras: {run.usable_views} of {run.total_views} views used")
    for r in run.rejected:
        print(f"  left out: camera {r.camera} {r.path.name}: {r.reason}")
    for i, error in enumerate(result.per_cam_reproj_errors):
        print(f"  cam{i}: mean reprojection error {error:.3f} px")
    robot = result.robot_refinement
    if robot is not None:  # how far the solve had to move the robot's poses
        moved = np.array(robot.deltas)  # rotation vector (rad), translation (m)
        rot, trans = (np.linalg.norm(part, axis=1).max() for part in (moved[:, :3], moved[:, 3:]))
        print(f"  largest robot pose correction: {np.degrees(rot):.3f}° and {trans * 1e3:.3f} mm")
    report = vc.assess(result, image_sizes=run.image_sizes)
    print(f"  verdict: {report.verdict}")
    for check in report.checks:
        if check.status in ("warn", "fail"):
            print(f"    {check.status} {check.kind}: {check.message}")
    return result


def calibrate_lasers(folder, cache):
    """Stage 2: one laser plane per camera, the cameras held at stage 1."""
    config = load_config("rig_laserline_device", folder / "lasers_config.toml")
    if any(abs(x) > 1.0 for apex in config.laser_apexes_cam for x in apex):
        sys.exit("laser_apexes_cam is in metres; the library does not check the size")
    run = vc.calibrate_dataset(
        folder / "lasers.toml", config, cache=cache, laser_extractor=LaserLine()
    )
    result = run.export
    (folder / "lasers_export.json").write_text(json.dumps(result.export))
    return config, result


def plane_sigma(uncertainty, camera, point):
    """σ of the plane's position at `point` (camera frame, metres), metres."""
    at = [uncertainty.labels.index(f"cam{camera}.plane.{c}") for c in ("nx", "ny", "nz", "d")]
    covariance = np.array(uncertainty.covariance)[np.ix_(at, at)]
    g = np.append(point, 1.0)
    return float(np.sqrt(g @ covariance @ g))


def report_lasers(config, result):
    cover, scatter = result.target_cover, result.laser_scatter
    print(f"lasers: cover {cover.thickness_m * 1e3:.2f} mm, line on {scatter}")
    apexes = config.laser_apexes_cam or [None] * len(result.laser_planes_cam)  # none: cover_top
    for i, (plane, apex) in enumerate(zip(result.laser_planes_cam, apexes)):
        n, d = np.array(plane.normal_xyz), plane.distance  # n · p + d = 0, metres
        print(f"  cam{i}: n = ({n[0]:+.6f}, {n[1]:+.6f}, {n[2]:+.6f}), d = {d * 1e3:+.4f} mm")
        errors = result.per_cam_stats[i].per_view_laser_errors
        print(
            f"        laser residual: mean {result.per_cam_stats[i].mean_laser_error:.3f} px,"
            f" worst view {max(errors):.3f} px"
        )
        if abs(n[2]) > 1e-6:
            on_axis = np.array([0.0, 0.0, -d / n[2]])  # where the plane cuts the optical axis
            text = f"        crosses the optical axis at {on_axis[2] * 1e3:.2f} mm"
            if result.uncertainty.available:
                sigma = plane_sigma(result.uncertainty, i, on_axis)
                text += f", σ of the plane there {sigma * 1e3:.4f} mm"
            print(text)
        if apex is not None:
            print(f"        stated apex: {(n @ np.array(apex) + d) * 1e3:+.2f} mm off the plane")
    if not result.uncertainty.available:
        print(f"  no uncertainty: {result.uncertainty.reason} {result.uncertainty.reason_labels}")


def main():
    folder = Path(sys.argv[1])
    cache = vc.FsDetectionCache(folder / ".detections")
    calibrate_cameras(folder, cache)
    report_lasers(*calibrate_lasers(folder, cache))


if __name__ == "__main__":
    main()
```

```bash
python calibrate_laser_rig.py my_rig
```

On the synthetic rig it prints:

```text
cameras: 15 of 16 views used
  left out: camera 1 target_002.png: too_few_features
  left out: camera 0 target_008.png: too_few_features
  left out: camera 2 target_011.png: too_few_features
  left out: camera 0 target_014.png: too_few_features
  left out: camera 1 target_014.png: too_few_features
  left out: camera 2 target_014.png: too_few_features
  cam0: mean reprojection error 0.011 px
  cam1: mean reprojection error 0.011 px
  cam2: mean reprojection error 0.011 px
  largest robot pose correction: 0.000° and 0.083 mm
  verdict: pass
lasers: cover 1.50 mm, line on pattern
  cam0: n = (+0.019159, +0.957630, +0.287362), d = -57.4606 mm
        laser residual: mean 0.018 px, worst view 0.022 px
        crosses the optical axis at 199.96 mm, σ of the plane there 0.0051 mm
        stated apex: -0.00 mm off the plane
  cam1: n = (+0.002738, -0.961896, -0.273400), d = +56.6041 mm
        laser residual: mean 0.016 px, worst view 0.023 px
        crosses the optical axis at 207.04 mm, σ of the plane there 0.0053 mm
        stated apex: +0.00 mm off the plane
  cam2: n = (-0.024681, +0.962007, +0.271906), d = -58.2164 mm
        laser residual: mean 0.016 px, worst view 0.022 px
        crosses the optical axis at 214.10 mm, σ of the plane there 0.0052 mm
        stated apex: -0.00 mm off the plane
```

The planes agree with the true ones to 14 µm on the optical axis, within three
of their stated standard deviations.

The first run detects the target in every image, which takes minutes. The
detections are kept in `my_rig/.detections`, so later runs start at the solve.
**Extracted laser points are cached too, under the extractor's `name` and the
`[laser]` table.** If you change the extractor's code or its settings and not
its name, the run uses the old points. The class above puts its settings in
the name for that reason; when you change its code, change the `v1`.

### What the result holds

`lasers_export.json` is the calibration of the sensor:

| Field | Meaning |
|---|---|
| `laser_planes_cam` | One plane per camera in its camera frame: unit `normal` $n$ and `distance` $d$ with $n \cdot p + d = 0$, metres. In Python `normal_xyz` and `distance`. The sign of the pair is arbitrary. |
| `laser_planes_rig` | The same planes in the rig frame, which is camera 0's. |
| `cameras`, `cam_se3_rig` | The camera models and positions of stage 1. |
| `uncertainty` | The covariance of the planes with the cameras (`cam0.plane.nx` … `cam0.plane.d`, `cam0.fx`, …), stage 1's share included. Metres and pixels. |
| `per_cam_stats` | Per camera `mean_laser_error` and `per_view_laser_errors`, in pixels (in metres with `laser_residual_type = "point_to_plane"`). |
| `target_cover`, `laser_scatter` | What was assumed about the cover. |

The hand-eye is in stage 1's `cameras_export.json`, under `handeye`. Keep both
files.

### Measuring with it

A laser pixel becomes a 3D point where its viewing ray meets the plane. The
object being measured has no cover, so no refraction enters here.

```python
"""Laser pixels to points: in the rig frame, and in the robot's base frame."""

import json
import sys
from pathlib import Path

import numpy as np
import vision_calibration as vc
from vision_calibration import mvg

folder = Path(sys.argv[1])
cameras = json.loads((folder / "cameras_export.json").read_text())
lasers = json.loads((folder / "lasers_export.json").read_text())

noise = mvg.PointCovariance.isotropic(0.1)  # σ of your line centre, px
pixels = [(0, (360.0, 270.0)), (1, (360.0, 270.0))]  # (camera index, (x, y)) of one capture
observations = [mvg.LaserObservation(camera, xy, noise) for camera, xy in pixels]

in_rig = mvg.triangulate_laser(lasers, observations)
for i, p in enumerate(in_rig.points):
    sigma = np.sqrt(np.diag(in_rig.point_covariance(i)))
    print(f"cam{p.camera} rig frame: {p.point * 1e3} mm, σ {sigma * 1e3} mm")


def matrix(pose):
    """An export's pose as a (4, 4) matrix; quaternion x, y, z, w."""
    x, y, z, w = pose["rotation"]
    m = np.eye(4)
    m[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    m[:3, 3] = pose["translation"]
    return m


gripper_se3_rig = matrix(cameras["handeye"]["gripper_se3_rig"])
base_se3_gripper = np.eye(4)  # the robot's pose at this capture, metres
rig_se3_base = np.linalg.inv(base_se3_gripper @ gripper_se3_rig)
in_base = mvg.triangulate_laser(lasers, observations, [rig_se3_base])
print("base frame:", [p.point.round(6).tolist() for p in in_base.points])
```

`p.point` is in metres, with a covariance that includes the calibration's
([Laser Points with σ](mvg_pose.md#laser-points-with-σ)). The points in the
base frame are computed with the hand-eye and robot pose taken as exact. With
`eye_to_hand` the rig stands in the base frame, and `handeye` holds
`rig_se3_base` itself: use that matrix and no robot pose.

### In Rust

The same two runs. The extractor implements `LaserPixelExtractor`; this one is
as plain as it can be (the pixels above half of the peak).

```rust,no_run
use std::path::Path;
use vision_calibration::dataset::{LaserExtractionSpec, ProblemKind};
use vision_calibration::dataset_runner::{
    CalibrationConfig, CalibrationExport, ConfigPatch, DatasetRun, LaserPixelExtractor,
};
use vision_calibration::detect::GrayImageView;

struct LaserLine;

impl LaserPixelExtractor for LaserLine {
    fn name(&self) -> &str {
        "laser-line-v1" // part of the cache key: change it with the code
    }

    fn extract(
        &self,
        image: GrayImageView<'_>,
        _spec: &LaserExtractionSpec,
    ) -> Result<Vec<[f64; 2]>, Box<dyn std::error::Error + Send + Sync>> {
        let (width, height) = (image.width() as usize, image.height() as usize);
        let mut points = Vec::new();
        for x in 0..width {
            let column = (0..height).map(|y| f64::from(image.pixels()[y * width + x]));
            let peak = column.clone().fold(0.0, f64::max);
            if !(50.0..250.0).contains(&peak) {
                continue; // no line, or saturated
            }
            let (mut sum, mut moment) = (0.0, 0.0);
            for (y, value) in column.enumerate().filter(|(_, v)| *v > 0.5 * peak) {
                sum += value;
                moment += value * y as f64;
            }
            points.push([x as f64, moment / sum]);
        }
        Ok(points)
    }
}

fn main() -> anyhow::Result<()> {
    let folder = Path::new("my_rig");
    let config = |kind, file| -> anyhow::Result<CalibrationConfig> {
        let patch = ConfigPatch::from_toml_str(&std::fs::read_to_string(folder.join(file))?)?;
        Ok(CalibrationConfig::patched(kind, &patch)?)
    };

    let cameras = DatasetRun::from_manifest(folder.join("cameras.toml"))?
        .config(config(ProblemKind::RigHandeye, "cameras_config.toml")?)
        .cache_dir(".detections")
        .calibrate()?;
    std::fs::write(folder.join("cameras_export.json"), serde_json::to_string(&cameras.export)?)?;

    let lasers = DatasetRun::from_manifest(folder.join("lasers.toml"))?
        .config(config(ProblemKind::RigLaserlineDevice, "lasers_config.toml")?)
        .cache_dir(".detections")
        .laser_extractor(&LaserLine)
        .calibrate()?;
    if let CalibrationExport::RigLaserlineDevice(export) = &lasers.export {
        for (i, plane) in export.laser_planes_cam.iter().enumerate() {
            println!("cam{i}: n = {:?}, d = {} m", plane.normal(), plane.distance());
        }
    }
    std::fs::write(folder.join("lasers_export.json"), serde_json::to_string(&lasers.export)?)?;
    Ok(())
}
```

## The laser apex

A line laser spreads its light as a fan. The **apex** is the point the fan's
rays spread from: the line-forming lens (Powell or cylindrical) at the laser's
exit window.

**Why it is needed.** In air the fan is a flat sheet. Entering the cover, each
ray refracts by its own angle, and the sheet stops being flat. To compute
where the light lands on the pattern, the model needs to know where each ray
came from. A line that scatters on the *top* of the cover never enters it, and
needs no apex.

**Which frame.** The frame of the laser's own camera, in metres:

- the origin is the camera's centre of projection, inside the lens (roughly
  its entrance pupil), not the sensor and not the housing's corner;
- $+x$ points right and $+y$ down in the image, $+z$ forward along the
  **lens axis**. The tilt of a Scheimpflug sensor does not turn this frame.

A laser mounted 60 mm to the side toward which image rows increase is
`[0.0, 0.060, 0.0]`; on the opposite side, `[0.0, -0.060, 0.0]`.

**Where it comes from.** The mechanical design: take the laser's exit window
and the lens position from the drawing of the unit and express one relative to
the other. A ruler does as well. Units of one design share their apexes.

**How accurate.** A few millimetres are plenty. On the synthetic rig, moving
every apex by 10 mm along any axis moved the planes by less than 1 µm. That
is also why it is stated and not estimated, and why **a wrong apex does not
show in the residual**: with the apexes given in millimetres instead of metres
(60 m away) the planes moved by up to 5 µm and the residual by hundredths of a
pixel. A wide fan or a steep angle makes it matter more
([The apex](target_cover.md#laser-lines-on-a-covered-target)).

**How to check it.** The laser starts at the apex, so the fitted plane must
pass near it. The script prints how far off the plane the stated apex lies. A
few millimetres is the accuracy of your drawing. Tens of millimetres mean a
flipped axis, the wrong camera's apex, or millimetres for metres.

## The scatter surface

`laser_scatter` says where the bright line you see actually is:

- **`"pattern"`**: the light passes the clear glass and lights the pigment
  under it. The usual case for an e-ink display with a clear front, glossy
  film included.
- **`"cover_top"`**: the top surface is matte (an anti-glare film or an etched
  glass) and the light scatters there, above the pattern.

**The fit does not tell you which one is right.** On the synthetic rig, whose
line is on the pattern, declaring `cover_top` moved every plane by 0.27 to
0.29 mm and raised the laser residual from 0.02 to 0.03–0.04 px, which looks
like a good calibration. On captures of a real rig the same mistake moved the
planes by about 0.2 mm.

Decide by looking at the extra laser frame, taken with the pattern shown and a
strip of **matte tape** across the line:

| You see | Then |
|---|---|
| The line is bright over the light areas of the pattern and dim over the dark ones | It is on the pattern: `"pattern"` |
| The line is equally bright over light and dark | It is on the top surface: `"cover_top"` |
| The line jumps sideways where it crosses onto the tape | It is on the pattern beside the tape (on the tape it is on the top): `"pattern"` |
| The line runs on across the edge of the tape without a step | It is on the top on both sides: `"cover_top"` |

The tape is itself about 0.05 mm thick, so look for a step of a good fraction
of the cover's thickness, not for the last tenth of a pixel. A protective film
added later can change the answer: a matte film turns `"pattern"` into
`"cover_top"`, and any film adds to the thickness.

## Judging the result

In this order:

1. **Stage 1's verdict and residuals.** `verdict: pass`, and a mean
   reprojection error alike for all cameras. One camera much worse than the
   others has a problem of its own. [Judging a Result](quality.md) explains
   each check.
2. **The largest robot pose correction.** The solve may correct each robot pose
   for the robot's own error. A correction should be of the size of that error:
   tenths of a millimetre, hundredths of a degree. **A wrong pose convention or
   mounting shows here, and not in the reprojection error**: on the synthetic
   rig, `t_tcp_base` for `t_base_tcp`, `eye_to_hand` for `eye_in_hand`, or the
   quaternion read in the wrong order each left the reprojection error at
   0.011 px, with corrections of 25 to 36° and 40 to 82 mm.
3. **How many views were used**, and which were left out. A few lost at strong
   tilt are normal. A camera's laser frame counts only at a pose where that
   camera found the target too.
4. **The laser residual, per view.** `per_view_laser_errors` should be alike;
   one bad view points at a bad line extraction or a target that moved. The
   list holds only the views the camera was fitted on, in capture order, so its
   positions are not view numbers.
5. **The distance from the stated apex to the plane**: millimetres.
6. **The plane's σ.** It is the noise's effect only. A wrong cover, scatter
   surface or target pitch is not in it.
7. **Two captures against each other**, below. This is the check that finds
   what the residuals hide.
8. **A known object.** Two captures of the same display share the errors of its
   pitch and its thickness. For absolute accuracy, scan a reference part.

What a wrong thickness does, on the synthetic rig (true thickness 1.5 mm):

| Declared | Reprojection error | Planes move by |
|---|---:|---:|
| 1.5 mm | 0.011 px | |
| 1.6 mm | 0.013 px | 0.01 to 0.04 mm |
| 1.35 mm | 0.014 px | 0.02 to 0.07 mm |
| 1.5 mm, index 1.55 | 0.011 px | under 0.01 mm |
| no cover | 0.086 px | 0.2 to 0.6 mm |

Stage 2 also reports a reprojection error (`mean_reproj_error`,
`per_cam_reproj_errors`). It leaves the blur shift out, so with
`target.blur_shift` it differs from stage 1's and is usually larger. Judge the
cameras by stage 1's.

### Compare two captures

Capture the target twice, calibrate each folder on its own, and compare the
planes over the depth you measure in:

```python
"""How far apart two calibrations of one rig put each laser plane.

    python compare_planes.py capture_a/lasers_export.json capture_b/lasers_export.json 0.19 0.21
"""

import json
import sys
from pathlib import Path

import numpy as np
import vision_calibration as vc

a, b = (json.loads(Path(p).read_text()) for p in sys.argv[1:3])
near, far = (float(z) for z in sys.argv[3:5])  # the depth range you measure in, metres

for i, (camera, plane_a, plane_b) in enumerate(
    zip(a["cameras"], a["laser_planes_cam"], b["laser_planes_cam"])
):
    n, d = np.array(plane_a["normal"]), plane_a["distance"]
    m, e = np.array(plane_b["normal"]), plane_b["distance"]
    if n @ m < 0:
        m, e = -m, -e  # the same plane with its normal the other way
    u, v = np.meshgrid(np.linspace(0, 719, 25), np.linspace(0, 539, 25))  # your image size, less one
    _, rays = vc.CameraModel(camera).unproject(np.column_stack([u.ravel(), v.ravel()]))
    depth = -d / (rays @ n)  # camera A's rays, cut by plane A
    points = (depth[:, None] * rays)[(depth > near) & (depth < far)]
    gap = (points @ m + e) * 1e3
    print(f"cam{i}: mean {gap.mean():+.3f} mm, largest {np.abs(gap).max():.3f} mm ({len(gap)} points)")
```

```bash
python compare_planes.py capture_a/lasers_export.json capture_b/lasers_export.json 0.19 0.21
```

On two synthetic captures of the same rig:

```text
cam0: mean -0.009 mm, largest 0.010 mm (56 points)
cam1: mean -0.003 mm, largest 0.003 mm (56 points)
cam2: mean -0.008 mm, largest 0.008 mm (55 points)
```

A good pair of real captures gave 0.03 mm. If yours differ by a tenth of a
millimetre or more, tune the detector
floor `min_confidence` (0.1 to 0.4) and choose the value for which the two
captures agree best, not the one with the lowest residual.

## Troubleshooting

Messages are quoted without their `calibration failed: invalid input:` or
`manifest validation failed:` prefix. In Python most of them arrive as a
`ValueError`, those of the dataset as a `RunError`.

| Symptom | Cause | Fix |
|---|---|---|
| ``laser_apexes_cam: a laser line that scatters on the pattern under a cover (`laser_scatter: pattern`) needs the apex of each laser's fan …`` | No apexes in stage 2's configuration, or the configuration was not passed to the run | Add `laser_apexes_cam` to `lasers_config.toml` |
| `laser_apexes_cam: 2 apexes for 3 cameras; give one per camera, in its frame` | One row per camera is missing | One `[x, y, z]` per `[[cameras]]` entry, in the same order |
| `upstream.laser_scatter: a laser line on a covered target needs where it scatters …` | Stage 1 ran with a cover but without `laser_scatter`. Stage 1 does not complain; stage 2 does | Add it to `[target_cover]` in `cameras.toml` and run **stage 1 again** (the detections are cached) |
| `topology RigLaserlineDevice does not use target_cover` | `[target_cover]` in `lasers.toml` | Remove it; it comes from stage 1 |
| ``unknown field `target`, expected one of `laser_apexes_cam`, `optimize`, `solver` `` | Camera or cover settings in `lasers_config.toml` | They belong to `cameras_config.toml` |
| `handeye.target.blur_shift: the joint laser calibration does not support a blur shift` | `rig_handeye_laserline` with the settings of stage 1 | Use the two stages |
| `a RigLaserlineDevice manifest needs a laser-line extractor` | Stage 2 run from `vcal`, or `calibrate_dataset` without `laser_extractor` | Use the script |
| `topology RigHandeye does not use laser` | `[laser]` or `laser_images` in `cameras.toml` | They belong to `lasers.toml` |
| `target.cover: the config's cover (…) differs from the manifest's target_cover (…); declare it in one place` | The cover is in both files of stage 1 | Keep the one in `cameras.toml` |
| ``AskUserError: … shared_filename_token pairing needs a pose_id column mapping …`` | `robot_poses.columns` has no `pose_id` | Name the id column, or pair `by_index` |
| `camera 0: a blur shift needs the blur of every feature, and 538 of 538 features have none` | `center_method` is not `"photometric"` | Set it |
| `camera 0: the feature blur widths vary by … of their mean, below 0.05; a blur shift is then a principal-point shift and cannot be estimated` | The image is equally sharp everywhere | Remove `[target.blur_shift]` |
| `upstream calibration …: read failed: No such file or directory` | Stage 1 has not run, or wrote elsewhere | Run stage 1; the path is relative to `lasers.toml` |
| `upstream calibration …: view "003" matches 0 of its views (by image or pairing token) …` | Stage 1 has no such view: images were added since, or `[detector]`, `[target]` or the files differ between the two manifests | Make them the same and run stage 1 again |
| `laser pairing failed: camera "cam0": laser token "099" (from "laser_099.png") matches no target view …` | A laser frame without a target frame of the same number | Move it out of the folder |
| `camera "cam0": only 0/15 views had >= min_points laser pixels` | The extractor found no line: too dark, saturated, near the border, or the wrong `scan_axis` | Plot `LaserLine().extract(image, {"scan_axis": "cols"})` over one image; adjust `min_contrast`, the exposure or `scan_axis` |
| A change of the extractor changes nothing | Cached points of the same `name` | Change the name, or delete `.detections` |
| Many views left out with `too_few_features` | Rings too blurred for the confidence floor, the origin dots outside the image, or a wrong `[target]` | Look at the images; lower `min_confidence`; check rows, columns and radii |
| The residuals are good, but the largest robot pose correction is degrees or centimetres | A wrong `[pose_convention]` or `handeye_mode`: the solve moved the robot's poses until they fitted | Correct the convention; do not use the hand-eye of that run |
| Reprojection errors of astronomical size, and the `observability` check fails | The wrong `translation_units` | `"mm"` or `"m"`, as in the pose file |
| The apex lies tens of millimetres off the plane | Flipped axis, the wrong camera's apex, or millimetres | See [The laser apex](#the-laser-apex) |
| Good residuals, but measured heights are off by a constant 0.1 to 0.3 mm | The wrong `laser_scatter`, a wrong thickness, or no cover declared | See [The scatter surface](#the-scatter-surface); measure the thickness, film included |
| Two captures disagree by 0.1 mm or more with good residuals | Defocused rings pull the cameras | Raise `min_confidence`; free no more distortion terms; capture with a smaller aperture |

## Checking the files in Rust

The four files of this page, checked the way a run checks them before it reads
an image:

```rust
use vision_calibration::dataset::{DatasetSpec, ProblemKind, validate};
use vision_calibration::dataset_runner::{CalibrationConfig, ConfigPatch};
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let page = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../book/src/covered_laser_rig.md"));
# let fence = "`".repeat(3);
# let files: Vec<&str> = page
#     .split(&format!("\n{fence}toml\n"))
#     .skip(1)
#     .map(|rest| rest.split(&format!("\n{fence}")).next().unwrap())
#     .collect();
# assert_eq!(files.len(), 4);
# let [cameras_toml, cameras_config_toml, lasers_toml, lasers_config_toml] = files[..] else { panic!() };

// Each `*_toml` is the text of the file of that name.
let cameras: DatasetSpec = toml::from_str(cameras_toml)?;
validate(&cameras)?;
let lasers: DatasetSpec = toml::from_str(lasers_toml)?;
validate(&lasers)?;
assert_eq!(cameras.cameras.len(), lasers.cameras.len());

let cameras_config = ConfigPatch::from_toml_str(cameras_config_toml)?;
CalibrationConfig::patched(ProblemKind::RigHandeye, &cameras_config)?;
let lasers_config = ConfigPatch::from_toml_str(lasers_config_toml)?;
CalibrationConfig::patched(ProblemKind::RigLaserlineDevice, &lasers_config)?;

// The joint workflow refuses the blur shift of stage 1.
let joint = ConfigPatch::from_toml_str("[handeye.target.blur_shift]")?;
assert!(CalibrationConfig::patched(ProblemKind::RigHandeyeLaserline, &joint).is_err());
# // The tables both manifests share are the same.
# let shared = |spec: &DatasetSpec| serde_json::json!([
#     spec.target, spec.detector, spec.robot_poses, spec.pose_convention, spec.pose_pairing
# ]);
# assert_eq!(shared(&cameras), shared(&lasers));
# Ok(())
# }
```

# vision-calibration

Camera calibration from images to a result you can judge: intrinsics,
distortion, rig, hand-eye and laser-plane geometry, each parameter with its σ,
and a pass, warn or fail verdict.

[Live demo](https://vitalyvorobyev.github.io/calibration-rs/demo/) ·
[Book](https://vitalyvorobyev.github.io/calibration-rs/book/) ·
[Source](https://github.com/VitalyVorobyev/calibration-rs)

![Calibration Studio showing a chessboard image with an arrow at every corner: the reprojection error of the calibrated camera](https://raw.githubusercontent.com/VitalyVorobyev/calibration-rs/main/book/src/img/studio-residuals.png)

## Quick start

```bash
pip install vision-calibration
```

A synthetic camera, 16 noisy views of a board, and the camera recovered from
them:

```python
import numpy as np
import vision_calibration as vc

# A synthetic camera, and a board of 10 x 7 points, 30 mm apart.
truth = vc.CameraModel(vc.CameraParams(
    intrinsics=vc.PinholeIntrinsics(fx=800.0, fy=780.0, cx=640.0, cy=360.0),
    distortion=vc.NoDistortion(),
))
board = np.array([(0.03 * i, 0.03 * j, 0.0) for j in range(7) for i in range(10)])
noise = np.random.default_rng(0)


def view(yaw, tilt, x, y):
    """The board turned by yaw and tilt (radians), centred at (x, y), 0.5 m away."""
    c, s, ct, st = np.cos(yaw), np.sin(yaw), np.cos(tilt), np.sin(tilt)
    rotation = np.array([[c, s * st, s * ct], [0, ct, -st], [-s, c * st, c * ct]])
    points = (board - board.mean(axis=0)) @ rotation.T + [x, y, 0.5]
    pixels = truth.project(points) + noise.normal(0.0, 0.1, (len(board), 2))
    return vc.PlanarView(observation=vc.Observation(points_3d=board, points_2d=pixels))


views = [
    view(yaw, tilt, x, y)
    for yaw, tilt in [(-0.4, 0.0), (0.4, 0.0), (0.0, -0.4), (0.0, 0.4)]
    for x, y in [(-0.2, -0.08), (0.2, -0.08), (-0.2, 0.08), (0.2, 0.08)]
]
dataset = vc.PlanarIntrinsicsInput(views=views)
result = vc.planar_intrinsics.run_calibration(dataset)

k, sigma = result.camera.intrinsics, result.uncertainty.std_dev
print(f"fx = {k.fx:.2f} ± {sigma('fx'):.2f} px, cx = {k.cx:.2f} ± {sigma('cx'):.2f} px")
print(f"mean reprojection error: {result.mean_reproj_error:.2f} px")
print("verdict:", vc.assess(result, image_sizes=[(1280, 720)]).verdict)
```

```text
fx = 799.65 ± 0.47 px, cx = 640.02 ± 0.32 px
mean reprojection error: 0.12 px
verdict: pass
```

The views tilt the board about both of its axes: views that are all
fronto-parallel do not determine the intrinsics, and raise a `ValueError` that
says so.

The package also installs `vcal`, which calibrates a folder of images without
code:

```bash
vcal run "$(vcal sample fetch opencv_left)" -o out
```

## Workflows

The package exposes the calibration workflows of the `vision-calibration` Rust
crate, with the Rust names: a one-call runner and a step-by-step session per
workflow, manifest-driven runs from a folder of images, the target detectors
on numpy images, and calibrated cameras that project numpy arrays.

| Runner | Session | Workflow |
|---|---|---|
| `planar_intrinsics.run_calibration` | `PlanarIntrinsicsSession` | Planar intrinsics (pinhole or tilted Scheimpflug sensor) |
| `single_cam_handeye.run_calibration` | `SingleCamHandeyeSession` | Single-camera hand-eye |
| `laserline_device.run_calibration` | `LaserlineDeviceSession` | Camera + laser plane |
| `rig_extrinsics.run_calibration` | `RigExtrinsicsSession` | Multi-camera rig extrinsics |
| `rig_handeye.run_calibration` | `RigHandeyeSession` | Rig + hand-eye |
| `rig_laserline_device.run_calibration` | `RigLaserlineDeviceSession` | Rig laser plane (frozen rig hand-eye input) |
| `rig_handeye_laserline.run_calibration` | `RigHandeyeLaserlineSession` | Joint rig + hand-eye + laser plane |

Each runner takes the workflow's input and an optional config:

```python
config = vc.PlanarIntrinsicsConfig(
    optimize=vc.PlanarOptimizeConfig(reprojection_loss=vc.robust_huber(1.0)),
    solver=vc.SolverConfig(max_iters=80),
)
result = vc.planar_intrinsics.run_calibration(dataset, config)
```

Tilted (Scheimpflug) sensor: select it in the camera model. By default the
tilt is refined and only the leading distortion terms are free; list parameter
names in `CameraFix` (for example `CameraFix(sensor=["tilt_x"])`) to fix others.
Select it with `vc.CameraConfig(model=vc.CameraModelSpec(sensor="scheimpflug"))`.

Every workflow takes its camera model the same way: the single-camera
hand-eye and laserline-device configs have a `camera` field, and the rig
configs take the same `camera` for every rig camera, plus `camera_overrides`
to give individual cameras their own model and fix lists
(`vc.CameraOverride(camera=1, model=vc.CameraModelSpec(sensor="scheimpflug"))`).
Results report each camera as a `CameraParams`: its intrinsics plus one model per
slot (`projection`, `distortion`, `sensor`), as configured.

A target behind glass (a display's front, a protective plate): declare the
cover in the config's `target` group. One camera takes its thickness as
stated, a rig can estimate it, and a laser workflow also needs where the
laser line scatters and, for a line on the pattern, each laser's apex in its
camera's frame (metres):

```python
import vision_calibration as vc

handeye = vc.SingleCamHandeyeConfig()
handeye.target.cover = vc.TargetCoverSpec.stated(0.0015)

rig = vc.RigExtrinsicsConfig()
rig.target.cover = vc.TargetCoverSpec.estimated(0.0)

device = vc.LaserlineDeviceConfig()
device.target.cover = vc.TargetCoverSpec.stated(0.0015, laser_scatter="pattern")
device.laser_apex = (0.0, 0.05, 0.0)
```

Results carry the cover they modelled as `target_cover`. The book's
[A Target Behind Glass](https://vitalyvorobyev.github.io/calibration-rs/book/target_cover.html)
has the model and how to choose the surface.

## Sessions and steps

A session runs a workflow step by step, with the Rust step names. Each step
takes its options (a dataclass; `None` fields keep the config) and returns its
result as a dataclass; the `*_with_seed` steps take manual-init seeds. The
problem's results and its own seeds live in its module
(`vision_calibration.rig_extrinsics`, ...); the intrinsics seeds several
problems share, `IntrinsicsManualInit` (one camera) and
`RigIntrinsicsManualInit` (each camera of a rig), sit next to the step options
at the top level.

```python
import vision_calibration as vc

session = vc.PlanarIntrinsicsSession()
session.set_input(dataset)
init = session.step_init_with_seed(
    vc.IntrinsicsManualInit(
        intrinsics=vc.PinholeIntrinsics(fx=800.0, fy=800.0, cx=640.0, cy=360.0)
    )
)
session.step_optimize(vc.IntrinsicsOptimizeOptions(max_iters=100))
result = session.export()
for entry in session.log:  # the init log and the solve notes
    print(entry.operation, entry.notes)
saved = session.to_json()  # resume later with PlanarIntrinsicsSession.from_json
```

## Manifests and detection

`calibrate_dataset` runs a dataset manifest (TOML or JSON) end to end:
detection, the problem's input, calibration and export. `sniff_folder` drafts
a manifest from a folder; `FsDetectionCache` keeps detections between runs.
A manifest that leaves a convention open raises `AskUserError` (a `RunError`)
naming the field to set; other runner failures raise `RunError` with a `kind`.

<!-- not run: downloads a sample dataset -->
```python
manifest = vc.samples.fetch("kuka_1")       # a sample dataset, downloaded once
cache = vc.FsDetectionCache("cache/kuka_1")
result = vc.calibrate_dataset(manifest, cache=cache).export
```

`vc.samples.catalogue()` lists the sample datasets with their licence and
citation.

The laser topologies take a `laser_extractor`: any object with a `name` and an
`extract(image, spec)` method returning the laser line's `(N, 2)` pixels.
`detect_target` runs a manifest's target detector on one `(H, W)` `uint8`
image and returns `Features` (`image_xy` and `world_xyz` arrays):

<!-- not run: needs an image, `gray` -->
```python
features = vc.detect_target(gray, {"kind": "chessboard", "rows": 17, "cols": 28, "square_size_m": 0.02})
view = vc.PlanarView(observation=features.to_observation())
```

## Cameras and residuals

`CameraModel` builds a calibrated camera (any distortion model, identity or
Scheimpflug sensor) and projects numpy arrays: `project` `(N, 3) -> (N, 2)`,
`unproject` to ray origins and directions, and `undistort` to an ideal pinhole
image with the same intrinsics. Every result's `per_feature_residuals` holds
the per-corner and per-laser-pixel residuals as numpy tables.

```python
cam = vc.CameraModel(result.camera)
pixels = cam.project([(0.0, 0.0, 1.0), (0.1, 0.0, 1.0)])  # camera-frame points
res = result.per_feature_residuals
print(res.target.error_px.max(), res.target.observed_px.shape)
```

## Files for other tools

`interchange` writes a result as OpenCV, ROS `camera_info` or Kalibr files,
and reads such files as a `DeviceSeed`, a starting point for a calibration:

```python
from vision_calibration import interchange

out = interchange.export_calibration(result, ["left"], [(1280, 720)], "opencv")
print(out.files[0].file_name, "without", out.omitted)
seed = interchange.import_seed(out.files, "opencv").seed
```

```text
left.yml without ['uncertainty']
```

The file's camera is exactly the calibration's: a coefficient the format has
no place for is a `ValueError`. The book's
[OpenCV, ROS and Kalibr Files](https://vitalyvorobyev.github.io/calibration-rs/book/interchange.html)
has the models of each format.

## Uncertainty

Every result reports how well the data determines its parameters:
`result.uncertainty` holds the covariance of the estimated parameters, the
noise level the residuals imply and, when no covariance can be given, the
reason. `vc.projection_uncertainty(result, (width, height))` turns it into the
standard deviation, in pixels, with which the camera places a ray in its image.

```python
u = result.uncertainty
if u.available:
    print(f"fx = {result.camera.intrinsics.fx:.1f} +- {u.std_dev('fx'):.2f} px")
    print(f"corr(fx, cx) = {u.correlation('fx', 'cx'):.2f}")
else:
    print("no covariance:", u.reason, u.reason_labels)
p = vc.projection_uncertainty(result, (1280, 720))
print(f"projection sigma: centre {p.center:.3f} px, max {p.max:.3f} px")
```

Labels are parameter names such as `"fx"`, `"k1"` or `"tilt_x"` (rig results
prefix a camera, `"cam1.fx"`). The book's Uncertainty part explains how to read
these numbers, the unavailable reasons and the rig caveats.

## Multiple-view geometry

`vision_calibration.mvg` measures with a calibration: it takes a calibration
result and returns triangulated points, object poses, bundle adjustments and
laser points with their covariance (the calibration's share included),
distances, angles and plane fits with their σ, stereo rectification and dense
block matching. Poses are `4x4` numpy matrices and every σ is a numpy array.

<!-- not run: needs a calibrated stereo rig and its matched pixels -->
```python
import numpy as np
from vision_calibration import mvg

noise = mvg.reprojection_noise(result, camera=0)
tracks = [[mvg.RigObservation(0, 0, px0, noise), mvg.RigObservation(0, 1, px1, noise)]
          for px0, px1 in pixel_pairs]
found = mvg.triangulate(result, np.eye(4), tracks)
length = mvg.distance(mvg.PointSet.from_triangulation(found), 0, 1)
print(f"{length.value:.4f} m +- {length.sigma:.4f} m")
```

## Building from source

```bash
maturin develop -m crates/vision-calibration-py/Cargo.toml
```

## Runnable Python examples

Workflow examples live in `crates/vision-calibration-py/examples/` and mirror the
Rust examples in `crates/vision-calibration/examples/`. The real-image examples
need the detector extras (`pip install "vision-calibration[examples]"`)
and the datasets under `data/` in the repository.

```bash
for f in crates/vision-calibration-py/examples/*.py; do python "$f"; done
```

`vision_calibration.types` is an advanced-interop surface for raw serde payloads;
prefer the typed dataclasses/models for new code. Its `TypedDict`s are
generated from the JSON Schemas of the Rust types (`cargo xtask emit-schemas`
writes them, and CI fails when they are stale), so each carries its Rust name
and shape: `PlanarIntrinsicsConfig`, `CameraParams`, `Iso3`, and one
`<Enum>_<Variant>` type per variant of an enum with data, such as
`RobustLoss_Huber`.

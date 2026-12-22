# OpenCV, ROS and Kalibr Files

A calibration can leave the library as the file another tool reads, and a
calibration made elsewhere can start one here:

| Format | Named | Files |
|---|---|---|
| OpenCV `cv::FileStorage` YAML, with the keys of OpenCV's calibration tutorial | `opencv` | `<camera>.yml` per camera |
| ROS `camera_info`, as `camera_calibration_parsers` reads it | `ros` | `<camera>.yaml` per camera |
| Kalibr's camera chain | `kalibr` | `camchain.yaml` |

The format is always named, never detected: OpenCV and ROS files have keys in
common.

## Writing

From a project's run, whose record names the cameras and their image sizes:

```bash
vcal export stereo/runs/run-003 --format opencv -o for_opencv
```

```text
not in the OpenCV YAML files: uncertainty
wrote for_opencv/left.yml
wrote for_opencv/right.yml
```

An export outside a project needs the names and sizes:

```bash
vcal export out/calibration.json --format ros -o for_ros \
    --camera-ids left,right --image-sizes 640x480,640x480
```

From code, the files come back as text:

```rust,no_run
use vision_calibration::interchange::{InterchangeExportOptions, InterchangeFormat, export_run};

# fn main() -> Result<(), Box<dyn std::error::Error>> {
let files = export_run(
    "stereo/runs/run-003",
    InterchangeFormat::OpencvYaml,
    &InterchangeExportOptions::new(),
)?;
for file in &files.files {
    std::fs::write(&file.file_name, &file.text)?;
}
println!("not in the files: {}", files.omitted.join(", "));
# Ok(())
# }
```

```python
from pathlib import Path
from vision_calibration import interchange

out = interchange.export_calibration(result, ["left", "right"], [(640, 480)] * 2, "opencv")
for file in out.files:
    Path(file.file_name).write_text(file.text, encoding="utf-8")
print("not in the files:", out.omitted)
```

`export_calibration` takes any calibration result with the cameras' ids and
image sizes, `export_run` a project's run.

### The camera is exactly the calibration's

The file holds the calibrated camera, or there is no file. A camera is
written when every coefficient the format has no place for is zero:

| Camera | OpenCV | ROS | Kalibr |
|---|---|---|---|
| Pinhole, Brown-Conrady | 5 coefficients | `plumb_bob` | `radtan`, when `k3` is 0 |
| Pinhole, rational | 8 coefficients | `rational_polynomial` | no |
| Pinhole, thin prism | 12 coefficients | no | no |
| Pinhole, tilted (Scheimpflug) sensor | 14 coefficients | no | no |
| Fisheye (equidistant, Kannala-Brandt) | `fisheye_model: 1` | `equidistant` | `equidistant` |

The division model and a fisheye with another distortion have no place in any
of them. A camera that does not fit is an error that names the coefficient;
no model is refitted to a simpler one, since the file could not say by how
much it is off. To hand such a camera over, calibrate again with a model the
format has. For Kalibr that is the default configuration, which holds `k3` at
zero (`camera.fix.distortion: ["k3"]`).

### What stays behind

The files do not hold everything a calibration has. What is left out is
listed, and the cameras do not depend on any of it:

- `uncertainty`: no format has a place for it. Each file says so in a comment;
  keep the calibration's own export for it.
- `handeye` and `<camera>.laser_plane`.
- `<camera>.cam_se3_rig` in ROS files: a ROS stereo pair states its baseline
  through a rectification, and these files are the monocular form
  (`rectification_matrix` the identity, `projection_matrix` `[K | 0]`).
  In OpenCV and Kalibr files it is listed for the first camera only, when the
  calibration's rig frame is not that camera's: the files' rig frame is.
- `target_cover` and `<camera>.blur_shift`: they describe how the target was
  seen, not the camera. A program that detects the same blurred features still
  sees [their shift](blur_shift.md).

### The poses of a rig

In an OpenCV file, every camera after the first has `reference_camera` (the
first camera's id), `R`, `T` and `translation_unit: "m"`, in the direction
`stereoCalibrate` returns them:

$$x_i = R\, x_{\text{ref}} + T$$

In a Kalibr file every camera after the first has `T_cn_cnm1`, which takes the
coordinates of the camera before it to its own, in metres.

### Using the files

**OpenCV**, here from Python:

```python
import cv2

def read(path):
    fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
    return {key: fs.getNode(key).mat() for key in ("camera_matrix", "distortion_coefficients", "R", "T")}

left, right = read("left.yml"), read("right.yml")
rectified = cv2.stereoRectify(
    left["camera_matrix"], left["distortion_coefficients"],
    right["camera_matrix"], right["distortion_coefficients"],
    (640, 480), right["R"], right["T"],
)
```

A file with `fisheye_model: 1` belongs to the functions of `cv2.fisheye`. They
and Kalibr's equidistant model compute the angle to the axis as
`atan(r / z)`, so they cover less than 90° from the axis, however wide the
calibrated lens.

**ROS**: `<camera>.yaml` is the file a camera driver's `camera_info_url` names;
`camera_name` is the camera's id. For a fisheye (`equidistant`) camera, note
that the Python `image_geometry.PinholeCameraModel` of ROS 2 Jazzy
(`image_geometry` 4.1) undistorts with the pinhole model whatever
`distortion_model` says, and is off by many pixels: pass `K` and `D` to
`cv2.fisheye` instead.

**Kalibr** numbers the cameras: the ids are in comments. Its tools that read
images from a bag also need each camera's `rostopic`, which a calibration does
not know; add it by hand.

## Reading

The cameras of such files become a [seed](manual_init.md#starting-from-a-previous-calibration):
a starting point for a calibration, not a calibration. It has no uncertainty,
and it does not become a run.

```bash
vcal seed from-files left.yml right.yml --format opencv --translation-unit mm -o seed.json
vcal run stereo/dataset.toml --seed seed.json
```

One file per camera, in camera order, or the one Kalibr chain. The first
camera's frame is the seed's rig frame. In Rust:

```rust
use vision_calibration::interchange::{
    InterchangeFile, InterchangeFormat, InterchangeImportOptions, import_seed,
};

# fn main() -> Result<(), Box<dyn std::error::Error>> {
# let text = "%YAML:1.0
# ---
# image_width: 640
# image_height: 480
# camera_matrix: !!opencv-matrix
#    rows: 3
#    cols: 3
#    dt: d
#    data: [ 533.5, 0., 341.9, 0., 533.6, 233.8, 0., 0., 1. ]
# distortion_coefficients: !!opencv-matrix
#    rows: 5
#    cols: 1
#    dt: d
#    data: [ -2.9e-01, 1.0e-01, 1.0e-03, -2.0e-04, 0. ]
# avg_reprojection_error: 2.0e-01
# ";
# let read = |name: &str| InterchangeFile::new(name, text);
// From disk: InterchangeFile::read("left.yml")?
let import = import_seed(
    &[read("left.yml")],
    InterchangeFormat::OpencvYaml,
    &InterchangeImportOptions::new(),
)?;
let seed = import.seed; // a DeviceSeed, for DatasetRun::seed or a session
assert_eq!(seed.cameras[0].id, "left");
assert_eq!(import.omitted, ["left.avg_reprojection_error"]);
# Ok(())
# }
```

and in Python:

```python
import vision_calibration as vc
from vision_calibration import interchange

files = [interchange.InterchangeFile.read(name) for name in ("left.yml", "right.yml")]
seed = interchange.import_seed(files, "opencv", translation_unit="mm").seed
run = vc.calibrate_dataset("stereo/dataset.toml", seed=seed)
```

The keys that were not read are listed in `omitted`. Among them are a ROS
rectification that is not the monocular form, and Kalibr's `T_cam_imu`.

### What a file leaves open

Nothing is guessed. What a file does not state is an option, and an option
that contradicts the file is an error:

| Option | When it is needed |
|---|---|
| `--camera-ids` | when the ids differ from the dataset's. Default: the file's name (OpenCV), `camera_name` (ROS), `cam0`, `cam1`, … (Kalibr) |
| `--image-sizes` | when a file has no image size |
| `--projection` | for an OpenCV file with four coefficients and no `fisheye_model`: `k1 k2 p1 p2` of a pinhole camera and `k1 k2 k3 k4` of a fisheye look the same |
| `--translation-unit` | for an OpenCV file with `T` and no `translation_unit`: `stereoCalibrate` uses the unit the board was given in |

### The model of a file

OpenCV writes 14 coefficients for a rational model alone, so their number does
not name the model. The ones that are not zero do: `k4` to `k6` the rational
model, `s1` to `s4` the thin-prism one, a tilt a Scheimpflug sensor. A
rational model with a thin prism is an error, since no camera here has both; a
skew is one too.

The calibration must be configured with the same model as the seed's lenses,
for example `camera.model.distortion = "rational8"`; otherwise the run says
which model it was given. `DeviceSeed::nominal` (`nominal()` in Python) keeps
only the intrinsics and the tilt, to start any other model.

Of Kalibr's models, `pinhole` with `radtan`, `equidistant` or `none` is read;
`omni`, `ds`, `eucm` and `fov` are errors, because the library does not have
those cameras.

## See Also

- [Seeding with Prior Knowledge](manual_init.md): what a seed does in each
  workflow.
- [Choosing a Distortion Model](distortion_selection.md).
- [The Command Line](cli.md).

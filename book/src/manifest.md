# The Dataset Manifest

A calibration dataset is a folder of images, usually a robot-pose file, and some knowledge only you have: what the target is, how big it is, which frame convention the robot controller uses. The **dataset manifest** (`DatasetSpec`, in the `vision-calibration-dataset` crate) is the one on-disk format that describes all of it. The manifest is *descriptive*, never prescriptive: your data stays where it is, and the manifest points at it.

The same manifest drives three front ends: the Rust [dataset runner](#running-a-manifest), the desktop app (which edits it in a schema-driven form) and the folder sniffer that writes a first draft.

A [project](projects.md) adds a history to a manifest: the configuration changes it is calibrated with, what to leave out and every run. Its project file references a manifest file like this one, or holds the manifest itself.

This chapter is the reference, section by section; [Writing a Dataset Manifest](manifest_tutorial.md) writes manifests for a camera, a stereo pair and a robot arm step by step.

## An Example

`data/kuka_1/dataset.toml` in the repository describes a single-camera hand-eye dataset: 30 chessboard images and a file with one robot pose per line.

```toml
version = 1
topology = "single_cam_handeye"
description = "kuka_1"

[[cameras]]
id = "cam0"
images = { kind = "glob", pattern = "*.png" }

[target]
kind = "chessboard"
rows = 17
cols = 28
square_size_m = 0.02

[robot_poses]
path = "RobotPosesVec.txt"
format = "rowmajor4x4"

[pose_pairing]
kind = "by_index"

[pose_convention]
transform = "t_base_tcp"
rotation_format = "matrix4x4_row_major"
translation_units = "m"
```

`version` is required and is the manifest format version, `1`; a manifest without it, or with another number, is rejected with a validation error naming the supported version. Paths are relative to the directory that holds the manifest unless they are absolute. TOML is the usual authoring format; the same structure is valid JSON, and a field reference generated from the JSON schema is in [Manifest Field Reference](manifest_reference.md).

## Topologies

`topology` selects the problem type the runner dispatches to. It describes the *data* (how many cameras, whether there are robot poses and laser frames), not the camera model: a tilted-sensor camera is a `planar_intrinsics` dataset whose calibration config names the sensor.

| `topology` | Problem type | Cameras | Robot poses | Laser images |
|---|---|---|---|---|
| `planar_intrinsics` | `PlanarIntrinsicsProblem` | exactly 1 | no | no |
| `single_cam_handeye` | `SingleCamHandeyeProblem` | exactly 1 | required | no |
| `laserline_device` | `LaserlineDeviceProblem` | exactly 1 | no | required |
| `rig_extrinsics` | `RigExtrinsicsProblem` | 2 or more | no | no |
| `rig_handeye` | `RigHandeyeProblem` | 2 or more | required | no |
| `rig_laserline_device` | `RigLaserlineDeviceProblem` | 2 or more | required | required |
| `rig_handeye_laserline` | `RigHandeyeLaserlineProblem` | 1 or more | required | required |

A field that the topology does not use is an error, not something silently ignored: `laser`, `upstream_calibration` and per-camera `laser_images` are rejected on the non-laser topologies, and `upstream_calibration` is also rejected on `laserline_device` and `rig_handeye_laserline`, which calibrate their own upstream geometry. `rig_laserline_device` is a second stage that needs `upstream_calibration`, the path to a frozen rig hand-eye export; see [Laser Datasets](manifest_laser.md).

## Cameras and Images

Each `[[cameras]]` entry has an `id` (unique; used in pairings and exports) and an `images` source:

- `{ kind = "glob", pattern = "cam0/*.png" }`: a shell glob, expanded relative to the manifest directory and sorted in natural order (`2.png` before `10.png`);
- `{ kind = "list", paths = ["a.png", "b.png"] }`: an explicit ordered list.

`roi_xywh = [x, y, w, h]` crops the image to a rectangle in source pixels before detection; the width and height must be non-zero. It is how one image holding several camera tiles becomes several cameras. Laser topologies add a `laser_images` source per camera with the same two forms.

## Target

`[target]` is tagged by `kind`: `chessboard`, `charuco`, `puzzleboard` or `ringgrid`, with the fields documented in [Calibration Targets and Detection](detection.md). It describes the board only, and an unknown key in it is an error. `[detector]` holds the optional detection settings: `min_features_per_view`, `measure_blur` (chessboard and PuzzleBoard), and the `[detector.chess_corners]` (chessboard and ChArUco) and `[detector.ringgrid]` (`center_method`, `min_confidence`, `covariance`) tables. A setting that would change anything for a target family that does not read it is an error. A detection setting written under `[target]` (`center_method`, `min_confidence`, `measure_blur`) is refused with a message naming its place under `[detector]`, such as `` `target.min_confidence` moved to `detector.ringgrid.min_confidence` ``.

A pattern behind a transparent layer (a display's front glass, a protective plate) adds a top-level `[target_cover]` table: `thickness` (`{ kind = "stated", thickness_m = … }`, or `{ kind = "estimate", initial_m = … }` for a rig), `refractive_index` (default 1.5) and, for the laser topologies, `laser_scatter` (`"cover_top"` or `"pattern"`). A topology that cannot use it refuses it at validation. [A Target Behind Glass](target_cover.md#declaring-a-cover) has an example and the model.

## Robot Poses

`[robot_poses]` points at the pose file; `[pose_convention]` says how to read it. **There are no defaults for the convention**: it is required whenever `robot_poses` is set, because a wrong guess (gripper in base or base in gripper, millimetres or metres) produces a plausible but wrong calibration.

| `format` | File | Notes |
|---|---|---|
| `rowmajor4x4` | headerless text, 16 floats per line | One row-major 4x4 homogeneous matrix per pose (KUKA-style exports). Needs `rotation_format = "matrix4x4_row_major"` and no `columns`. |
| `counted4x4` | headerless text, a count then that many 4x4 matrices | The layout of the robot-world hand-eye datasets of Tabb and Ahmad Yousef. Same requirements as `rowmajor4x4`. |
| `csv`, `json`, `jsonl` | tabular | Need a `columns` mapping, or `matrix_field` for rows that store the pose as one nested 4x4. |

The `[pose_convention]` table has three required fields:

- `transform`: which transform a row encodes. `t_base_tcp` is the gripper pose in the robot base frame (KUKA and UR controllers), `t_tcp_base` its inverse (some ABB exports), `t_world_tcp` and `t_tcp_world` the same two for a fixed world frame.
- `rotation_format`: `quat_xyzw`, `quat_wxyz`, `euler_xyz_deg`, `euler_xyz_rad`, `euler_zyx_deg`, `euler_zyx_rad`, `axis_angle_rad` or `matrix4x4_row_major`.
- `translation_units`: `m` or `mm`.

For tabular formats, `[robot_poses.columns]` maps your column names to `tx`, `ty`, `tz`, a `rotation` list whose length matches the rotation format, and an optional `pose_id`.

`[pose_pairing]` aligns images with each other and with pose rows:

- `{ kind = "by_index" }`: the i-th image of every camera pairs with pose row i; counts must match.
- `{ kind = "shared_filename_token", regex = "...", group = "..." }`: a regex with a named capture group extracts a view token from every filename (and the `pose_id` column of the pose file); the cameras and the poses must produce the same set of tokens.

## The Folder Sniffer

Writing a manifest by hand for a folder of 400 images is tedious, so `sniff_folder` writes a first draft:

```rust,no_run
use std::path::Path;
use vision_calibration::dataset::sniff_folder;
# fn main() -> anyhow::Result<()> {

let spec = sniff_folder(Path::new("data/my_dataset"))?;
println!("{:?}", spec.unresolved);
# Ok(())
# }
```

The same function is `vcal init` on the command line ([The Command Line](cli.md)) and the **Sniff folder** button of the app:

```bash
vcal init data/my_dataset        # writes data/my_dataset/dataset.toml
```

It reads the images' file names and folder structure, never their content (`png`, `jpg`, `jpeg`, `tif`, `tiff`, `bmp`; dot-files are skipped), and the other files' content only to find a robot-pose file. It reads the layout by its structure rather than from a list of known layouts:

- **Streams.** Each image path is split into literal text and numbers: a run of digits with an optional sign and decimal fraction (`0003`, `-2.5`, `1700000000.25`; a `-` right after a digit separates two numbers, as in `2025-01-01`). Images whose paths differ only in their numbers form a stream (`target_0003.png` and `target_0004.png`), so different literal text makes different streams (`target_*.png` beside `laser_*.png`). An image that fits no stream of two or more is left out, with a note, when its folder holds a stream.
- **Cameras.** A number whose values form a grid with the other numbers is a camera axis: one folder per camera (`cam1/0003.png`), one folder per capture holding one file per camera (`captures/0003/cam1.png`), flat files with a camera prefix or suffix (`Cam1_<time>.png`, `0003_cam1.png`). A camera's id is that run with the text before it (`cam1`, `Cam1`); streams in folders of their own take the folder's name (`leftcamera`), and a single camera is `cam0`. View tokens compare by value, so `0003`, `3` and `+3` are one view. Streams in different folders that share view tokens are cameras of one rig.
- **Frames of another kind.** Two streams in one folder that share view tokens are either one camera's target images and laser frames, or two cameras. The sniffer never picks one silently: it drafts one reading, offers the others, and leaves `cameras` open (below). A stream name containing `laser` only puts the laser reading first.
- **Images.** Each camera gets the simplest glob that matches exactly its images in the folder (`imgs/left/*.png`, `captures/*/cam1.png`, `cam0/[0-9]*.png`), else an explicit list.
- **A robot-pose file**: any non-image file a pose format reads, its format from its content: a JSON array (`json`), JSON objects one per line (`jsonl`), lines of 16 numbers (`rowmajor4x4`), a count followed by that many matrices (`counted4x4`), comma-separated lines (`csv`). A file whose name contains `pose` comes first, whatever it reads as. Any other counts only when its content decides it (matrices, or a header that maps to pose columns, below) and it holds one pose per view of the draft reading, so a manifest, an export, a single transform or a table of other numbers is never taken for poses; its path is then left in `_unresolved` for you to confirm, as it is when two files read as poses equally well (a note names them). The pose count rules out every reading with another number of views.
- **Pose columns.** A CSV file's header (its first line, unless that line is numbers: then the file has no header, every line is a pose, and the columns are left for you to name) or a JSON file's keys (of its first object) map to `robot_poses.columns` when every role is named once. Names match case-insensitively, with a unit suffix ignored (`x [mm]`, `x_mm`, `x(mm)`): the pose id is one of `id`, `pose_id`, `pose`, `index`, `idx`, `frame`, `frame_id`, `view`, `image`, `img`, `name`, `nr`, `no`, `n`; the translation is `x, y, z`, `tx, ty, tz`, `t_x, t_y, t_z`, `pos_x, pos_y, pos_z` or `px, py, pz`; the rotation is `a, b, c` (KUKA's angles, suggesting `euler_zyx_deg`), `qw, qx, qy, qz` (a quaternion, `quat_wxyz` or `quat_xyzw` by the order of its columns), `rx, ry, rz` (suggesting `axis_angle_rad`, as UR writes it) or `roll, pitch, yaw` (listed `yaw, pitch, roll`, suggesting `euler_zyx_deg`). The convention is then pre-filled: that rotation format, `t_base_tcp`, and `mm` when a translation exceeds 10, else `m`. A JSON file whose objects each hold one 4×4 matrix under one key (16 numbers, flat or four rows of four) gets that key as `matrix_field`. A mapped id column pairs the views only when its ids are the file names' view tokens; ids that number the rows pair them by order.
- **Pairing.** `by_index` only when every camera has every view and the images sort into the same view order everywhere, and the view token is a single index (or a pose file without ids requires it, or the token is in a folder name). When the view token is in the file names, a generated `shared_filename_token` regex pairs by it, so two cameras that each miss a different view still pair right; the regex compares the text, so it is generated only when every camera writes each token the same way (`0003` beside `3` pairs `by_index` over a complete grid, and stays open otherwise). Pose rows without ids pair by the images' order only when the images list in the order of their view numbers (signed numbers do not: `+5.0` lists before `-2.5`). Otherwise `pose_pairing` is left open, with a note saying why.
- **The topology** from the camera count, the laser frames and the presence of poses: one camera without poses is `planar_intrinsics`, with poses `single_cam_handeye`; several cameras with poses are `rig_handeye`, without `rig_extrinsics` (left open: they can also be independent single-camera calibrations); one camera with laser frames and no poses is `laserline_device`; laser frames with poses are `rig_handeye_laserline`; several cameras with laser frames and no poses are `rig_laserline_device` (left open: that second stage needs the rig's hand-eye calibration, which the folder does not hold). Cameras of which only some have laser frames leave the topology open too.
- **Tiles.** One image stream is one camera: the sniffer does not split an image that holds several cameras side by side. Set each tile by hand, as a camera entry with the same images and its own `roi_xywh`, or in Calibration Studio with the Layout step's tile control, which writes each tile's `roi_xywh`.

### Several readings

Some folders read more than one way from their names alone: a grid of 6 by 8 images is 6 cameras with 8 views or 8 cameras with 6, and a target and a laser stream look like two cameras. `sniff_folder_report` returns every reading: the draft (`spec`, the same as `sniff_folder`), the others (`alternatives`, each a `summary` and a complete `spec`), and `notes` (images left out, why a pairing is open, readings a pose file ruled out):

```rust,no_run
use std::path::Path;
use vision_calibration::dataset::sniff_folder_report;
# fn main() -> anyhow::Result<()> {

let report = sniff_folder_report(Path::new("data/my_dataset"))?;
for alternative in &report.alternatives {
    println!("also fits: {}", alternative.summary);
}
for note in &report.notes {
    println!("note: {note}");
}
# Ok(())
# }
```

When there are alternatives, every reading has `cameras` in its `_unresolved`: choosing one is the answer that clears it. `vcal init` and `vcal project init` list the readings and draft the one `--reading N` names; the app shows them in the new-project dialog. Python: `vc.sniff_folder_report(folder)`.

## The Unresolved-Fields Rule

Everything that needs domain knowledge is **never guessed**. The sniffer leaves a placeholder in the manifest (an empty chessboard, an incomplete convention) and records the dotted path of the field in the manifest's `_unresolved` list:

```toml
_unresolved = ["pose_convention.transform", "pose_convention.translation_units", "target"]
```

The placeholders exist only so that the manifest deserializes and a form has something to edit; they are never trusted numerically. **The runner refuses a manifest whose `_unresolved` list is not empty.** You resolve each field (fill in the target, confirm the convention) and delete the list.

The sniffer flags, as applicable:

| Path | Why it cannot be inferred |
|---|---|
| `cameras` | the file names fit more than one reading of the cameras (the report lists them) |
| `target` | board geometry is never inferred from images |
| `topology` | several cameras without poses can be a rig or independent single-camera calibrations |
| `pose_pairing` | the views and pose counts differ, or the cameras do not all have every view and the file names carry no view token the pairing can use |
| `pose_convention.transform`, `pose_convention.translation_units` | a pose file does not say which frame it expresses or its units (the sniffer pre-fills `t_base_tcp`, and `m` for a matrix file or the units the values' size suggests for a mapped header, but still asks you to confirm them) |
| `pose_convention.rotation_format` | a header's Euler or rotation-vector columns suggest a format the names do not decide (a quaternion's and a matrix's are decided) |
| `robot_poses.columns`, `pose_convention` | a tabular pose file whose header maps to no pose columns, or that has no header, needs a column mapping and a full convention (a note names the header) |
| `robot_poses.path` | the pose file was found by its content alone (its name does not contain `pose`), or another file reads as robot poses as well |

The same philosophy applies at run time. When the runner meets an ambiguity it cannot resolve from the manifest (for example a hand-eye manifest with no `pose_pairing`, or token pairing without a `pose_id` column) it returns `RunError::AskUser { field, prompt, suggestions }` instead of choosing. The app turns that into a dialog that asks you to pick one of the suggestions; library code decides what to do with it.

## Validation

`vision_calibration_dataset::validate(&spec)` checks the structural rules without touching the filesystem (it does not expand globs), and every runner converter calls it first. It returns a typed `ValidationError`: unresolved fields; a topology that needs robot poses and has none, or a camera count outside the topology's range; a missing `pose_convention`; duplicate camera ids; empty image sources; a rotation-column count that does not match the rotation format; tabular pose formats without `columns`; matrix formats with a `columns` mapping; degenerate ROIs; laser fields on a non-laser topology and missing laser sources on a laser one; out-of-range laser or detector parameters.

Each of these errors names the manifest field it is about: `field()` returns it as a dotted path (`target`, `robot_poses.columns.rotation`, `cameras[cam0].images`, a camera named by its id), so an editor can mark the field without reading the message. `RunError::field` does the same for the runner's errors (`pose_pairing.regex`, the `field` of an `AskUser` question) and returns `None` for an error about the images, the detections or the run itself; `ProjectError::field` names a field of the project file (`device.id`, `exclude.images[0]`) or of the manifest. In Python the exceptions carry it as `field`.

```rust
use vision_calibration::dataset::{DatasetSpec, validate};

# fn main() -> Result<(), Box<dyn std::error::Error>> {
let spec: DatasetSpec = serde_json::from_value(serde_json::json!({
    "version": 1,
    "topology": "planar_intrinsics",
    "cameras": [{ "id": "cam0", "images": { "kind": "glob", "pattern": "*.png" } }],
    "target": { "kind": "chessboard", "rows": 1, "cols": 8, "square_size_m": 0.03 },
}))?;
let err = validate(&spec).unwrap_err();
assert_eq!(err.field().as_deref(), Some("target"));
# Ok(())
# }
```

## Running a Manifest

The converters in `vision_calibration::dataset_runner` turn a `DatasetSpec` into the input of a problem type, running detection through a [detection cache](detection.md#the-detection-cache):

| `topology` | Converter |
|---|---|
| `planar_intrinsics` | `build_planar_input` |
| `single_cam_handeye` | `build_single_cam_handeye_input` |
| `rig_extrinsics` | `build_rig_extrinsics_input` |
| `rig_handeye` | `build_rig_handeye_input` |
| `laserline_device` | `build_laserline_device_input` |
| `rig_laserline_device` | `build_rig_laserline_device_input` |
| `rig_handeye_laserline` | `build_rig_handeye_laserline_input` |

```rust,no_run
use std::path::Path;
use vision_calibration::dataset::DatasetSpec;
use vision_calibration::control::RunControl;
use vision_calibration::dataset_runner::{Detection, build_single_cam_handeye_input};
use vision_calibration::detect::FsDetectionCache;
use vision_calibration::session::CalibrationSession;
use vision_calibration::single_cam_handeye::{SingleCamHandeyeProblem, run_calibration};
# fn main() -> anyhow::Result<()> {

let base_dir = Path::new("data/kuka_1");
let spec = DatasetSpec::from_path(base_dir.join("dataset.toml"))?; // TOML or JSON
let cache = FsDetectionCache::new("cache/kuka_1");

let run = build_single_cam_handeye_input(&spec, base_dir, Detection::Cached(&cache), &RunControl::default())?;
println!("{}/{} views usable", run.usable_views, run.total_views);

let mut session = CalibrationSession::<SingleCamHandeyeProblem>::new();
session.set_input(run.input)?;
run_calibration(&mut session)?;
# Ok(())
# }
```

Each converter checks the topology and target, validates the manifest and resolves the pairing *before* it reads a single image, so a wrong manifest fails in milliseconds with a message that names the field. A view whose detection yields fewer features than `detector.min_features_per_view` (default 4) is dropped. With a plain chessboard, the topologies whose views share one target frame (`single_cam_handeye` and every rig topology) also drop a view unless its corners span the whole board: a partial chessboard is labelled from its own top-left corner and would move that frame. A rig turns each camera's labels to agree with the other cameras of the view, so a board seen turned is kept; where the target is fixed through the views (hand-eye), a board camera 0 sees turned by 90° is dropped. [Calibration Targets and Detection](detection.md#chessboard) explains the rules, and recommends ChArUco or PuzzleBoard targets when you need partial views. `planar_intrinsics` and `laserline_device` estimate one target pose per view and keep partial boards.

Each result lists the detections it dropped in `rejected`, each with its camera, image and `RejectReason` (`TooFewFeatures`, `PartialChessboard`, `TurnedChessboard`, `AmbiguousChessboardTurn`, or `Excluded` for an image the run was told to leave out, which it does not read; a [project](projects.md#leaving-data-out) says what to leave out). A camera left with no usable view is an error rather than a poor calibration: `NoWholeChessboardViews` when the whole-board rule dropped any of its views, `InsufficientUsableViews` otherwise. Each result also carries the source image path of every accepted view, which is how the app shows the right image under each residual.

## In Python

`calibrate_dataset` runs a manifest end to end: it reads the file (TOML or JSON), picks the converter and the session by the manifest's topology, calibrates with the given config and returns the result. The manifest's relative paths resolve against its directory.

```python
import vision_calibration as vc

cache = vc.FsDetectionCache("cache/kuka_1")
result = vc.calibrate_dataset("data/kuka_1/dataset.toml", vc.SingleCamHandeyeConfig(), cache=cache).export
print(result.handeye.mode, f"{result.mean_reproj_error:.3f} px")
```

The converters are `vision_calibration.dataset_runner.build_*_input`, with the Rust names, for a run you drive step by step; each returns the run result (`input` as a payload, `view_paths`, `usable_views`, `total_views`). A manifest can also be a `DatasetSpec` payload, with `base_dir=` naming the directory its paths resolve against. `vc.sniff_folder(path)` returns the drafted manifest as a payload, and `vc.sniff_folder_report(path)` the report with every reading.

The runner's errors keep their types. `RunError` carries the Rust variant as `kind` (`"validation"`, `"empty_image_match"`, `"pose_count_mismatch"`, ...); the ask-user ambiguity is its subclass `AskUserError`, with the `field`, `prompt` and `suggestions`:

```python
from vision_calibration.dataset_runner import build_single_cam_handeye_input

try:
    run = build_single_cam_handeye_input(spec, base_dir="data/kuka_1")
except vc.AskUserError as err:
    print(f"set {err.field}: {err.prompt} (e.g. {err.suggestions})")
session = vc.SingleCamHandeyeSession()
session.set_input(run.input)
```

## Device Specifications

A second, optional file describes the *hardware* rather than the data: `spec.json` next to the manifest (`DEVICE_SPEC_FILENAME`), parsed as `DeviceSpec`. It holds datasheet values: per camera the focal length in millimetres, the pixel pitch in micrometres, the image resolution, an optional principal point and an optional Scheimpflug mount tilt in degrees; for rigs the nominal camera mounts, the hand-eye mounting and laser-plane nominals.

The `vision_calibration::device_seed` functions derive [manual-init seeds](manual_init.md) from it (`scheimpflug_seed`, `rig_intrinsics_seed`, `nominal_cam_se3_rig`, `handeye_seed`, `rig_layout_seed`). The intrinsics derivation is `f_px = focal_mm * 1000 / pixel_pitch_um` for both focal lengths with the principal point defaulting to the image centre; all unit conversion (millimetres, micrometres and degrees to pixels, metres and radians) happens there and nowhere else. The functions work per camera id, never by position, and a mismatch is a typed `DeviceSeedError`. The seeds feed the rig family; the single-camera problems take a seed directly (see [Seeding with Prior Knowledge](manual_init.md)). `DeviceSeed::from_spec` holds the same values as a seed value, the form a previous calibration also takes (see [Starting from a previous calibration](manual_init.md#starting-from-a-previous-calibration)); the spec's nominal laser planes are not carried into it.

## JSON Schema

The manifest types derive a JSON Schema, and `cargo xtask emit-schemas` writes it to `schemas/dataset_spec.json` (the device specification's is `schemas/device_spec.json`). The app generates its manifest form from that file, so every field the Rust type accepts is editable without hand-writing TOML; external tools can use it for validation and completion in an editor. [Manifest Field Reference](manifest_reference.md) renders the schema as tables.

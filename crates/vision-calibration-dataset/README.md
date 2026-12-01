# vision-calibration-dataset

Canonical input-data manifest (`DatasetSpec`) for `calibration-rs`. The
manifest is the single on-disk wire format users author to describe a foreign
dataset's layout without copying or renaming images.

Most users want [`vision-calibration`](https://crates.io/crates/vision-calibration) instead, which re-exports this crate as
`vision_calibration::dataset` next to the runner that calibrates a manifest.

You can write a manifest by hand, or generate a skeleton with `sniff_folder`
(also available as `vcal init <dataset-folder>`, from the
[`vision-calibration-cli`](https://crates.io/crates/vision-calibration-cli)
crate).

The sniffer reads the layout from the file and folder names by structure
(cameras, frames of another kind, image globs, pairing), and finds the
robot-pose file by its content (its format and the columns its header
names), checking every pattern and pairing against the folder's listing.
Everything that needs domain knowledge (board geometry, target kind, frame
convention) is left as a placeholder and listed under `_unresolved`; the
runner refuses the manifest until that list is cleared. A folder that reads
more than one way leaves `cameras` there too, and `sniff_folder_report` lists
every reading.

The draft's topology is one of the seven: `planar_intrinsics`,
`single_cam_handeye`, `rig_extrinsics`, `rig_handeye`, `laserline_device`,
`rig_laserline_device` and `rig_handeye_laserline`, chosen by the camera
count, the laser frames and the robot poses. One image stream is one
camera: an image holding several cameras' tiles is split by hand, with a
`roi_xywh` per camera, or in Calibration Studio with the Layout step's tile
control.

Per-problem-type converters (`DatasetSpec` to the pipeline `*Input` types) live
in `vision-calibration-pipeline`.

## Sample datasets

`samples::catalogue()` lists real calibration datasets, each with a ready
manifest, its licence and the citation its publisher asks for. With the
`fetch` feature, `samples::fetch(id, cache)` downloads one at a pinned
revision and verifies every file against its SHA-256.

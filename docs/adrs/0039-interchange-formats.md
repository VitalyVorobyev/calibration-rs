# ADR 0039: Calibrations Are Exchanged as OpenCV, ROS and Kalibr Files

## Context

A calibration leaves the library only as our export JSON. Stacks built on
OpenCV, ROS or Kalibr cannot read it, and a calibration made there cannot
start one of ours. Each has a YAML file for camera models and, in part, for
the poses between cameras. They disagree on coefficient order, on which
models exist and on what a missing key means, so a wrong mapping gives a
plausible, wrong camera.

Undistort and rectify lookup tables stay out of scope.

## Decision

### Shape

- **One module, `interchange`, in `vision-calibration-pipeline`**,
  re-exported by the facade under the same name. It works on text; only
  `export_run` and `InterchangeFile::read` touch the disk.

  ```text
  enum   InterchangeFormat { OpencvYaml, RosCameraInfo, KalibrCamchain }
  struct InterchangeFile   { file_name, text }
  struct InterchangeFiles  { files: Vec<InterchangeFile>, omitted: Vec<String> }
  struct ImportedSeed      { seed: DeviceSeed, omitted: Vec<String> }

  export_calibration(export: &impl CalibratedCameras, camera_ids, image_sizes,
                     format, &InterchangeExportOptions) -> InterchangeFiles
  export_run(run, format, &InterchangeExportOptions)    -> InterchangeFiles
  import_seed(&[InterchangeFile], format, &InterchangeImportOptions) -> ImportedSeed
  ```

  All types are `#[non_exhaustive]`; failures are one
  `#[non_exhaustive] InterchangeError`. `InterchangeExportOptions` starts
  empty, so rectification (below) is an added field.
- **A `DeviceSeed` is what an import gives, not what an export takes.** It
  has every field the formats need (`CameraParams`, image size, id,
  `cam_se3_rig`), and the writers may use it internally. But a seed is an
  initial value (ADR 0011): it can be a datasheet's, or
  `DeviceSeed::aggregate`'s median of several units, whose lenses are
  marked `Calibrated` although no unit has them. Written as a calibration
  file, either would pass for one. So an export starts from a calibration.
- **The format is always named**, never detected: OpenCV and ROS files share
  the keys `camera_matrix` and `distortion_coefficients`.
- **Image sizes and camera ids** come from the run's record (`export_run`)
  or from the caller (`export_calibration`), as for `DeviceSeed::from_run`
  and `from_calibration`: an export holds neither.

### What is written, refused and left out

**The file's camera is exactly ours, or there is no file.** A model is
written when every coefficient the format has no slot for is exactly zero,
and is otherwise a typed error naming the camera, the coefficient and its
value. No model is refitted to a simpler one. Terms are matched by meaning,
not by name (`k4` is a denominator term of `Rational8` and the `r⁸` term of
`KannalaBrandt4`).

Pinhole projection:

| Distortion | OpenCV `distortion_coefficients` | ROS `distortion_model`, D | Kalibr `pinhole` |
|---|---|---|---|
| `None` | 5 zeros | `plumb_bob`, 5 zeros | `radtan`, 4 zeros |
| `BrownConrady5` | `k1 k2 p1 p2 k3` | `plumb_bob`, same | `radtan` `k1 k2 p1 p2`; refused if `k3 ≠ 0` |
| `Rational8` | `k1 k2 p1 p2 k3 k4 k5 k6` | `rational_polynomial`, same | refused¹ |
| `ThinPrism9` | `k1 k2 p1 p2 k3 0 0 0 s1 s2 s3 s4` | refused¹ | refused¹ |
| `Division1` | refused¹ | refused¹ | refused¹ |
| `KannalaBrandt4` | refused¹ | refused¹ | refused¹ |

¹ Unless its terms without a slot are zero.

| Projection, sensor | OpenCV | ROS | Kalibr |
|---|---|---|---|
| Pinhole, Scheimpflug | the row above padded to 12, then `τx τy` (14) | refused¹ | refused¹ |
| Equidistant with `None` or `KannalaBrandt4` | `fisheye_model: 1`, `k1 k2 k3 k4` | `equidistant`, same | `equidistant`, same |
| Equidistant with another distortion | refused¹ | refused¹ | refused¹ |
| Equidistant, Scheimpflug | refused¹ | refused¹ | refused¹ |
| Any, homography sensor | refused | refused | refused |

- Kalibr has no `k3`. Our default holds it at zero, so a default camera
  exports; the error names the fix (`camera.fix.distortion: ["k3"]`).
- ROS lists three models. `image_geometry` passes D to OpenCV whole, so 12
  or 14 values would work there, but no ROS document says so and other
  readers may not. Allowing it later is additive.
- OpenCV's and Kalibr's fisheye code computes `θ = atan(r/z)`, so a consumer
  covers only `θ < 90°`. The coefficients are still right; the book says so.

**What a format cannot hold is listed in `omitted`**, as in
`SeedAggregate`; it is not an error, because the cameras do not depend on
it:

- `uncertainty`. Each file also says, in a comment, that the uncertainty is
  in the calibration's own export. No σ goes in under an invented key.
- `handeye`, `<id>.laser_plane`, and for ROS `<id>.cam_se3_rig`. For OpenCV
  and Kalibr the first camera's `cam_se3_rig` when it is not the identity:
  the files' rig frame is that camera's.
- `target_cover`, `<id>.blur_shift`. They are terms of the target
  observation (ADR 0036, 0037), so the exported camera is the in-air one. A
  consumer detecting the same blurred features still sees the blur shift.
  `CalibratedCameras` is sealed and gains a hidden defaulted method for
  these.

### Layout

- **OpenCV**: `<id>.yml` per camera, with the keys of OpenCV's calibration
  tutorial: `image_width`, `image_height`, `fisheye_model`, `camera_matrix`,
  `distortion_coefficients`. A rig adds to each camera after the first
  `reference_camera` (the first camera's id), `R`, `T`, the direction of
  `stereoCalibrate` (`x_i = R·x_ref + T`), and `translation_unit: "m"`.
- **ROS**: `<id>.yaml` per camera, with the keys of
  `camera_calibration_parsers`, `camera_name` the id, `rectification_matrix`
  the identity and `projection_matrix` `[K | 0]`, the monocular convention.
- **Kalibr**: one `camchain.yaml`, `cam0…` in camera order, the ids in
  comments, `T_cn_cnm1 = C_n · C_{n−1}⁻¹`.
- **Numbers** are the shortest text that reads back to the same `f64`,
  always with a decimal point and a signed exponent (`1.0e-07`). PyYAML,
  which Kalibr reads with, takes `1e-7` and `1.0e16` as strings [measured].
- No date, version or host is written: equal inputs give equal bytes.
- An id that is not a plain file name on every platform is a typed error, and
  so are two ids that differ only in case.

### ROS stereo waits for rectification

A ROS stereo pair states its baseline only through R and P, a rectification.
The pipeline does not depend on `vision-mvg` (ADR 0006) and does not get a
second rectifier. 1.6.0 writes the monocular form. Stereo is a later field of
`InterchangeExportOptions` holding each camera's R and P, which the caller
takes from `mvg::rectify`; `vcal` can, since it depends on the facade.

### Reading

- **OpenCV.** 4 or 5 coefficients are `BrownConrady5`. For 8, 12 or 14 the
  length does not name the model (`calibrateCamera` returns 14 for
  `CALIB_RATIONAL_MODEL` alone [measured]), so the non-zero groups do:
  `k4–k6` give `Rational8`, `s1–s4` `ThinPrism9`, neither `BrownConrady5`,
  both an error; a non-zero `τ` gives a Scheimpflug sensor. Four coefficients
  without `fisheye_model` fit two models: an error unless the options state
  the projection. `R`, `T` without `translation_unit` are an error unless
  the options state the unit, since `stereoCalibrate` uses the board's.
- **ROS.** `plumb_bob`, `rational_polynomial` (8, 12 or 14 values, as
  OpenCV) and `equidistant`. A missing `distortion_model` is `plumb_bob`, as
  ROS's parser defines. A rectification that is not the monocular form is
  listed in `omitted`; a zero K (uncalibrated) is an error.
- **Kalibr.** `pinhole` with `radtan`, `equidistant` (or `equi`) or `none`.
  `omni`, `ds`, `eucm` and `fov` are errors until we have those models.
  `T_cam_imu` and `timeshift_cam_imu` are listed in `omitted`.
- **Every format.** Skew is an error, we have no such parameter. A rotation
  matrix is projected onto SO(3) when within `1e-3` of one, the tolerance of
  robot pose files, and is otherwise an error. Every key not read is in
  `omitted`; a missing key's error lists the keys found. An image size
  absent from the file must be in the options, and an option that contradicts
  the file is an error. The first camera's frame is the rig frame.
- **A seed's rules then apply unchanged**: a lens of another model than the
  config's is `ModelMismatch`, and `DeviceSeed::nominal` is the way around.

### YAML

- **Written by hand.** The three shapes are fixed, and no crate writes
  `%YAML:1.0` or the number form above.
- **Read with `saphyr-parser`** (0.4.1, 2026-11-25; MIT or Apache-2.0; MSRV
  1.85 against our 1.93; pure Rust, no `unsafe`; adds itself and
  `arraydeque`). Its events become a small private tree in which an alias, a
  duplicate key or a second document is an error. OpenCV's first line
  `%YAML:1.0` is not a valid directive and the parser rejects it, so the
  OpenCV reader removes it; `!!opencv-matrix` arrives as an ordinary tag.
- The dependency is private: no type of it is in a signature or an error, so
  replacing it is not a break.
- **No cargo feature.** Two small crates do not justify a build in which the
  bindings, `vcal` and the book lack a documented function.

### Commands, Python, schemas

- `vcal export <RUN|EXPORT> --format opencv|ros|kalibr -o <DIR>`, with
  `--camera-ids` and `--image-sizes` for a bare export as in `vcal seed
  from-runs`. It prints what was omitted.
- `vcal seed from-files <FILE>... --format <F> -o <SEED>`, one file per
  camera in camera order, with `--camera-ids`, `--image-sizes`,
  `--projection` and `--translation-unit`. The seed file then goes to
  `vcal run --seed` or a project's `[seed]`.
- Python: `vision_calibration.interchange`, the same functions and types.
- No export, session or seed schema changes. `InterchangeFiles` and
  `ImportedSeed` get their own schemas for the generated Python types.

## Evidence

Measured with OpenCV 4.12.0 and PyYAML 6.0.5:

- The formulas of our models, transcribed to Python, agree with
  `projectPoints` within `1.2e-13` px over 200 points for the 5, 8, 12 and
  14 coefficient orders above (tilt included) and for `fisheye`.
- 5005 doubles from `5e-324` to `1.7e308` in the number form above read back
  bit for bit through `cv::FileStorage` and PyYAML. `FileStorage` refuses a
  file whose first line is not `%YAML`, a comment included.

Measured on the written fixtures (2026-12-22):

- ROS 2 Jazzy: `camera_calibration_parsers` 5.1.8 reads `brown`, `rational`
  and `fisheye` with every number unchanged, and OpenCV's projection of the
  parsed values matches ours within `3e-13` px.
- `image_geometry` 4.1.0, Python: `rectify_point` agrees with our pinhole
  projection within `0.02` px (OpenCV's default undistortion iterations) for
  `plumb_bob` and `rational_polynomial`, and is `127` px off for the
  `equidistant` file, since it calls the pinhole `cv2.undistortPoints`
  whatever the model. The C++ library links `cv::fisheye`; it was not run.
- Kalibr at `1f602274`: its `ConfigReader.CameraChainParameters` accepts
  `camchain.yaml` (models, coefficient counts, resolutions, both
  `T_cn_cnm1`), with its compiled modules stubbed.

*Hypothesis*: the Kalibr tools themselves use the chain as its reader does.
Running one decides it (backlog INTERCHANGE-CONTAINERS). `image_geometry` and
Kalibr's projection were otherwise read from source.

Measured on the implementation (`tools/compare/opencv/interchange.py`):

- The 13 cameras of the files the library writes, read back by
  `cv::FileStorage` (OpenCV) and PyYAML (ROS, Kalibr), project within
  `1.9e-12` px of ours. The tests read files `cv::FileStorage` wrote within
  `1e-9` px, a pair posed by `stereoCalibrate` included.
- `FileStorage` reads comments after its header, and an id or a comment that
  is not ASCII.

## Sources

- OpenCV 4.12.0: [coefficient order, thin prism, tilt, `stereoCalibrate`
  R and T, `fisheye`](https://github.com/opencv/opencv/blob/4.12.0/modules/calib3d/include/opencv2/calib3d.hpp);
  [the tilt matrix](https://github.com/opencv/opencv/blob/4.12.0/modules/calib3d/src/distortion_model.hpp);
  [coefficient counts](https://github.com/opencv/opencv/blob/4.12.0/modules/calib3d/src/calibration.cpp);
  [the YAML reader](https://github.com/opencv/opencv/blob/4.12.0/modules/core/src/persistence_yml.cpp)
  and [signature](https://github.com/opencv/opencv/blob/4.12.0/modules/core/src/persistence.cpp);
  [the tutorial's keys](https://github.com/opencv/opencv/blob/4.12.0/samples/cpp/tutorial_code/calib3d/camera_calibration/camera_calibration.cpp).
- ROS 2: [`CameraInfo`, D, R and P](https://github.com/ros2/common_interfaces/blob/42e59a2a02f7aae3c115e9ba39a4bdefe964e4d6/sensor_msgs/msg/CameraInfo.msg);
  [model names](https://github.com/ros2/common_interfaces/blob/42e59a2a02f7aae3c115e9ba39a4bdefe964e4d6/sensor_msgs/include/sensor_msgs/distortion_models.hpp);
  [the file's keys](https://github.com/ros-perception/image_common/blob/4fae4739c387c391d4634e60a210ceadafc2352e/camera_calibration_parsers/src/parse_yml.cpp);
  [`image_geometry`](https://github.com/ros-perception/vision_opencv/blob/700e573cdadd76f812b6dd3154dd48ec4f76c60e/image_geometry/src/pinhole_camera_model.cpp).
- Kalibr: [the YAML formats, `T_cn_cnm1` "takes cam0 to cam1
  coordinates"](https://github.com/ethz-asl/kalibr/wiki/yaml-formats);
  [models](https://github.com/ethz-asl/kalibr/wiki/supported-models);
  [the reader, which spells the model `equidistant`](https://github.com/ethz-asl/kalibr/blob/1f60227442d25e36365ef5f72cd80b9666d73467/aslam_offline_calibration/kalibr/python/kalibr_common/ConfigReader.py);
  [`radtan`](https://github.com/ethz-asl/kalibr/blob/1f60227442d25e36365ef5f72cd80b9666d73467/aslam_cv/aslam_cameras/include/aslam/cameras/implementation/RadialTangentialDistortion.hpp);
  [`equidistant`](https://github.com/ethz-asl/kalibr/blob/1f60227442d25e36365ef5f72cd80b9666d73467/aslam_cv/aslam_cameras/include/aslam/cameras/implementation/EquidistantDistortion.hpp).

## Tests

- **Round trips** per format over every projection, distortion and sensor
  kind: written and read back, the intrinsics and distortion are equal bit
  for bit and the poses within `1e-12`; or the typed refusal of the table.
  The test iterates the `ALL` lists, so a new model kind must be decided.
- **OpenCV, both ways.** Fixtures written by `cv::FileStorage`, one per
  coefficient count and one fisheye, with `projectPoints`' pixels: the
  imported camera reproduces them within `1e-9` px, in the ordinary test
  run. A script in `tools/compare/opencv` writes the fixtures and checks our
  files through `FileStorage` and `projectPoints`.
- **ROS and Kalibr** run on Linux only, so the suite uses committed files in
  the layout their sources write, block and flow style, and checks that
  PyYAML reads every number of ours as a number.
- **Rig direction**: a point through `R`, `T` and through chained
  `T_cn_cnm1` lands where `cam_se3_rig` puts it, three cameras, no identity
  mount. A 180° rotation survives.
- **Every refusal** has a test, and every `omitted` entry too.

## Consequences

- Additive: no signature, schema or result changes.
- A new camera model decides its row in the tables.
- A rig written for ROS loses its extrinsics until stereo lands, and says so.
- An import seeds a calibration; it does not become a run or carry a σ.

## Alternatives rejected

- **`DeviceSeed` as the export's input**: above.
- **A new neutral camera-set type**: a copy of `SeedCamera`.
- **Refitting to the nearest model the format has**: an approximation whose
  error the file cannot state. Recalibrating with that model is the way.
- **Writing the nearest model with a warning**: a silent drop to whoever
  receives the file.
- **`serde_yaml`** (deprecated), **`serde_yml`** (RUSTSEC-2025-0068, unsound),
  **`serde_yaml_ng`**, **`serde_norway`** (no release since 2024).
- **`saphyr`**: the same parser with a tree that expands aliases, two more
  crates. **`granit-parser`** and **`serde-saphyr`** are active but released
  new majors in December 2026; `granit-parser`, a fork with a similar event
  interface, is the fallback.
- **A hand-written YAML reader**: files come from yaml-cpp, PyYAML, OpenCV
  and editors, in block and flow style.

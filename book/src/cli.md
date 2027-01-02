# The Command Line

`vcal` calibrates a folder of images without a line of code: it drafts the
dataset manifest, checks it, detects the target, calibrates, and writes the
result and its quality report as JSON. It runs the same library calls as
[Calibrate Your Own Images](getting_started.md#calibrate-your-own-images), so
the numbers are the same.

```bash
cargo install vision-calibration-cli   # or: pip install vision-calibration
```

The Rust crate and the Python package install the same program.

| Command | Does |
|---|---|
| `vcal init <folder>` | drafts `<folder>/dataset.toml` from the file names |
| `vcal check <manifest>` | checks the manifest and its images, without detecting |
| `vcal run <manifest>` | detects, calibrates, writes `calibration.json` and `quality.json` (`--report` adds `report.html`; `--seed` starts from a previous calibration) |
| `vcal run <project>` | the same, into the project's next `runs/run-NNN/` ([Projects](#projects)) |
| `vcal project init <folder>` | makes a folder a calibration project |
| `vcal project runs <project>` | lists a project's runs |
| `vcal project import <project> <export>` | adds an export calibrated elsewhere as a run |
| `vcal project note <project> <run>` | labels, annotates or stars a run |
| `vcal project compare <project> <run> <run>...` | runs side by side against the first |
| `vcal project scan <folder>...` | lists the projects under folders, each device's runs together |
| `vcal seed from-runs <run>...` | writes the seed of a calibrated run, or of a device type from several units' runs |
| `vcal seed from-spec <spec.json>` | writes the datasheet seed of a device spec |
| `vcal seed from-files <file>...` | writes the seed of the cameras in OpenCV, ROS or Kalibr files |
| `vcal export <run>` | writes a calibration as [OpenCV, ROS or Kalibr files](interchange.md) |
| `vcal sample list` | lists the sample datasets |
| `vcal sample fetch <id>` | downloads a sample dataset and prints its manifest's path |

`vcal <command> --help` lists each command's options.

## A folder of images

```bash
vcal init data/my_camera
```

```text
wrote data/my_camera/dataset.toml
fill in, then delete `_unresolved`:
  target
```

The draft lists what the file names cannot tell, the board above all, under
`_unresolved`. When the names read more than one way (a target and a laser
stream in one folder, or two cameras), `vcal init` lists every reading and
leaves `cameras` open; `--reading N` drafts reading `N` instead and settles
it ([The Folder Sniffer](manifest.md#the-folder-sniffer)). Describe the board
([The Dataset Manifest](manifest.md)) and delete the list;
[Writing a Dataset Manifest](manifest_tutorial.md) answers each kind of open
field, from the pairing of two cameras to a robot's pose convention:

```toml
[target]
kind = "chessboard"
rows = 6            # inner corners down
cols = 9            # inner corners across
square_size_m = 0.025
```

`vcal check` then reads the manifest and each image's header. It reports a
manifest that is incomplete or invalid, a camera whose images it cannot find,
and a camera whose images differ in size, all before any detection:

```text
$ vcal check data/my_camera/dataset.toml
data/my_camera/dataset.toml: planar_intrinsics
  camera cam0: 640 × 480 px
ok
```

`vcal run` calibrates. On the 13 views of the `opencv_left` sample, fetched
to `~/.cache/vision-calibration`, it prints:

```text
$ vcal run ~/.cache/vision-calibration/opencv_left/dataset.toml
planar_intrinsics: 13 of 13 views used
camera 0 (left), 640 × 480 px:
  fx = 533.516 ± 0.883 px
  fy = 533.601 ± 0.928 px
  cx = 341.945 ± 0.987 px
  cy = 233.769 ± 1.089 px
  k1 = -0.290874 ± 0.004717
  k2 = 0.104967 ± 0.016391
  k3 = 0.000000 (held at zero)
  p1 = 0.001175 ± 0.000238
  p2 = -0.000022 ± 0.000299
verdict: warn
  not_applicable variance_factor: no expected feature noise was stated (expected_feature_noise_px)
  warn projection_sigma camera 0: projection σ up to 5.527 px over the 640×480 image (centre 1.090 px, corners 5.527 px)
wrote ~/.cache/vision-calibration/opencv_left/calibration.json and ~/.cache/vision-calibration/opencv_left/quality.json
```

Each parameter comes with its σ (the intrinsics in pixels, the distortion
coefficients unitless, a tilted sensor's `tilt_x` and `tilt_y` in degrees),
and the verdict with the checks that did not pass
([Judging a Result](quality.md)). A parameter the configuration holds is
marked `(held fixed)`, and a distortion coefficient that it holds and no seed
gives a value is marked `(held at zero)`. For a rig, each camera's heading also gives the
views it saw the target in (`camera 1 (right), 640 × 480 px, 12 views:`):
the first line counts the views any camera saw. Here the 13 views leave the image
corners uncertain by 5 px; [Capturing Calibration Images](capture.md) says
which views would fix that. A view left out of the calibration is listed with
its reason, such as a chessboard whose corners do not reach every edge of the
board.

`calibration.json` is the workflow's export, the same JSON the library and
the desktop app write, and `quality.json` is the quality report. `--report`
adds `report.html`, all of it as one page with the residual and
projection-σ figures ([The Calibration Report](report.md)). `-o <dir>`
writes them elsewhere, making the folder when it is missing, as every
`-o` does. Detections are cached in `.detections` next to the
manifest, so a second run skips detection; `--redetect` detects again.

The export names the image of every view and camera it used, in
`diagnostics.image_manifest`: each frame's path is relative to the
manifest's folder, and the `root` leads there from the folder
`calibration.json` is in (`..` for `-o out`, the absolute folder for an
output folder outside the dataset). A viewer that overlays the residuals on
the images, such as the desktop app, opens it directly, and a later run
that builds on it, such as a rig laser calibration, finds its views by
their images.

## Configuration

Without a configuration file the workflow runs with its defaults: a pinhole
camera with Brown-Conrady distortion. `-c <file>` changes the defaults the
file names and keeps the rest. The file is TOML or JSON and holds the
workflow's `*Config` fields: the library's `ConfigPatch`
([Changes to the Defaults](getting_started.md#changes-to-the-defaults)). A
fisheye camera needs a fisheye model:

```toml
# fisheye.toml
camera.model = { projection = "equidistant", distortion = "kannala_brandt4", sensor = "identity" }
```

```bash
vcal run "$(vcal sample fetch opencv_fisheye_stereo)" -c fisheye.toml
```

On that sample the default model leaves each focal length uncertain by
14 px; the fisheye model brings σ(fx) to 1.1 px. A field the workflow does
not have is an error, so a misspelt name never passes silently. The fields
are those of [Configuring a Run](getting_started.md#configuring-a-run) and
of each workflow's chapter.

A pattern behind glass (a display, a protective plate) is declared the
same way, or once in the dataset's manifest as `target_cover`
([A Target Behind Glass](target_cover.md#declaring-a-cover)):

```toml
# cover.toml
[target.cover]
thickness = { kind = "stated", thickness_m = 0.0011 }
```

## Starting from a previous calibration

`--seed <file>` starts every stage of the calibration from a seed instead
of the closed-form initialization: the lenses, mounts, hand-eye and laser
planes of a previous calibration of the device, or of another unit of its
type. The file is a `DeviceSeed`, JSON (TOML by its extension), which the
library and the Python package make from an export
([Starting from a previous calibration](manual_init.md#starting-from-a-previous-calibration)).
`--device-spec <spec.json>` starts from a datasheet instead: each camera's
focal length and mount tilt and the drawing's mounts
([Device Specifications](manifest.md#device-specifications)).

```bash
vcal run unit_0008/dataset.toml --seed unit_0007/seed.json
```

```text
planar_intrinsics: 13 of 13 views used
started from the seed unit_0007/seed.json
...
```

The seed is a starting point, not a constraint: the calibration still
estimates everything, and a good seed ends where the unseeded run ends. Its
cameras must be the manifest's, each for images of the same size and, for a
calibrated lens, of the configured camera model; anything else fails before
any detection with a message that says which. The two options exclude each
other and are for a manifest's run; a project names its seed in its
`[seed]` ([Starting from a Seed](projects.md#starting-from-a-seed)).

`vcal seed` writes seed files, JSON (TOML by a `.toml` extension):

```bash
vcal seed from-runs unit_0007/runs/run-003 -o unit_0007/seed.json
vcal seed from-runs unit_0001/runs/run-002 unit_0002/runs/run-001 unit_0003/runs/run-004 -o type.json
vcal seed from-spec spec.json -o datasheet.json
vcal seed from-files left.yml right.yml --format opencv -o opencv.json
```

`from-runs` takes project run folders, whose records name the cameras and
their image sizes. One run gives its seed. Several runs, one per unit of a
device type, give the type's seed: each value the median across the units,
printed with its spread (median, MAD σ, min and max); quantities only some
units have are left out and listed; `--json` prints the whole aggregate
instead. The type's seed is a starting point for the next unit, not a
calibration of any unit
([A seed for a device type](manual_init.md#a-seed-for-a-device-type)). An
export file outside a project (or a `vcal run -o` folder) needs its cameras'
ids and image sizes: `--camera-ids cam0,cam1 --image-sizes
1920x1200,1920x1200`.

`from-files` reads the calibration files of OpenCV, ROS or Kalibr
([Reading](interchange.md#reading) lists what a file can leave open).

## Files for other tools

```bash
vcal export unit_0007/runs/run-003 --format kalibr -o for_kalibr
```

`--format` is `opencv`, `ros` or `kalibr`. A camera the format cannot hold
exactly is an error, and what else it does not hold is printed
([OpenCV, ROS and Kalibr Files](interchange.md)). An export file takes
`--camera-ids` and `--image-sizes` as above.

## Projects

A [project](projects.md) keeps a dataset with its configuration changes,
what to leave out and every run. `vcal check` and `vcal run` take one when
their path is a project folder or its `calibration-project.toml`; any other
path is a manifest, read as above. The project file decides: a folder
without one is not a project.

```bash
vcal project init my-camera --manifest my-camera/dataset.toml --device-id SN-0042
vcal check my-camera
vcal run my-camera --label "after refocus" --report
```

```text
single_cam_handeye: 30 of 30 views used
camera 0 (cam0), 1928 × 1208 px:
  fx = 2058.401 ± 0.495 px
  fy = 2058.940 ± 0.491 px
  cx = 961.989 ± 0.390 px
  cy = 610.066 ± 0.331 px
  k1 = -0.113765 ± 0.000352
  k2 = 0.143391 ± 0.001486
  k3 = 0.000000 (held at zero)
  p1 = 0.000282 ± 0.000032
  p2 = 0.000261 ± 0.000041
verdict: pass
  not_applicable variance_factor: no expected feature noise was stated (expected_feature_noise_px)
wrote my-camera/runs/run-001 (run-001)
```

A project's run writes `export.json`, `quality.json` and `run.json`, the
run's record, into the next `runs/run-NNN/` (`report.html` with `--report`);
`-c` changes the configuration for this run only, over the project's
`[config]`, and the record keeps it; `--label` names the run. `-o` is a
manifest's option and `--label` a project's: the other combination is a
command-line error (status 2). Detections are cached in the project's
`.detections`, shared with `vcal run` on a manifest in the same folder.

`vcal project init <folder>` writes `calibration-project.toml`:

- `--manifest <file>` references a manifest file, which stays the one
  source of the dataset; `--embed` copies it into the project file instead.
  The file must be a manifest, and a valid one unless it is a draft that
  still lists `_unresolved`: anything else is refused before the project
  file is written.
- Without `--manifest`, a manifest is drafted from the file names in
  `--data <folder>` (default: the project folder) and written into the
  project file; fill in what it lists under `_unresolved`. A folder that
  already holds a manifest `dataset.toml` or `dataset.json` is refused, so
  the project never forks a manifest you keep by hand; a file of that name
  that is not a manifest is named on standard error and left alone.
- `--reading N` chooses among the readings of a folder whose file names read
  more than one way, as for `vcal init`.
- The paths the project file names (the manifest, the data folder, the
  seed) are written relative to the project folder, `../captures` for a
  sibling, so the project moves with them; a path on another drive stays
  absolute.
- `--name`, and `--device-id` with `--device-product` and `--device-label`,
  fill in the project's name and the device it calibrates.
- `--seed-run <run>`, `--seed-file <file>` or `--seed-spec <spec.json>`
  (one of them) writes the project's `[seed]`: every run starts from that
  run's calibration, that seed file or that datasheet. The path must exist;
  `vcal check` checks that it makes a seed that fits.

The other commands:

```text
$ vcal project runs my-camera
run-001  2026-11-26 11:21  pass  30/30 views  cam0 0.152 px  * after refocus
$ vcal project note my-camera run-001 --star --notes "reference"
$ vcal project import my-camera out/kuka --label "from the lab PC"
$ vcal project scan ~/calibrations
```

`runs` lists each run's id, time (UTC), verdict, views, each camera's RMS
reprojection error, the seed it started from (`seed: run ../unit/runs/run-002`),
star and label (`--json` prints the records); `note`
sets a run's label (`--label`), text (`--notes`) and star (`--star`,
`--unstar`), an empty text clearing a field; `import` adds an export file
or a `vcal run -o` folder whose workflow and camera count are the
project's; `scan` lists the projects under the folders, each device's runs
together and its projects without runs as `no runs` (`--json`,
`--max-depth`), naming on standard error the folders it could not read and
the project files it skipped inside another project, and exiting 0 once
the walk is done.

`compare` takes two or more runs, by id or, for a run of another project,
by its folder, the first the reference:

```text
$ vcal project compare kuka run-001 run-002
run-001 (reference): single_cam_handeye, verdict pass, covariance (scaled ×2.78 by the view scatter)
  cam0: 30 views, 14280 features, rms 0.152 px, median 0.125, p95 0.266, projection σ ≤ 0.555 px
run-002: single_cam_handeye, verdict pass, covariance (scaled ×2.95 by the view scatter)
  cam0: 28 views, 13328 features, rms 0.153 px, median 0.126, p95 0.265, projection σ ≤ 0.605 px

run-002 vs run-001: nested (run-002 has the subset); residuals not comparable (other observations)
  data: 28 shared images (2 only in run-001, 0 only in run-002); 13328 shared features (952 / 0)
  excluded only in run-002: 0 views, 2 images, 0 feature sets
  configuration: the same
  camera cam0
    parameter                 run-001                run-002            Δ   Δ/σ_ref  test
    fx           2058.455812 ±4.90e-1   2058.471129 ±5.37e-1    +0.015317     +0.03  none (mixed_residuals)
    ...
    k2              0.143408 ±1.48e-3      0.144637 ±1.61e-3    +0.001229     +0.83  none (mixed_residuals)
    ...
    all parameters: none (mixed_residuals)
    projection difference: 0.0045 px RMS over 1890 covered nodes (max 0.0365; 0.079 over the image), rotation 0.0019°
  gripper_se3_cam0: rotation 0.0061°, translation 0.042 mm, 0.26 σ_ref, none (mixed_residuals)
```

The hand-eye's robot-pose corrections enter its covariance as priors, so
this pair has no nested test (`mixed_residuals`): the change is read as
materiality. The columns are explained in
[Comparing Calibrations](comparing_calibrations.md); `--json` prints the
`RunComparison`. Runs are named by their ids; runs of two projects with the
same id are named with their project's folder (`unit-2/run-001 vs
unit-1/run-001`).

## Sample datasets

```bash
vcal sample list
vcal run "$(vcal sample fetch kuka_1)" -o out/kuka
```

`fetch` downloads a sample from its publisher, verifies every file's SHA-256
and prints the path of its manifest, so it composes with `run`. A second
fetch reuses the cache: `VISION_CALIBRATION_DATA`, else `vision-calibration`
in the platform's cache directory, or `--cache <dir>`.

## Exit status

| Status | Meaning |
|---:|---|
| 0 | done; for `run`, the verdict is pass or warn |
| 1 | an error, printed on standard error |
| 2 | a wrong command line (`-o`, `--seed` or `--device-spec` with a project, `--label` with a manifest, `--seed` with `--device-spec`, included) |
| 3 | `run` wrote its files, but the verdict is fail |
| 130 | interrupted with Ctrl-C: the run stopped and wrote nothing |

A script can stop on a failed calibration with `vcal run ... || exit`.

## Progress and Ctrl-C

On a terminal, `vcal run` keeps one line of standard error up to date: the
images detected (`detecting 12/40`), then each step and its solver
iterations (`optimize: iteration 7/50, cost 1.2345e2`). Piped or redirected,
it prints no progress. Ctrl-C stops the run at the next image or iteration,
prints `interrupted` and exits with status 130; a second Ctrl-C exits at
once.

## Limits

The laser workflows (`laserline_device`, `rig_laserline_device`,
`rig_handeye_laserline`) need a laser-line extractor, which the library takes
from code ([Laser Datasets](manifest_laser.md)); `vcal run`
refuses them before any detection. Calibrate them from Rust or Python.

# Laser Datasets

A laser-triangulation device captures **two frames per view**: a target frame (board visible, projector off) and a laser frame (projector on). The manifest describes both. The runner detects the target features, extracts the laser-line pixels (cached like detections) and assembles the input of the laser problem types: `LaserlineDevice`, `RigLaserlineDevice` and `RigHandeyeLaserline`. For the rig laser topology that includes the frozen upstream rig hand-eye calibration.

This chapter extends [The Dataset Manifest](manifest.md) with the laser-specific fields. The calibration workflows themselves are in [Laserline Device Calibration](laserline.md) and [Scheimpflug and Laser Rigs](scheimpflug_laser_rigs.md); [A Laser Rig on a Covered Target](covered_laser_rig.md) is a complete worked recipe, both stages with their files and a script.

## How the Manifest Describes Laser Data

- `laser_images` per camera mirrors `images`: a glob or an explicit list. It pairs with the target views through the same `pose_pairing`: with `by_index` the i-th laser image pairs with the i-th target image, with `shared_filename_token` the same regex runs on both filename sets. A target view without a laser frame is a gap; a laser frame without a target view is an error.
- `[laser]` tunes the extraction: `scan_axis` (`cols` walks image columns, one point per column, for lines running mostly left to right; `rows` walks rows, for vertical lines), `sigma` (Gaussian derivative scale in pixels), `pos_thresh` and `neg_thresh` (edge-response thresholds), `min_points` (the smallest usable extraction, at least 2), `target_margin_m` (how far outside the pattern a laser point may lie; see [Lines That Run Past the Target](#lines-that-run-past-the-target)) and `line_sigma_px` (the line's width, to correct its points for the pattern under it; see [Lines That Fall on the Pattern](#lines-that-fall-on-the-pattern)). The runner itself applies `min_points`, `target_margin_m` and `line_sigma_px`; the other settings are handed to your extractor, which uses those it understands. Omit the table for the defaults: extraction tuning has safe defaults and is not an ambiguity the runner refuses to guess.
- `RigLaserlineDevice` is a *second stage*: `upstream_calibration` points at a frozen `RigHandeyeExport` JSON. Each laser view takes its board pose from the upstream run's pose of the same view. The upstream export's `diagnostics.image_manifest` (which the dataset runner fills) names the images of each of its views, and a laser view is the upstream view that shows one of its target images (the same file, or the same path within the dataset folder) or, under `shared_filename_token` pairing, carries its token. A view the upstream run left out, or one that matches two of its views, is an error (`RunError::UpstreamViewMatch`): the upstream run has no board pose for it. An upstream export without an image manifest is matched by the view's numeric token or its position among the kept views; an upstream export without per-view board poses gives each laser view its pose through the frozen hand-eye chain at the laser dataset's own robot pose. The export's covariance comes with it, in the terms of the input (the cameras and extrinsics as they are, the hand-eye and target poses as each laser view's board pose), so the planes' covariance carries the upstream calibration's share.
- `RigHandeyeLaserline` is the joint solve: it computes its own hand-eye warm start and takes no `upstream_calibration`.

## Walkthrough: A Scheimpflug Rig, Eye-to-Hand

```toml
version = 1
topology = "rig_laserline_device"
upstream_calibration = "rig_handeye_export.json"

[target]
kind = "charuco"
rows = 12
cols = 9
square_size_m = 0.01
marker_size_m = 0.0075
dictionary = "DICT_4X4_1000"

[laser]
min_points = 120          # views below the bar become gap slots

[robot_poses]
path = "poses.json"
format = "json"
matrix_field = "tcp2base" # a nested 4x4 per row (vendor JSON)

[pose_convention]
transform = "t_base_tcp"
rotation_format = "matrix4x4_row_major"
translation_units = "mm"

[pose_pairing]
kind = "by_index"

# One [[cameras]] entry per camera: here two tiles of one strip image.
[[cameras]]
id = "cam0"
roi_xywh = [0, 0, 720, 540]
[cameras.images]
kind = "glob"
pattern = "target_*.png"
[cameras.laser_images]
kind = "glob"
pattern = "laser_*.png"

[[cameras]]
id = "cam1"
roi_xywh = [720, 0, 720, 540]
[cameras.images]
kind = "glob"
pattern = "target_*.png"
[cameras.laser_images]
kind = "glob"
pattern = "laser_*.png"
```

Run the hand-eye stage first (`topology = "rig_handeye"`, the same cameras, target, detector settings and poses, no laser fields) and save its export as `rig_handeye_export.json`. In the desktop app each stage is one Run click; such a setup needs non-default configuration (Scheimpflug sensors, eye-to-hand, `point_to_plane` laser residuals), set in the config form or in a preset.

A single-camera `LaserlineDevice` is the same minus `robot_poses` and `upstream_calibration`: it calibrates the intrinsics and the laser plane jointly from the target and laser frames alone.

## Lines That Run Past the Target

A laser line is often longer than the target. Past its edge it falls on something else, such as the raised frame of a display or the table behind a board, and those points would pull on the laser plane as if they lay on the target. `target_margin_m` leaves them out:

```toml
[laser]
target_margin_m = 0.003   # keep points up to 3 mm outside the pattern
```

The pattern is the rectangle that holds every feature detected in the run, and the margin is what lies flat around it. The runner places each laser point on the target by the features the same camera saw in the same view, so this needs no calibration and works in all three laser workflows. The placing leaves lens distortion out and is good to about a millimetre: take a margin a millimetre or two smaller than the flat border. A laser image whose camera did not detect the target in that view cannot be placed and is left out. Without the option every point is kept.

The margin is applied to the points the extractor returned, cached or not, so changing it does not extract them again.

## Lines That Fall on the Pattern

A laser line is a few pixels wide, and it is as bright as the surface it falls on. Where the pattern gets darker across the line, at the edge of a square or a ring, one side of the line loses light and its measured centre moves toward the brighter side. For a line of Gaussian width $s$ on a surface of reflectance $R$ the shift is about

$$ s^2 \, \frac{d \ln R}{dy} $$

along the scan direction $y$: a few tenths of a pixel at a sharp edge. The target image of the same view shows $R$ at the same pixels, so the runner can take the shift back when it knows the line's width:

```toml
[laser]
line_sigma_px = 0.8       # the line's Gaussian σ, pixels: measure your own
```

Without the option the points stay as extracted. To see what the correction does for your sensor, calibrate with and without it and compare the [distances where laser lines cross](quality.md) on a capture that was not used for either. A fresh snap must be corrected in the same way as the calibration.

**Measure the width; there is no default.** Take laser images in which the line falls on plain white, a blank part of the target or a sheet of white paper at the same distance. In each scan line (a column for `scan_axis = "cols"`) fit a Gaussian with a constant background to the gray levels across the line, and take the median of its σ. The line must not be saturated there. The number belongs to one extractor and one focus of the laser: measure it again after a change of the working distance, the lens or the laser's focus. An extractor that finds the centre in another way than by the whole profile, such as from the pixels above half the peak, is pulled by another amount, so check the number on its points.

**What it needs:**

- a target image for every laser image, of the same camera, the same view and the same size. A laser image without one is an error (`RunError::LaserPairing`), and so is another size (`RunError::ImageSizeMismatch`). The image is read also where the target was not found in it or its detection was rejected. An image [excluded](projects.md#leaving-data-out) from the calibration is not read, and its laser image is then an error too: exclude the whole view, take the laser image out of `laser_images`, or leave `line_sigma_px` out.
- nothing moved between the two images. A shift of a pixel puts the correction on the wrong side of an edge.
- a target image that is exposed and not saturated: clipped white has lost its slopes, and a black image has none.

It is a correction to first order. It takes the logarithm of the brightness as straight across the line, so at edges as sharp as the line is wide a part of the shift stays. It adds no term to the uncertainty.

`target_margin_m` leaves points out first, and the points that stay are corrected, so the choice of points does not depend on the correction. Like the margin it is applied to the points the extractor returned, cached or not, in all three laser workflows.

**Correct what you measure later in the same way.** A calibration made with `line_sigma_px` describes corrected lines. When a laser line on a printed or textured surface is measured with it, correct those points too, by the same function with an image of the same scene without the laser:

```rust
use vision_calibration::core::Pt2;
use vision_calibration::dataset::LaserScanAxis;
use vision_calibration::dataset_runner::correct_pattern_shift;
use vision_calibration::detect::GrayImageView;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# // Dark above row 20, bright below it.
# let gray: Vec<u8> = (0..40 * 40).map(|i| if i / 40 < 20 { 40 } else { 200 }).collect();
# let (width, height) = (40, 40);
# let line = [Pt2::new(10.0, 19.8), Pt2::new(11.0, 19.9)];

let scene = GrayImageView::new(width, height, &gray)?; // the scene without the laser
let corrected = correct_pattern_shift(&line, scene, LaserScanAxis::Cols, 0.84)?;
assert!(corrected[0].y < line[0].y); // it was pulled toward the bright side
# Ok(())
# }
```

```python
from vision_calibration import dataset_runner

corrected = dataset_runner.correct_pattern_shift(line, scene, "cols", 0.84)  # (N, 2), (H, W) uint8
```

On a surface of one brightness there is nothing to correct. The lines of `laser_snap` are the calibration's own points and are corrected already. **Open snap…** in Calibration Studio takes no image without the laser, so it measures a patterned object without this correction.

## Library Consumers: Inject an Extractor

The published crates do not ship a laser-line extractor, and extraction is the one step of the runner that you provide. Implement the open `LaserPixelExtractor` trait and hand it to the converter:

```rust,no_run
use std::path::Path;
use vision_calibration::control::RunControl;
use vision_calibration::dataset::{DatasetSpec, LaserExtractionSpec};
use vision_calibration::dataset_runner::{Detection, LaserPixelExtractor, build_rig_laserline_device_input};
use vision_calibration::detect::{FsDetectionCache, GrayImageView};

struct MyExtractor;

impl LaserPixelExtractor for MyExtractor {
    fn name(&self) -> &str { "my-extractor-v1" } // cache-key namespace
    fn extract(
        &self,
        image: GrayImageView<'_>, // 8-bit grayscale, row-major
        spec: &LaserExtractionSpec,
    ) -> Result<Vec<[f64; 2]>, Box<dyn std::error::Error + Send + Sync>> {
        // subpixel laser-line points in the (ROI-cropped) image
        todo!()
    }
}
# fn main() -> anyhow::Result<()> {
# let spec: DatasetSpec = unimplemented!("a rig laser-line manifest");
# let base_dir = Path::new("data/rig_laser");
# let cache = FsDetectionCache::new("cache/rig_laser");

let run = build_rig_laserline_device_input(
    &spec,
    base_dir,
    Detection::Cached(&cache),
    &MyExtractor,
    &RunControl::default(),
)?;
# Ok(())
# }
```

The runner owns the caching (keyed `laser:<name>` plus a hash of the extraction spec), the ROI cropping and the coordinate lifting; the extractor only extracts. Unlike the target detectors, a closed set, this trait is open. `name()` is part of the cache key, so switching implementations re-extracts instead of serving another extractor's pixels. The key does not see the extractor's code or its own settings: change the name with them (or put the settings in the name), or the run serves the points of the old version.

### In Python

Any object with a `name` and an `extract(image, spec)` method is an extractor (the `LaserPixelExtractor` protocol of `vision_calibration.dataset_runner`). `extract` receives the cropped laser image as a `(H, W)` `uint8` grayscale array and the manifest's `[laser]` section as a dict, and returns the line's points as an `(N, 2)` array of `(x, y)` pixels:

```python
import numpy as np
import vision_calibration as vc


class ColumnPeak:
    name = "column-peak-v1"

    def extract(self, image, spec):
        """Per column, the row centroid of the pixels above half the peak."""
        values = image.astype(float)
        points = []
        for col in range(image.shape[1]):
            column = values[:, col]
            if column.max() < 50:
                continue
            weights = np.where(column > column.max() / 2, column, 0.0)
            points.append((col, weights @ np.arange(len(column)) / weights.sum()))
        return np.array(points).reshape(-1, 2)


result = vc.calibrate_dataset("data/my_laser_rig/dataset.toml", laser_extractor=ColumnPeak()).export
```

An exception the extractor raises fails the run with a `RunError` of `kind == "laser_extraction"`.

## A Target Behind Glass

When the pattern lies under a transparent layer (a display, a protective plate), a `laserline_device` or `rig_handeye_laserline` manifest declares `[target_cover]` with its `laser_scatter`, `"cover_top"` for a matte top or `"pattern"` for a clear cover over the pattern; a `rig_laserline_device` takes both from its upstream calibration and declares none, so the upstream `rig_handeye` manifest states `laser_scatter` too. With `"pattern"` the configuration also gives each laser's apex (`laser_apex`, or `laser_apexes_cam` for a rig). A laser manifest with a cover and no `laser_scatter` is refused at validation; an upstream calibration with a cover and none is refused when the laser run takes it in, after detection. See [Laser lines on a covered target](target_cover.md#laser-lines-on-a-covered-target).

```rust
use vision_calibration::dataset::{DatasetSpec, LaserScatter, validate};
# fn main() -> Result<(), Box<dyn std::error::Error>> {
let text = r#"
version = 1
topology = "laserline_device"

[target]
kind = "chessboard"
rows = 7
cols = 10
square_size_m = 0.012

[target_cover]
thickness = { kind = "stated", thickness_m = 0.0015 }
laser_scatter = "pattern"        # or "cover_top"

[pose_pairing]
kind = "by_index"

[[cameras]]
id = "cam0"
images = { kind = "glob", pattern = "target_*.png" }
laser_images = { kind = "glob", pattern = "laser_*.png" }
"#;
let spec: DatasetSpec = toml::from_str(text)?;
validate(&spec)?;
assert_eq!(spec.target_cover.unwrap().laser_scatter, Some(LaserScatter::Pattern));

// No default: a laser manifest with a cover must say where the line scatters.
let silent: DatasetSpec = toml::from_str(&text.replace("laser_scatter", "# laser_scatter"))?;
assert!(validate(&silent).is_err());
# Ok(())
# }
```

## Variations

- **Sparse laser coverage (rig)**: cameras may miss the laser in some views (`None` slots), but every camera needs at least one usable laser view; otherwise its plane is unconstrained and the runner fails fast.
- **Vertical laser lines**: `scan_axis = "rows"`.
- **Re-extraction**: edit `[laser]` and the cache key changes, so nothing stale is served. The same contract holds for detector configurations.

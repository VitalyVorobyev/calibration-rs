# An E-Ink Reader as the Target

An e-ink reader makes a good calibration target for small fields of view. It
shows a pattern drawn to the pixel, it reflects light as paper does (no
backlight, no flicker, no dependence of brightness on the viewing angle),
and it can switch between a pattern and a blank screen without being
touched, which a laser triangulation sensor needs. It is also not a printed
plate: the pattern is made of pixels, lies under a front glass, and is
usually seen partly out of focus. This chapter lists the effects that follow
and what to do about each, for ordinary cameras and for tilted-sensor laser
triangulation sensors. The settings are described in the chapters it links
to.

## The effects

| Effect | What it does to the result | Answer |
|---|---|---|
| The pattern is made of pixels | A fixed offset per feature, up to a fraction of a display pixel, that no number of views averages away | Draw it on the pixel grid, anti-aliased ([below](#drawing-the-pattern)) |
| The pattern lies under a front glass | Each camera sees a feature displaced by refraction, by an amount that grows with its viewing angle; left out, it bends a rig's extrinsics and a laser plane | Declare the cover ([A Target Behind Glass](target_cover.md)) |
| Features are out of focus | An edge-based centre is biased by the blur; any centre is noisier, and can move with the blur in a direction set by the optics | Photometric centres, a confidence floor, the blur shift ([below](#detector-settings)) |
| The sensor is tilted | Tilt, principal point and tangential distortion trade off | A Scheimpflug sensor with `p1`, `p2` held ([below](#the-camera-model)) |
| The laser line enters the glass | The line is seen where the light scatters, which is under the glass for a clear front | State the scatter surface and each laser's apex ([below](#laser-frames)) |
| The pattern's ink changes the line | Over dark areas the line is dim and its centre moves | A blank light screen for the laser frames, or light areas only |
| The display is not a reference flat | An error fixed on the target that changes from view to view | Not modelled; see [Limits](#limits) |
| The pixel pitch sets the scale | Every length in the result is proportional to the pitch you state | Take it from the panel's data and check it with a measurement |

## Drawing the pattern

- **A ring grid.** Ring centres survive defocus far better than chessboard
  corners, and the ring-grid detector measures each marker's blur, which
  the later steps use. A plain (uncoded) grid packs more markers into a
  small screen; a coded one is identified from any visible part.
- **Whole display pixels.** Make the pitch and the radii whole numbers of
  display pixels, and put every marker centre on a pixel centre or a pixel
  corner, the same for all markers. Otherwise each marker has its own
  rounding offset.
- **Anti-aliased.** An e-ink panel has grey levels (commonly 16). Draw each
  edge pixel with the grey level of the fraction of it the ring covers. A
  two-level drawing shifts a centre by a fraction of a display pixel, and
  the shift matters once a display pixel is larger than about half a camera
  pixel.
- **Sized for the camera.** In the image, a ring should be large enough to
  stay resolved in the most defocused part of the field (the photometric
  fit declines a marker blurred beyond a quarter of its outer radius) and,
  on a strongly distorting lens, at most 18 to 20 px in outer radius.
- **A full refresh.** Refresh the whole screen before a capture, so that no
  ghost of the previous image is left, and disable the sleep screen.

State the pitch in the manifest in metres. The panel's pixel pitch follows
from its resolution and active area; measure the extent of the drawn
pattern once to confirm it.

## Capturing

The rules of [Capturing Calibration Images](capture.md) hold. On a display:

- **Light it evenly from outside**, and keep reflections of lamps and of the
  laser off the pattern: the front glass is a mirror at the wrong angle.
- **Tilt the target** through the range of angles the device will be used
  at. The cover is visible to a rig only through the differences between
  viewing angles.
- **Cover the depth range**, in front of and behind the plane of best focus.
  The blur shift needs features of different blur in every camera.
- **Take the laser frame and the pattern frame at the same pose**, the laser
  frame with the screen blank and light, and with its own exposure: the
  line must not saturate.
- **Capture twice if you can**, for example with two different patterns or
  on two days. Two captures of the same device are the only check of a
  laser plane that needs no reference object
  ([below](#judging-the-result)).

## Detector settings

In the manifest's `[detector.ringgrid]` table
([Ring Grid](detection.md#ring-grid)):

- **`center_method = "photometric"`**, always. An edge-based centre of a
  blurred ring is biased by up to several tenths of a pixel; the
  photometric fit removes that, and it is what measures the blur.
- **`min_confidence`**, the first thing to tune. For a photometric centre
  the confidence is the centre's stated precision, so a floor `c` keeps
  markers with a centre σ of at most `0.03 · (1/c − 1)` px: 0.10 px at
  0.23, 0.07 px at 0.30. Where the focus varies across the field this
  removes the defocused markers, whose errors are not only larger but
  systematic. Too low a floor keeps them; too high a floor leaves too few
  markers and too small a part of the field. Sweep it (for example 0.1 to
  0.4) and judge it as described [below](#judging-the-result): the
  reprojection error falls with any floor, since the hard markers are the
  ones removed, so it cannot choose the value.
- **`covariance`**, optional. It weights each marker by its stated
  precision instead of removing the worst. Try it as an alternative to the
  floor or with a lower one; it does not replace the comparison.
- **`distortion_aware`**, for large rings on a strongly distorting lens
  ([Distortion-aware detection](detection.md#distortion-aware-detection)).

## The camera model

- **The cover.** State the thickness of the solid layers over the pattern
  when you know it; a rig can estimate it, one camera cannot. A reader's
  front is a stack of layers, and one cover of index 1.5 describes it
  ([A display is a stack of layers](target_cover.md#a-display-is-a-stack-of-layers)).
- **The blur shift**, `target.blur_shift`, where the blur varies strongly
  across a camera's features: behind a tilted sensor, or with a shallow
  depth of field ([Feature Centres That Move With Blur](blur_shift.md)).
  Where every feature is sharp, leave it out.
- **An ordinary camera.** The default Brown-Conrady model. Free the
  tangential terms `p1`, `p2` and keep them if the held-out error falls;
  at close range small decentring is common.
- **A tilted sensor.** `sensor = "scheimpflug"`, with `p1`, `p2` held, which
  is the default fix list: free tangential terms take up a tilt to first
  order, and the principal point then wanders by tens of pixels between
  captures at an unchanged residual. Seed the nominal focal length and
  mount tilt, and let the rig stage refine the intrinsics and the tilt
  ([Scheimpflug and Laser Rigs](scheimpflug_laser_rigs.md)).
- **The solver settings** (robust loss, iteration count, backend,
  initialization) do not move the result on a clean capture. Leave them at
  their defaults.

The manifest and the run configuration for a rig of tilted cameras looking
at a reader:

```rust
use vision_calibration::dataset::{DatasetSpec, ProblemKind, validate};
use vision_calibration::dataset_runner::{CalibrationConfig, ConfigPatch};
# fn main() -> Result<(), Box<dyn std::error::Error>> {
let manifest: DatasetSpec = toml::from_str(
    r#"
    version = 1
    topology = "rig_extrinsics"

    [target]
    kind = "ringgrid"
    lattice = "rect"
    coding = { plain = { origin_dots = true } }
    pitch_m = 0.002
    rows = 40
    long_row_cols = 40
    marker_outer_radius_m = 0.0008
    marker_inner_radius_m = 0.0004

    [detector.ringgrid]
    center_method = "photometric"
    min_confidence = 0.3

    [target_cover]
    thickness = { kind = "stated", thickness_m = 0.0015 }

    [pose_pairing]
    kind = "by_index"

    [[cameras]]
    id = "cam0"
    images = { kind = "glob", pattern = "cam0/target_*.png" }

    [[cameras]]
    id = "cam1"
    images = { kind = "glob", pattern = "cam1/target_*.png" }
    "#,
)?;
validate(&manifest)?;

// display.toml, for `vcal run <dataset> -c display.toml`.
let patch = ConfigPatch::from_toml_str(
    r#"
    camera.model = { projection = "pinhole", distortion = "brown_conrady5", sensor = "scheimpflug" }

    [target.blur_shift]
    "#,
)?;
CalibrationConfig::patched(ProblemKind::RigExtrinsics, &patch)?;
# Ok(())
# }
```

A rig hand-eye calibration takes the same manifest tables and the same
`camera` and `target` groups. If laser planes will be fitted on its result, its
`[target_cover]` also states `laser_scatter`
([below](#laser-frames)).

## Laser frames

A laser triangulation sensor is calibrated in two parts: the cameras, from
the pattern frames as above, and one laser plane per camera, from the laser
frames at the same poses. [A Laser Rig on a Covered Target](covered_laser_rig.md)
is the complete recipe, with every file and a script. On a reader:

- **Where the line scatters.** Through a clear front the light reaches the
  pigment, and the line is on the pattern under the glass:
  `laser_scatter = "pattern"`. Through a matte or anti-glare front it
  scatters on top: `"cover_top"`. The two differ by more than a tenth of
  the cover's thickness in the plane, in opposite directions from no cover
  at all, and the fit does not show which is right. Decide by looking
  ([Laser lines on a covered target](target_cover.md#laser-lines-on-a-covered-target)):
  a line whose brightness follows the pattern under it is on the pattern.
- **The apex.** The pattern model needs the point each laser's fan spreads
  from, in its camera's frame, from the mechanical design. A few
  millimetres of error in it move the plane by micrometres.
- **The ink.** Over dark areas the line is dimmer and its centre moves
  toward the faint reflection of the top surface. Show a blank light screen
  for the laser frames. If the laser frames show the pattern, use only the
  columns over light areas.
- **Saturation and width.** Leave out saturated columns. The line's width
  is not a parameter of the plane: the plane is the centre of the light
  sheet, wherever it is thick or thin. Width matters as a quality measure,
  since a wide line (out of focus, or at a grazing angle) has a noisier
  centre. Use it to select or weight columns, with the same threshold for
  every camera.
- **The laser plane inherits the camera calibration.** A change of the
  detector floor that leaves the laser residual untouched can still move
  the plane by a tenth of a millimetre, through the cameras and the target
  poses. Tune the pattern stage with the planes in view.

## Judging the result

A lower residual is a closer fit, not by itself a closer calibration. Use
several measures, in this order:

1. **Views held out of the fit**, for a single camera. Calibrate without a
   fifth of the views and score those, as
   [Choosing a Distortion Model](distortion_selection.md) does for camera
   models. Compare two
   settings on the same markers: a setting that removes markers lowers the
   error by selection alone. **For a rig the library has no built-in way to do
   this**: `compare_camera_models` takes planar intrinsics data only, and no
   workflow scores views it left out. Use it on one camera of the rig at a time,
   and judge the rig as a whole by the next measure.
2. **Agreement between two captures.** Calibrate each capture on its own
   and compare what should be the same: the intrinsics, the camera-to-rig
   poses, and above all the laser planes, as the distance between the two
   planes of one laser over the volume the line is measured in. This
   measure is not fitted by either calibration, and it is the one that
   chooses the confidence floor. Its own noise is found by splitting one
   capture in halves.
3. **The residual against the blur.** Bin the
   [per-feature residuals](per_feature_residuals.md) by each feature's
   [measured blur](detection.md#measured-blur). On a
   sharp printed plate the error is flat in the blur; on a display seen out
   of focus it rises. A rise that remains after the floor and the blur shift
   is the part still limited by defocus.
4. **The laser residual per pose and per point.** The mean residual of each
   pose shows the planes and target poses; the scatter within a pose shows
   the line extraction.
5. **The quality report's conditioning check**
   ([Judging a Result](quality.md)), which names a tilt that trades with
   free tangential terms.

None of these is an absolute check. An error common to every capture on
the same reader (the stated pitch, the cover's thickness, a bow of the
panel) cancels in a comparison of captures. For absolute accuracy measure
a reference object with the calibrated device.

## What to tune, in order

1. Draw the pattern on the pixel grid, anti-aliased, and state the pitch.
2. Photometric centres. Declare the cover.
3. The camera model: Scheimpflug with `p1`, `p2` held for a tilted sensor;
   for an ordinary camera try `p1`, `p2` free.
4. The blur shift, where the blur varies across the field.
5. The confidence floor, by agreement between two captures.
6. For lasers: the scatter surface and the apexes, a blank light screen,
   unsaturated columns.

Each step is kept only if the measures above improve beyond their scatter
over the held-out folds.

## Limits

- **Defocus.** With every step above, the error of the defocused markers
  still exceeds that of the sharp ones, and the floor discards them rather
  than describing them. A smaller aperture, or a pattern sized for the
  depth range, gains more than any setting.
- **Flatness.** A reader's panel is not a reference flat, and the library
  has no model of a bowed target. A bow shows as a residual pattern that
  is fixed on the target, repeats across cameras and changes with the
  view. A term for it can be added as
  [your own residual](custom_residual.md); it also changes the focal
  length it is fitted with, so it needs an independent flatness
  measurement, or a capture with the pattern shifted on the screen, before
  it is trusted.
- **The laser over ink.** The centre of a line over dark areas has no
  model; such columns are left out.
- **The cover** is one flat slab of one index
  ([its limits](target_cover.md#limits)).

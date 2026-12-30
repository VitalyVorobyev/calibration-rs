# Calibration Targets and Detection

The calibration workflows consume 2D-3D correspondences: a pixel in the image and the position of the same point on the target, in metres, in the target's own frame. Turning images into those correspondences is the job of the `vision-calibration-detect` crate. It ships four target detectors behind one interface and a content-addressed cache, so repeated runs over the same images never repeat the detection.

You rarely call a detector yourself. The [dataset runner](manifest.md) picks the detector from the manifest's `[target]` table, with the settings of its `[detector]` table, runs it over every image through the cache and assembles the problem input. This chapter is for choosing a target, understanding what each detector returns, and using the detectors or the cache directly.

## What a Detector Returns

Every detector turns one image into a list of `Feature` values:

```rust,ignore
pub struct Feature {
    pub image_xy: [f64; 2],   // pixel (column, row) in the source image
    pub world_xyz: [f64; 3],  // metres, in the target frame; the target plane is z = 0
}
```

A frame that simply contains no target is **not** an error: every detector returns an empty list. Errors (`DetectError`) are reserved for a malformed configuration (`Config`, `InvalidConfig`) and genuine backend failures (`Backend`), so a misconfigured board cannot masquerade as an unlucky image.

Every detector also passes its result through `reject_ambiguous_detection`. The targets are planar, so the image-to-target map is a homography and therefore injective: one pixel is one board point. A detection in which two correspondences share an image point has mislabelled its grid. The **whole detection is rejected** (an empty result), because a duplicated point is evidence that the grid walk lost track of the labels, and the labels that happen not to collide come from the same broken walk. The caller sees a skipped view, which every workflow handles.

## The Four Targets

The target is chosen by the manifest's `[target]` table, `kind` being one of the four names below. The table describes the board, and only the board: all lengths are in metres, and an unknown key is an error. How the board is detected is the `[detector]` table: the corner detector (`[detector.chess_corners]`), the ring-grid centre, confidence floor and centre covariance (`[detector.ringgrid]`, [below](#ring-grid)) and the [measured blur](#measured-blur).

| `kind` | Fields | What it detects |
|---|---|---|
| `chessboard` | `rows`, `cols` (interior corners), `square_size_m` | Saddle corners of a plain checkerboard |
| `charuco` | `rows`, `cols` (squares), `square_size_m`, `marker_size_m`, `dictionary` | Chessboard corners identified by embedded ArUco markers |
| `puzzleboard` | `layout` (`"puzzle_<R>x<C>"`), `cell_size_m`, optional `origin_row`, `origin_col` | Saddles of a self-identifying chessboard variant |
| `ringgrid` | `pitch_m`, `rows`, `long_row_cols`, `marker_outer_radius_m`, `marker_inner_radius_m`, `marker_ring_width_m` (coded markers), optional `lattice`, `coding` | Centres of ring markers on a hexagonal or rectangular lattice, coded or plain with origin dots |

### Chessboard

`rows` and `cols` count **interior corners**: a 9x6 setting is a 10x7 grid of squares. `cols` corners run across the image and `rows` down; a board seen turned by 90 degrees is also accepted whole.

The underlying detector labels each view on its own: grid index `(0, 0)` is the detection's top-left corner **in that image**, `+u` runs along the board axis closest to the image's `+x` and `+v` along the one closest to `+y`, and the corner positions are lifted to `(i * square_size_m, j * square_size_m, 0)`. A board seen whole and the same way up gets the same labels in every view. A partial board is labelled from its own top-left corner, so its target frame is shifted by the rows and columns out of view; a board seen turned gets labels turned with it.

That is harmless for single-camera intrinsics and the single-camera laserline device, which estimate one target pose per view: a shifted frame only changes that view's pose, and partial views near the image border are valuable for the distortion model. It is not harmless where views share one target frame: hand-eye (the target is fixed relative to the robot base or gripper) and every rig topology (the cameras of one view see one target pose). A shifted frame there contradicts the other views. On a three-camera hand-eye rig, keeping partial boards raises the worst camera's mean reprojection error from 0.29 px to 4.7 px.

So in the shared-frame topologies the [dataset runner](manifest.md#running-a-manifest) keeps a chessboard detection only when it **spans the whole board**: corners on all four edges, each edge holding at least half of its corners (and two). Interior corners the detector missed do not matter, since the edges still fix the labels; an edge held by a stray corner or two does not count, because the detector can pad a partial board that way. A partial board is dropped, and the result's `rejected` list records it with its reason (`PartialChessboard`). There is no switch to turn this off, because a view that fails the check would give a wrong result.

A whole board is the board's own grid up to a turn in its plane: two possible labellings for a rectangular board (`rows != cols`), four for a square one. What the runner does with the turn depends on what the labels must agree with.

- **The cameras of one view (every rig topology).** Each camera's labels are turned to agree with the view's first camera, so a hand-held board may be turned any way in any view. The runner picks the labelling from the board's direction in each image: two cameras of a rigid rig see the board turned by the same relative angle in every view, up to the board's symmetry (half a turn for a rectangular board, a quarter for a square one), and how the board moves through both images across the views tells that angle whole, so a camera mounted turned or upside down relative to the others is matched too. When the views are too few (fewer than three shared views) or the board moves by less than a square, the cameras are taken to be mounted the same way up. A detection whose direction does not single out one labelling, within 45 degrees for a rectangular board and 22.5 for a square one, is dropped as `AmbiguousChessboardTurn`.
- **One target frame through every view (hand-eye and the laser rigs).** The frame is the one camera 0 labels. The board must be seen as declared, `cols` across and `rows` down, by camera 0, or, in a view camera 0 misses, within 45 degrees of how camera 0 would see it; a view where it is turned by 90 degrees is dropped as `TurnedChessboard`. A board seen upside down by camera 0, or a square board seen turned by 90 degrees, cannot be told from upright: capture the board the same way up in every view, and prefer a non-square board.

A camera left with no usable chessboard view is an error (`NoWholeChessboardViews`) before any solve. To use partial views in a shared frame, use a ChArUco or PuzzleBoard target. Their corners are identified by codes printed on the board, so a partial view is labelled correctly.

### ChArUco

A ChArUco board interleaves a chessboard with ArUco markers ([Garrido-Jurado et al., 2014](references.md#garrido-jurado-2014)), and each corner is identified by the markers around it. A partly visible board therefore still yields correctly labelled corners, and the result is **sparse**: occluded or unidentified cells simply contribute no feature, so the per-view feature count varies.

`rows` and `cols` count squares (not corners). `marker_size_m` must be positive and at most `square_size_m`. `dictionary` is an ArUco dictionary name such as `"DICT_4X4_1000"`; the layout is checked before any image is read, because a larger board needs more marker codes than a small dictionary holds (a 12x12 board needs 72, which `DICT_4X4_50` cannot supply). `validate_dictionary` and `validate_charuco_layout` expose these checks. The marker layout follows the OpenCV ChArUco convention, so coordinates are indexed the way an OpenCV-printed board expects.

### PuzzleBoard

A PuzzleBoard ([Stelldinger et al., 2024](references.md#stelldinger-2024)) is a self-identifying chessboard: each saddle decodes to a unique grid index from a local code window, so a single partial view yields globally consistent correspondences. The manifest names the layout as `"puzzle_<rows>x<cols>"` (the prefix is optional, `"130x130"` also parses); the dimensions are all the detector needs. Coordinates are in the board's own frame with its origin at the top-left, like the chessboard and ChArUco detectors, and decoded saddles outside the printed board are discarded.

Every PuzzleBoard is cut from one 501 × 501-square master pattern, and its code is the master's code at the place it was cut from. A board printed from the master's top-left corner needs nothing more. A board printed from elsewhere declares its place: `origin_row` and `origin_col` are the master row and column of its top-left square (both 0 when left out; `origin_row` plus the layout's rows, and `origin_col` plus its cols, must not exceed 501, which is checked before any image is read). The board decodes to its own place on the master and is found only with that place declared: the search is restricted to the declared board, so a board declared at the wrong place yields no features. The target points do not depend on the origin: they are in the board's own frame, its top-left outer corner at the origin, so a board cut from anywhere has the same points as the same layout cut from the corner.

```toml
[target]
kind = "puzzleboard"
layout = "puzzle_12x12"
cell_size_m = 0.012
origin_row = 37
origin_col = 101
```

In Rust, `TargetSpec::puzzleboard_with_origin(layout, cell_size_m, origin_row, origin_col)` builds it, and the detector's `PuzzleboardConfig::with_origin(row, col)` sets the same place.

The corner options of [`[detector.chess_corners]`](#corner-detector-overrides) apply to a PuzzleBoard as to the other chessboard-like targets, except `covariance` (the PuzzleBoard detector reports no corner covariance) and `upscale_2x` (it always does this under ChESS), which are refused. Under the ChESS strategy the corner detector runs on a copy of the image upscaled 2x (saddle detection degrades on small or blurred tiles) and reports the corners in the image's own pixels; the Radon strategy runs on the image as given (it upsamples internally). The refiners' pixel quantities stay the image's (the detector doubles the saddle point's `radius` and `max_offset` for the upscaled copy, and scales its determinant thresholds to match), but `threshold_value` and `min_corner_strength` act on the response of the image the corner detector runs on, the upscaled copy under ChESS.

### Ring Grid

A ring grid is a lattice of ring markers, and each detected marker contributes one correspondence at its centre once it is placed on the board. Two choices describe the board:

- **`lattice`**: `"hex"` (the default) or `"rect"`. On a hexagonal lattice `long_row_cols` is the number of columns of the longest (even-indexed) rows, and the shorter rows follow from the lattice; on a rectangular lattice every row has `long_row_cols` markers.
- **`coding`**: `"coded"` (the default) or `{ plain = { origin_dots = true } }`. A coded marker carries a 16-sector code between its two rings that names its board position, so any visible part of the board is labelled. Plain markers are bare rings; the board is anchored by a triad of filled origin dots that the target generator prints in the gaps near the board centre.

**`pitch_m` is the lattice pitch, and what it measures depends on the lattice.** It is the scale of the calibration, so get it right:

| Lattice | Adjacent markers in a row | Adjacent rows | From a measured centre-to-centre distance `D` |
|---|---|---|---|
| `"rect"` | `pitch_m` | `pitch_m` | `pitch_m = D` |
| `"hex"` | `√3 · pitch_m` = 1.732 `pitch_m` | `1.5 · pitch_m`, shifted by half a step | `pitch_m = D / √3` |

A rectangular board whose neighbouring centres are 4 mm apart has `pitch_m = 0.004`. A hexagonal board with `pitch_m = 0.008` has its neighbours 13.856 mm apart, in all six directions, and its rows 12 mm apart. Writing 0.013856 there describes a board √3 times too large: most markers fail to find their place, and a calibration that still comes out has every length √3 times too large, at a good residual. To check a board, measure across many markers: from the first to the last centre of a long row it is `(long_row_cols − 1)` steps.

`rows` is the number of marker rows. The [radii](#from-a-ringgrid-target-file) describe one marker and are validated against `pitch_m` (and, on a plain board, against the room the dots need) when the board layout is built. `marker_ring_width_m`, the width of each ring band, is required for coded markers and ignored for plain ones, which may leave it out. Detection runs in adaptive-scale mode, since the marker pixel size is unknown for an arbitrary image. A view yields features only when its place on the board is corroborated, by agreeing decoded codes or by the origin dots; a view with a few isolated markers or unreadable codes yields none rather than guessed positions. A coded marker takes the board position of the grid cell it sits in, so a misread code does not mislabel it. Only markers with a perspective-corrected centre and a detector confidence of at least 0.03 (the ring-grid detector's default floor on its centre-accuracy score) are kept; less certain markers are left out rather than mixed in.

A plain view is placed on the board through its origin dots: the detector tries each placement of the visible markers that puts the dot triad among them, and keeps the one that puts the dots on dark ink when it clearly beats every other. A view is therefore labelled in the board frame whenever all three dots are in it, however small a part of a large board it shows (a 14 x 11 window of a 58 x 58 board around the dots is enough). A view without the dots, or with only one or two of them, yields no features: nothing is ever labelled from a guess. A plain board without origin dots (`origin_dots = false`) is labelled only up to the symmetry of the lattice, so its views carry no board coordinates; it is rejected before any detection. Where every view must be labelled wherever it falls on the board, use a coded board.

```toml
[target]
kind = "ringgrid"
pitch_m = 0.002
rows = 40
long_row_cols = 40
marker_outer_radius_m = 0.0008
marker_inner_radius_m = 0.0004
lattice = "rect"
coding = { plain = { origin_dots = true } }
```

#### From a ringgrid target file

The `ringgrid` tools write a target file (JSON) beside the drawing. The library does not read it; copy its values into `[target]`, millimetres to metres:

| Target file | `[target]` |
|---|---|
| `lattice.kind`: `hex` / `rect` | `lattice = "hex"` / `"rect"` |
| `lattice.rows` | `rows` |
| `lattice.long_row_cols` (hex), `lattice.cols` (rect) | `long_row_cols` |
| `lattice.pitch_mm` | `pitch_m`, as it is: both mean the lattice pitch |
| `marker.outer_radius_mm`, `marker.inner_radius_mm` | `marker_outer_radius_m`, `marker_inner_radius_m` |
| `coding.kind = "coded16"`, `coding.ring_width_mm` | `coding = "coded"` (the default), `marker_ring_width_m` |
| `coding.kind = "plain"` with `fiducials` | `coding = { plain = { origin_dots = true } }`, no ring width |

A coded board as the file describes it:

```json
{
  "schema": "ringgrid.target.v6",
  "name": "example_hex",
  "lattice": { "kind": "hex", "rows": 15, "long_row_cols": 14, "pitch_mm": 8.0 },
  "marker": { "outer_radius_mm": 4.8, "inner_radius_mm": 3.2 },
  "coding": { "kind": "coded16", "ring_width_mm": 1.152 }
}
```

and the same board in a manifest:

```toml
[target]
kind = "ringgrid"
lattice = "hex"
coding = "coded"
rows = 15
long_row_cols = 14
pitch_m = 0.008                  # neighbouring centres are 13.856 mm apart
marker_outer_radius_m = 0.0048
marker_inner_radius_m = 0.0032
marker_ring_width_m = 0.001152
```

**The radii of a coded marker are not the edges of its ink.** Its two rings are strokes of width `ring_width_mm`, and each radius is the centre line of its stroke. The outer ring above is drawn from 4.224 to 5.376 mm, so a caliper across a printed marker reads `2 · 4.8 + 1.152` = 10.752 mm, not 9.6 mm. From a measured outer diameter `M` and stroke width `w`, `marker_outer_radius_m = (M − w) / 2`. A plain marker has no strokes: it is one filled annulus between its two radii, and its drawn diameter is `2 · outer_radius`.

A board drawn with other options of the coding (a `code_period` above 1, so that only some markers carry a code, a `codebook_profile` or an `id_assignment`) cannot be described in `[target]`; draw the board with the defaults.

In Rust, `TargetSpec::ringgrid` builds a coded hexagonal board, `TargetSpec::ringgrid_rect` a coded rectangular one and `TargetSpec::ringgrid_plain` a plain board with origin dots on either lattice; the detector's own `RinggridConfig` has the same `lattice` and `coding` fields.

```rust
use vision_calibration::dataset::{RinggridLatticeSpec, TargetSpec};

// pitch, rows, cols, outer and inner radius (m)
let target = TargetSpec::ringgrid_plain(RinggridLatticeSpec::Rect, 0.002, 40, 40, 0.0008, 0.0004);
let json = serde_json::to_string(&target).unwrap();
assert!(json.contains(r#""coding":{"plain":{"origin_dots":true}}"#));
```

Four detector settings, in the manifest's `[detector.ringgrid]` table (`RinggridDetectorSpec`), choose how the markers are detected and what each carries. A ring-grid setting that changes anything is rejected for another target.

The optional `center_method` picks how each marker's centre is estimated. The default, `"ellipse"`, takes the projective centre of the fitted inner and outer ellipses: fast, and accurate on sharp images. On a blurred or low-contrast image the edge points of a ring carry a blur- and code-dependent bias; `"photometric"` instead fits the marker's pixels with the printed ring (and code) pattern, blurred by a fitted Gaussian, and removes that bias. It works on coded and plain markers alike. It costs roughly 2.5 times the detection time, and it returns only the markers the fit refined, so a marker that could not be fitted is dropped rather than mixed in at lower accuracy. So is a marker blurred beyond a quarter of its outer radius, where the ring's features blur together: the fit declines it, and its edge-based centre is biased by up to a pixel. Each returned marker carries the blur the fit measured ([below](#measured-blur)). It stays opt-in until its benefit on real calibration data is established.

```toml
[target]
kind = "ringgrid"
pitch_m = 0.008
rows = 15
long_row_cols = 14
marker_outer_radius_m = 0.0024
marker_inner_radius_m = 0.0012
marker_ring_width_m = 0.0004

[detector.ringgrid]
center_method = "photometric"
```

The optional `min_confidence` (in `[0, 1]`) raises the detector's floor on the confidence of a reported marker; left out, the detector's own floor of 0.03 applies. The confidence is a product of factors in `[0, 1]`: the decode and outer-fit quality and the distance to the image border, times a factor for the centre. For an ellipse centre that is the rim coverage, the inner-edge agreement and the edge sharpness `1 / (1 + (w / 3 px)²)` with `w` the width of the marker's outer edge; for a photometric centre it is the centre's precision `1 / (1 + σ / 0.03 px)`, `σ = √(tr Σ / 2)` from the centre's error covariance `Σ` ([below](#ring-centre-covariance)). Each factor is at most 1, so a floor `c` bounds every one of them: a kept ellipse centre's outer edge is at most `3 · √(1/c − 1)` px wide (0.17: 6.6 px, 0.38: 3.8 px), a kept photometric centre's `σ` at most `0.03 · (1/c − 1)` px (0.17: 0.15 px).

A floor trades markers for centre accuracy, and the trade depends on the images: where focus varies across the field, the defocused markers have wider edges and larger centre errors and so lower confidence, while on a sharp capture a floor of this size may remove nothing. A floor is part of the detection-cache key, and an out-of-range value is rejected before detection.

```toml
[detector.ringgrid]
center_method = "photometric"
min_confidence = 0.17
```

#### Ring-centre covariance

With photometric centres the detector also states each centre's error covariance, and the calibration can weight each marker by it. Ask for it in the manifest:

```toml
[detector.ringgrid]
center_method = "photometric"
covariance = {}
```

Every observation then carries its centre's covariance in `cov_px` (px², `[xx, xy, yy]` in `Feature::cov_px`), the residuals are whitened by them, and the report gives the unit-weight scale factor σ̂₀ instead of an RMS in pixels; see [Per-Point Covariance](uncertainty_point_covariance.md). The covariance is the photometric fit's total centre error: its statistical covariance, from the fit's residuals with a floor for sharp markers, plus `b bᵀ`, where `b` is the displacement a blur gradient across the marker predicts (an uncertainty: the centre is not moved by it). It grows with the marker's blur and with the gradient, so where focus varies across the field the defocused markers count less. A robust loss's scale is then in units of each marker's own σ.

- **The same markers.** Positions are identical with and without it, and no marker is added or dropped: only markers the photometric fit refined are features, and each of them has a covariance. A marker the fit declined is left out with or without the setting, not used unweighted; this differs from the corner covariance, where an image whose detector reports a corner without one stops the run.
- **Photometric centres only.** Ellipse centres carry no covariance; a manifest that sets `covariance` with them is an error, raised before any detection.
- **Every workflow.** The covariance travels with the observations into planar intrinsics, rig extrinsics, hand-eye and laser-rig calibrations alike. The setting is part of the detection-cache key.

In Rust the detector's option is `RinggridConfig::covariance` (`Some(RinggridCovariance::new())`), the manifest's `RinggridDetectorSpec::covariance`.

#### Distortion-aware detection

Without a lens model the detector describes each marker through the board's homography and a small affine correction per marker. Neither can follow a strong lens distortion, which bends the ring's edges across the marker: the centre is pulled towards the principal point, the more the larger the ring is in the image. The calibration absorbs the pull with a small reprojection error, while the focal length, the distortion and a hand-eye translation move. Measured on synthetic views through a lens with `k1 = −0.38`, with rings of 30 to 45 px outer radius in the image, the centres were off by 0.31 px RMS, almost all of it towards the principal point; without distortion the same views gave 0.06 px.

A run can detect the rings a second time through the lens it calibrated:

```toml
[detector.ringgrid]
center_method = "photometric"
distortion_aware = {}
```

The run then calibrates once, builds each camera's lens from that calibration, detects every image of the camera again through it, and calibrates again with the same configuration and seed. The second calibration is the result. How the second detection uses the lens depends on the centre method:

- **Ellipse centres** are fitted in the lens's undistorted frame, where a ring's edges are ellipses again, and reported in image pixels.
- **Photometric centres** are still fitted in the image, through the best projective map of the marker's undistorted neighbourhood. That follows the distortion across the marker better than the homography does, but cannot bend with it, so part of the pull remains.

On the synthetic views above, detected through the true lens, the photometric centres came to 0.10 px RMS (0.08 px of it towards the principal point, against the 0.06 px floor without distortion); through the run, which detects through its own first calibration, the focal length went from 1.75 px to 0.58 px off the truth. **This gain is shown on synthetic images only.** On ideal synthetic images of real calibration cells replayed with their true poses and lenses (no noise, no rendering), with rings of about 13 and 20 px outer radius:

- On a three-camera rig, the centres' error against the truth fell about fourfold. The worst focal-length error went from 0.90 to 0.17 px with the larger rings and from 0.37 to 0.08 px with the smaller, and the hand-eye translation error from 0.27 to 0.06 mm.
- On a six-camera rig with tilted (Scheimpflug) sensors, the worst focal-length error went from 0.44 to 0.06 px, with no camera falling back.

The same cells rendered (256 samples per pixel, real poses and lenses, rendered pixels with ground truth) confirm the gain in the detections, the focal lengths and the hand-eye translation, but not in the hand-eye rotation. Option off → on, on a three-camera rig, eye-to-hand, 8 views, with large and small rings, and a six-camera tilted rig, eye-in-hand, 20 views:

| | three-camera, large rings | three-camera, small rings | six-camera tilted |
|---|---|---|---|
| detections vs truth, RMS px | 0.082–0.089 → 0.026–0.027 | 0.042–0.046 → 0.021–0.022 | 0.059–0.063 → 0.021–0.022 |
| radial mean px | −0.07 → −0.019 | −0.033 → −0.009 | −0.047 → −0.011 |
| worst fx/fy error px | 0.82 → 0.20 | 0.42 → 0.16 | 0.46 → 0.08 |
| hand-eye translation error | 0.292 → 0.123 mm | 0.059 → 0.020 mm | 0.067 → 0.014 mm |
| hand-eye rotation error | 0.0077° → 0.0167° | 0.0181° → 0.0149° | 0.0039° → 0.0066° |

The rotation got worse on two of the three. It follows the principal-point error of the reference camera, through which the hand-eye rotation is solved: a principal point off by δc turns that camera's rays by about δc / f. The rotation error after subtracting the reference camera's principal-point error divided by its focal length (δc / f, as an angle) is 0.0015–0.0031° in all six runs, with or without the option; with every principal point held at the truth and the option on, the large rings give 0.0004° and 0.039 mm, against 0.0033° and 0.268 mm with it off. So the option removes most of the ring-centre pull and improves the intrinsics and the hand-eye translation, but does not by itself improve a hand-eye rotation limited by a poorly determined principal point, as with few views. The rendered runs took 3.7 to 5.4 times as long as a plain run.

On real captures through lenses of this kind, an earlier version of the pass (without the checks below, and with fewer detections through the lens) moved the centres outwards by 0.02 to 0.07 px, while the reprojection error of the features both passes kept changed by −9 % to +3 %; whether the pass brings a real calibration closer to the truth is not yet shown.

- **Opt-in.** Without the setting nothing changes. With it, each image is detected again: one plain detection to measure the markers and four detections through the lens, each with the detector's own internal passes, then a second calibration. On six synthetic 1280 × 960 views of one camera, without a detection cache, a run took about four times as long as a single pass (3.3 to 3.7 times the processor time); the more of a run is detection rather than solving, the closer to that it gets. A repeated run with the same first calibration reads both detections from the cache.
- **The first pass is recorded.** The result (`DatasetCalibration::first_pass`, and a project run's record) holds each camera's first calibration: its features, RMS error and lens. A camera whose first calibration fails the run's quality checks (the project's thresholds, or the defaults), or whose lens cannot map its whole image one to one (a point it cannot map back, or a fold where an overfit coefficient turns the distortion back), keeps its plain detections, and the record says why (`LensFallback`). When no camera is detected through its lens, the first calibration is the result.
- **A failed second pass keeps the first result.** If the second calibration fails (too few usable views, a solve that fails), the result is the first calibration and `first_pass.second_pass_error` says why; only cancelling stops the run. `vcal run` prints a line per camera (its features and RMS error, and whether it was detected through its lens or why not) and what the result is, and writes the record to `first_pass.json` beside `calibration.json`.
- **Runs only.** `DatasetRun`, `vcal run`, a project run and Python's `calibrate_dataset` honour it. The input builders (`build_planar_input` and the others) and `detect_target` have no calibration to detect through, and refuse it with `RunError::DistortionAware`.
- **The cache and overlays.** The second detection is cached under a key that includes the lens, so a repeated run reads both detections from the cache. `detection_detail` returns the first (plain) detection; `detection_detail_through` with `FirstPass::detection_lens(camera)`, the lens the result's detections of the camera went through, returns the second, the one the result used. The ring overlays of the second detection carry no ellipses: they are fitted in the undistorted frame. The app shows the detections of the latest calibrated run.
- **Camera models.** Tested end to end on a Brown–Conrady camera, alone and in a three-camera rig with different lenses, one camera of which falls back to its plain detections; the lens maps are tested for a tilted (Scheimpflug) sensor and a fisheye (Kannala–Brandt) camera.

Smaller rings are the other answer, for a target not yet made: the pull grows with the ring's size in the image, and rings of at most 18 to 20 px outer radius keep it to a few hundredths of a pixel on such a lens ([Choosing a Target](#choosing-a-target)).

### Measured blur

The chessboard and PuzzleBoard detectors can also measure the blur at each corner: set `measure_blur = true` in the `[detector]` table (`ChessboardConfig::measure_blur`, `PuzzleboardConfig::measure_blur`). The ChArUco detector does not measure blur; a ring grid with photometric centres reports it for every marker without the setting (below); `measure_blur = true` with either target is an error. Each corner then carries the blur in `Feature::blur` (a `FeatureBlur`), and every observation built from the features carries it per point (`CorrespondenceView::blur`, a `PointBlur`; in JSON the view's optional `blur` list, `null` for a point without one). It is a measurement carried with the points: a calibration reads it only when it models a [blur shift](blur_shift.md) (`target.blur_shift`), and the points and their covariances are the same with or without it.

```toml
[target]
kind = "puzzleboard"
layout = "puzzle_130x130"
cell_size_m = 0.002

[detector]
measure_blur = true
```

At each corner the image is fitted with the printed squares (and a PuzzleBoard's dots) around it, blurred by a Gaussian of free covariance and integrated over each pixel, under a free local homography and illumination.

- **`psf_px`** is that Gaussian's covariance `Σ = [[xx, xy], [xy, yy]]`, in px², stored as `[xx, xy, yy]` like `cov_px`. Its principal axes are the directions of least and most blur, and `√(tr Σ / 2)` is its width σ (`PointBlur::sigma_px`).
- **It includes the pixel's area integration.** For a Gaussian lens PSF of covariance `Σ_o` and square pixels, `Σ = Σ_o + I/12`, so a perfectly focused camera has `Σ = I/12`. This is what the detector measured; a model of the optics adds `I/12` to its prediction before comparing it with `Σ`, rather than subtracting it here (on a sharp corner `Σ − I/12` is within its error of zero).
- **`cov`** is the 3×3 covariance of `(xx, xy, yy)`, px⁴. It allows for residuals correlated between neighbouring pixels, and a combination of `Σ` the print around a corner constrains weakly (with one edge direction, the width along that edge) shows as a large variance.
- **Accuracy.** On boards rendered through a known Gaussian lens blur of 1 and 2 px, the mean of `tr Σ / 2` over the corners is within 0.2 % of `σ² + 1/12`, and the corners scatter about it as their stated standard errors say. Under a non-Gaussian PSF (a defocus disc, a halo) `Σ` is the Gaussian that blurs the print most like the lens does, not the PSF's second moment; it then depends on the cell size and the pattern, so compare values measured on the same board. On rendered images blurred by a known defocus PSF (sensor tilt 0–15°, both sides of focus), the ratio of `√(tr Σ / 2)` to the PSF's second-moment width (pixel aperture removed on both sides) grows with the blur and depends on the target. As the PSF's σ goes from 0.5 to 4 px it goes from about 1.05 to 1.12 on chessboard corners, 1.06 to 1.19 on PuzzleBoard corners, 1.07 to 1.24 on plain ring markers (highest near σ = 2 px) and 1.07 to 1.37 on coded ring markers; a Gaussian part in the PSF brings it closer to 1. Read the width as the PSF's width only for a Gaussian PSF, or after calibrating the ratio for the target kind and blur range. An image whose black or white is clipped at 0 or 255 reads as sharper than it is.
- **Missing values.** A corner has no blur when the estimate declines it rather than give a number its standard error does not cover: when σ exceeds 0.3 of the cell or the blur reaches print outside the detection (corners at its edge see less of the board), when the corner is sharper than the pixel aperture (an in-camera sharpened image) or its blur is not resolved, or when too few labelled neighbours fix the local geometry.
- **Cost.** A few milliseconds per corner, single-threaded: a board of 476 corners adds about 1 to 2 s per image, which is why it is off by default. The PuzzleBoard is measured on the image as given, not on the upscaled copy it is detected on, at the reported corner positions. ChArUco targets do not measure blur.

[Focus and Depth of Field](focus.md) fits the plane of sharp focus to it.

**Ring markers.** With photometric centres every ring marker carries the blur its fit measured, in the same form: the fit's Gaussian edge width `σ` (px, including the pixel's area integration, about `√(σ_psf² + 1/12)` for a Gaussian PSF; for a defocus PSF see the ratios above) and anisotropy `[a, b]` give `Σ = σ² [[1 + a, b], [b, 1 − a]]`, so `√(tr Σ / 2) = σ`, and `cov` is propagated to first order from the fit's covariance of `(σ, a, b)`. That covariance is honest for differences between markers of one image; with the print radii estimated per image (the detector's default), all markers of an image share one further offset of `σ` it does not contain, about 0.001 px on coded markers and 0.008–0.05 px on plain rings, so compare markers within an image or allow one offset per image. A marker blurred beyond a quarter of its outer radius has no photometric centre and is not a feature.

In Python, `Features.blur_psf_px` `(N, 3)` and `Features.blur_cov` `(N, 3, 3)` hold it (NaN rows for a corner without one, `None` when no corner has one), and `Features.to_observation()` carries it into `Observation.blur` as `PointBlur` values.

## Corner Detector Overrides

The chessboard, ChArUco and PuzzleBoard detectors all start from a ChESS-family corner detector. Six optional overrides live in the manifest's `[detector.chess_corners]` table (and in each detector's `chess_corners` field). Each applies to the three targets alike, with two exceptions: a PuzzleBoard refuses `covariance`, and `upscale_2x` is for ChArUco only. Left out, each keeps the detector's own behaviour, so a manifest without them detects exactly what it did before they existed. They are hashed into the detection-cache key, so changing any of them re-runs detection.

| Field | Meaning |
|---|---|
| `strategy` | `"chess"` (the default) or `"radon"`. Radon is several times slower and less biased at a corner's sub-pixel position on sharp, finely sampled boards such as rendered ones. |
| `threshold_value` | Floor on the corner response, gating which response peaks become corners at all. Absolute under ChESS; under Radon a fraction in `(0, 1]` of the frame's maximum response. The response is that of the image the corner detector runs on (for a PuzzleBoard under ChESS, and with `upscale_2x`, the image upscaled 2×). |
| `min_corner_strength` | Floor on corner strength for entering the grid builder, gating which corners are trusted as lattice nodes. Defaults to `33.0`, which drops weak, defocused corners. |
| `refiner` | How each corner is placed to sub-pixel accuracy; see [below](#corner-refiners). Left out, the saddle point for a chessboard or a PuzzleBoard under ChESS (from 1.4), otherwise the strategy's own localizer. |
| `covariance` | Report each corner's position covariance; see [below](#corner-covariance-from-the-detector). Off by default. |
| `upscale_2x` | Find a ChArUco board's corners on a copy of the image upscaled 2×; see [below](#charuco-boards-with-small-squares). Off by default. |

**Set `min_corner_strength = 0.0` on small or soft image tiles.** There the floor can remove a third of the board, and the resulting sparse, unevenly covered view conditions worse than the weak corners did; the loss shows up as a diverged camera, not as a slightly worse residual.

### ChArUco boards with small squares

When a square of the board is about 35 px or smaller in the image, the corners and the marker edges lie so close together that the detector can lose part of the board, or find no board at all on a sharp image. Let it find the corners on a copy of the image upscaled 2×:

```toml
[detector.chess_corners]
upscale_2x = true
```

- **When to use it.** When views with small squares are lost or keep only a part of the visible corners. On one set of 48 sharp images with squares of 26 to 36 px, it found the board in the 3 images that had given none, and no image lost corners. It takes longer: on those images, of 0.2 megapixels, 3.6 ms per image instead of 3.0 ms.
- **When not to.** On larger or softer squares it can lose corners: on 120 images of a tilted camera rig with squares of 44 to 80 px it found 28 % fewer. Count the corners of your own images with and without it.
- **What stays the same.** Corner positions are in pixels of the image you give, and so are the refiner's pixel quantities. With the saddle point as the refiner, the positions of a corner found both ways differed by 0.014 px RMS there, with no common shift (0.001 px). ChESS's centre of mass, the default for ChArUco, depends more on the resolution: 0.15 px RMS, again with no common shift. Markers are read from the image as given.
- **What changes.** `threshold_value` and `min_corner_strength` act on the responses of the upscaled copy, so check them again if you set them.
- **Where it is refused.** The setting is an error for a chessboard, whose detector uses the image as given; for a PuzzleBoard, whose detector always finds its ChESS corners on such a copy; with `strategy = "radon"`, which supersamples the image itself; and with `covariance`, because neighbouring pixels of the copy share their noise and the covariance does not model that.

In Rust it is `ChessCornersConfig::upscale_2x`, in the manifest types `ChessCornersDetectorSpec::upscale_2x`.

### Corner refiners

The strategy finds the corners and places each one: ChESS by the centre of mass of its response peak, Radon by a fit to its response peak. `refiner` replaces that placement. **Chessboards and PuzzleBoards under ChESS use the saddle point by default** (`refiner` left out is `{ saddle_point = {} }`; see [the default corner localizer](#the-default-corner-localizer-changed-in-14)); ChArUco targets and the Radon strategy keep the strategy's own localizer unless `refiner` is set. Every pixel quantity below is in pixels of the image you give, for every target.

- **`{ saddle_point = {} }`**: the corner detector's saddle-point refiner. It fits a quadratic surface to the image patch around each corner and moves the corner to the fitted saddle. It works under either strategy and never removes a corner: under ChESS a corner the fit rejects or does not converge on keeps its centre-of-mass position (and, with `covariance`, that localizer's covariance); under Radon it keeps its peak-fit position. Its optional parameters are `radius` (half-size of the fitted patch, 1 to 16 px; default 2), `max_offset` (the largest move, 0 to 16.5 px, in effect at most `radius + 0.5`; default 1.5), `det_margin` (a saddle needs a fitted Hessian determinant below `−det_margin`; default 0.001) and `min_abs_det` (default 0.0001); the determinants are of the quadratic fitted to the 8-bit gray levels. ChArUco runs it in its re-detection pass too.
- **`{ radon_locator = {} }`**: ChESS located by Radon. ChESS finds the corners, with its absolute response floor and its strengths, which `threshold_value` and `min_corner_strength` keep tuning. The image is also detected whole with the Radon strategy, at a low response floor, and each ChESS corner moves to the nearest Radon corner within `max_distance_px` (0.05 to 4 px; default 1), keeping its ChESS orientation and strength. A Radon corner places one ChESS corner only, the nearest. `threshold_value` is that Radon detection's floor, a fraction in `(0, 1]` of the frame's strongest Radon response (default 0.05). This gives Radon's sub-pixel positions without Radon's frame-relative floor, which on ChArUco and PuzzleBoard targets lets marker edges and dots into the corners. It needs the ChESS strategy (under `strategy = "radon"` the corners are Radon's already, and the setting is refused) and costs a whole-image Radon detection besides the ChESS one (the detection took 1.7 to 5.2 times as long on three datasets; the saddle point costs about nothing). On a ChArUco board it places the corners the board is assembled from; the detector's re-detection of corners around the decoded markers keeps ChESS.

  `on_unmatched` says what happens to a ChESS corner left without a Radon corner: `"drop"` (the default, and it stays the default) drops it, so that every corner has one localizer and one bias, and lists it in the detection detail as an `unlocated` rejected point; `"keep_chess"` keeps it at its ChESS position and covariance. **Check the feature count.** On plain chessboards the locator kept every corner; on small ChArUco and PuzzleBoard cells its Radon detection confirmed far fewer: it dropped 23 % and 61 % of the corners on two ChArUco rigs and 21 % to 42 % on three low-resolution PuzzleBoard cameras. Compare the features per view with and without it before trusting a lower reprojection error.
- **`{ center_of_mass = {} }`**: ChESS's own centre of mass, with no refiner: the chessboard's and PuzzleBoard's default before 1.4, and what ChArUco targets use when `refiner` is left out. It needs the ChESS strategy (under `strategy = "radon"` it is refused). Set it to get earlier results back.

```toml
[target]
kind = "chessboard"
rows = 9
cols = 6
square_size_m = 0.025

[detector.chess_corners]
refiner = { saddle_point = {} }
```

```toml
[target]
kind = "chessboard"
rows = 9
cols = 6
square_size_m = 0.025

[detector.chess_corners]
refiner = { radon_locator = { max_distance_px = 1.0, on_unmatched = "drop" } }
```

A refiner takes its parameters in a table, empty for the defaults: `refiner = "saddle_point"` is refused with an error naming `refiner = { saddle_point = {} }`.

In Rust the detector's option is `ChessCornersConfig::refiner` (`CornerRefiner::SaddlePoint(SaddlePointRefiner::new())` or `CornerRefiner::RadonLocator(RadonLocator::new())` or `CornerRefiner::CenterOfMass(CenterOfMassRefiner::new())`; their defaults are the associated constants such as `SaddlePointRefiner::DEFAULT_RADIUS`), the manifest's `ChessCornersDetectorSpec::refiner` (`CornerRefinerSpec`). A parameter out of its range is an error before any detection.

On rendered chessboards with exact ground truth, the saddle point under ChESS placed the corners at 0.012 px RMS from the truth, against the Radon strategy's 0.058 px and ChESS's 0.135 px. The Radon locator, and ChArUco and PuzzleBoard targets, were not measured against a truth. On real captures, where there is no ground truth, the reprojection error is what can be compared, and it measures how well the calibration model fits the corners, not how close they are to the truth: a lower one is not by itself a reason to change localizer. Why the chessboard's and PuzzleBoard's default changed is [below](#the-default-corner-localizer-changed-in-14).

#### The default corner localizer (changed in 1.4)

From 1.4, a chessboard or a PuzzleBoard under the ChESS strategy places its corners with the saddle point when `refiner` is left out. Earlier releases used ChESS's centre of mass. A PuzzleBoard's corner detector runs on a 2× upscaled copy of the image, and the default saddle point is scaled for it as an explicit one is (its patch and offset in input pixels stay the documented ones).

- **Why.** The centre of mass pulls each corner toward the pixel grid by an amount that depends on where the corner falls within its pixel. That is a systematic error, and it shows on real captures without a ground truth: the sub-pixel parts of the detected positions gather at whole pixels instead of spreading evenly. The saddle fit removes it. It also scatters the corners less about the fitted model, costs about the same time, and kept every board the centre of mass found.
- **What it does not show.** That the calibrated parameters are more accurate: none of the captures it was compared on has a ground truth, and a lower reprojection error is a closer fit, not a closer estimate. The one external check, a robot's prediction of views left out of the calibration, was unchanged on one robot chessboard, 4 % worse on another and unchanged on three robot PuzzleBoards, and on chessboards calibrations from two halves of the views did not agree more closely on the focal length.
- **What moves.** Corner positions move by about 0.1 px. Reprojection errors fall (by 8–42 % on the regression suite's chessboards) and the intrinsics move within their stated uncertainty (at most 1.4 standard deviations there). A view can gain a board it had none for, because the board is assembled from the refined positions: on one suite dataset a view whose corners the centre of mass labelled one cell off now gives its whole board of 54 corners. A PuzzleBoard can instead lose a few corners at the edge of the visible board (up to about 1 %), where the saddle fit's patch reaches past the decoded squares.
- **Getting the old numbers back.** Set `refiner = { center_of_mass = {} }` under `[detector.chess_corners]` (JSON `{"center_of_mass": {}}`, Rust `CornerRefiner::CenterOfMass(CenterOfMassRefiner::new())`).
- **Caches.** A detection cache keys every entry by the detector's output revision, which changed with the default: detections cached by an earlier release are not reused, and are computed again.

### Corner covariance from the detector

The chessboard and ChArUco detectors can report, for every corner, the covariance of its position: the image noise propagated through the corner localizer, plus the localizer's systematic-error model. Ask for it in the manifest:

```toml
[detector.chess_corners.covariance]
image_noise = { stated = 2.0 }
```

`image_noise` is `"estimate"` (the default when the section is present) or `{ stated = σ }`, the standard deviation of the image's pixel noise in gray levels of the 8-bit image (finite and at least 0), for example the standard deviation of the difference of two frames of a static scene divided by √2.

With the section present, every observation carries the covariances in `cov_px` (px², `[xx, xy, yy]` in `Feature::cov_px`), the residuals are whitened by them, and the report gives the unit-weight scale factor σ̂₀ instead of an RMS in pixels; see [Per-Point Covariance](uncertainty_point_covariance.md). Positions are identical with and without it.

- **JPEG and demosaiced images.** The per-image noise estimate is unreliable there, and the detector may then report no covariance. The run stops with an error naming the image and suggesting `image_noise = { stated = σ }`. No corner is dropped to get past this.
- **Supported targets.** `chessboard` and `charuco`. The PuzzleBoard detector reports no corner covariance (its other corner options apply), and a ring grid states its centres' through `[detector.ringgrid]` ([above](#ring-centre-covariance)); a manifest that sets `chess_corners.covariance` for another target is an error, raised before any detection.
- **A report, not a recommended weight.** On real chessboard and ChArUco images, weighting a calibration by the detector's covariance did not improve its accuracy on held-out views, and on some cameras it made it slightly worse; its stated uncertainty was no closer to the real scatter either. Compared corner by corner with the residuals on held-out views, the covariance even ranks corners in the wrong order: corners with a larger reported covariance agree better with the calibrated geometry ([chess-corners-rs issue 136](https://github.com/vitalyvorobyev/chess-corners-rs/issues/136)). Use it to inspect a detection, not to weight a calibration; it stays off unless you ask for it. The [ring-centre covariance](#ring-centre-covariance) is a different estimate and is not affected. The setting is part of the detection-cache key.

In Python, `Features.cov_px` is the `(N, 3)` array of covariances (`None` when not requested), and `Features.to_observation()` carries it into the observation.

`detector.min_features_per_view` (a manifest field, not a detector option) sets the minimum number of features for a view to be kept. It defaults to 4, the homography minimum. Raise it for detectors whose sparse detections are unreliable, such as ring-grid decodes with fewer than 8 markers. A plain chessboard in a shared-frame topology needs no floor: the whole-board rule above already applies.

## Calling a Detector Directly

A `DetectorConfig` names the target and carries its typed configuration, one variant per detector; the set is closed and owned by the crate. It detects in an 8-bit grayscale `GrayImageView` (row-major pixels; decode and convert the image with any library):

```rust,no_run
use vision_calibration::detect::{ChessboardConfig, DetectorConfig, GrayImageView};
# fn main() -> anyhow::Result<()> {

let config = DetectorConfig::Chessboard(ChessboardConfig::new(17, 28, 0.02)); // rows, cols, square (m)
let gray = image::open("data/kuka_1/01.png")?.to_luma8();
let features = config.detect(GrayImageView::new(gray.width(), gray.height(), gray.as_raw())?)?;
println!("{} corners", features.len());
# Ok(())
# }
```

`ChessboardConfig`, `CharucoConfig`, `PuzzleboardConfig` and `RinggridConfig` reject unknown fields when deserialized, so a typo in a hand-written config fails loudly. Each detector sits behind its own cargo feature of `vision-calibration-detect` (`chessboard`, `charuco`, `puzzleboard`, `ringgrid`; all on by default), so a build that needs one target does not compile the others. The facade crate's `vision_calibration::detect` module re-exports the configs, the cache, `Feature` and the error types.

To get features into a calibration without a manifest, build the problem input from `Feature` values yourself: `world_xyz` and `image_xy` are exactly the `points_3d` and `points_2d` of a `CorrespondenceView`.

The facade's `dataset_runner::detect_target` runs a detector from a manifest's `target` (and optional `detector`) section instead of a detector config, lowered exactly as a manifest run lowers it:

```rust,no_run
use vision_calibration::dataset::TargetSpec;
use vision_calibration::dataset_runner::detect_target;
use vision_calibration::detect::GrayImageView;
# fn main() -> anyhow::Result<()> {

let target = TargetSpec::chessboard(17, 28, 0.02); // rows, cols, square (m)
let gray = image::open("data/kuka_1/01.png")?.to_luma8();
let features = detect_target(GrayImageView::new(gray.width(), gray.height(), gray.as_raw())?, &target, None)?;
# Ok(())
# }
```

### In Python

`detect_target` takes a `(H, W)` `uint8` grayscale numpy image and the target as its manifest payload, and returns a `Features` table: `image_xy` `(N, 2)` and `world_xyz` `(N, 3)` arrays. An impossible target (an unknown ChArUco dictionary) raises `RunError` with `kind == "invalid_target_config"`; an image without a usable board gives an empty table.

```python
import numpy as np
from PIL import Image
import vision_calibration as vc

target = {"kind": "chessboard", "rows": 17, "cols": 28, "square_size_m": 0.02}
views = []
for path in ["data/kuka_1/01.png", "data/kuka_1/02.png", "data/kuka_1/03.png"]:
    gray = np.asarray(Image.open(path).convert("L"))
    features = vc.detect_target(gray, target)
    print(path, len(features), "corners")
    views.append(vc.PlanarView(observation=features.to_observation()))
result = vc.planar_intrinsics.run_calibration(vc.PlanarIntrinsicsInput(views=views))
```

`vc.reject_ambiguous_detection(features)` returns the detection, or an empty one when two features share an image point.

## Inspecting a Detection

A wrong detection is found by looking at it. `DetectorConfig::detect_detailed` returns a `DetectionDetail`: the features `detect` returns for the same image, bit for bit, with what an overlay needs to judge them.

- **`outcome`**: `detected`; `not_found` with the detector's own reason (for a ChArUco board, why the marker match of each grid component failed); `ambiguous`, a detection that repeated a pixel or a target point and was dropped whole (with the counts); or `filtered`, a board found but every feature left out (see `rejected`).
- **`target`**: the overlay data of the target kind, tagged by `kind`. Its `corners` (chessboard, ChArUco, PuzzleBoard) or `rings` (ring grid) list holds one entry per feature, in feature order, so an overlay item and the feature it draws share an index, and the feature's `world_xyz` names it in a project's feature exclusions. A corner carries its lattice label, its id (ChArUco, PuzzleBoard), the detector's score and, on a chessboard, the directions of its two grid lines; a ring carries its id or lattice cell, its confidence, its fitted ellipses, the estimator of its centre and, for a photometric centre, the statistical part of the detector's covariance of it (without the blur-gradient term `Feature::cov_px` adds). A ChArUco detail adds the decoded markers (their quads start at the square's top-left on the board) and the marker cells whose bits match another marker of the board better than the one the board places there; a PuzzleBoard detail adds each code bit read between two kept corners with whether it matches the master pattern, and the decode summary; a ring grid adds the origin dots of a plain board, predicted through the board homography. The chessboard, ChArUco and PuzzleBoard details carry the detector's localization summary (`quality`).
- **`rejected`**: the point candidates left out, each with its reason: a chessboard corner no grid took (near the board, or the strongest 1 000 when no board was found), a corner labelled outside the declared board (with the target point it would have had), a ring marker the detector could not place on the board, or one whose photometric fit fell back to an ellipse centre (among them those blurred beyond a quarter of their radius).

Positions are image pixels with the centre of pixel `i` at `i`, angles radians clockwise on screen from +x. What a detector does not report is left empty: ChArUco and PuzzleBoard corners carry no grid-line directions and list no unlabelled candidates, and the leave-one-out residual is an aggregate (`quality.local_residual_rms_px`), not a per-corner value.

```rust,no_run
use vision_calibration::detect::{
    ChessboardConfig, DetectionOutcome, DetectorConfig, GrayImageView, TargetDetail,
};
# fn main() -> anyhow::Result<()> {

let config = DetectorConfig::Chessboard(ChessboardConfig::new(17, 28, 0.02));
let gray = image::open("data/kuka_1/01.png")?.to_luma8();
let detail = config.detect_detailed(GrayImageView::new(gray.width(), gray.height(), gray.as_raw())?)?;
if let DetectionOutcome::NotFound { reason } = &detail.outcome {
    println!("no board: {reason}");
}
if let TargetDetail::Chessboard(board) = &detail.target {
    for (feature, corner) in detail.features.iter().zip(&board.corners) {
        println!("{:?} at {:?}, score {}", corner.grid, feature.image_xy, corner.score);
    }
}
println!("{} candidates left out", detail.rejected.len());
# Ok(())
# }
```

`dataset_runner::detect_target_detail` does the same from a manifest's `target` section. `dataset_runner::detection_detail(spec, base_dir, camera, image, detection)` returns the detail of the detection a manifest run makes of one of its images: the same detector, region of interest and cache key, so with the run's cache it shows the features the run used. It stores the detail beside the cached features and reuses it while the two agree; when the cached features differ from a fresh detection it returns `RunError::DetailMismatch` rather than show a detection the run did not use. The detail is JSON with a published schema (`schemas/detection_detail.json`).

`dataset_runner::cached_detection(spec, base_dir, camera, image, cache)` says what the cache holds for one image without detecting or decoding it: `None` when a run would detect the image, else the cached features' count and the outcome of a stored detail (`CachedDetection`). It reads the image file, since the cache key is its content with the detector, its configuration and the camera's region of interest, exactly as a run keys it, so a manifest edit that changes the detection (another detector option, another region) reports every image as not cached. An application lists which images of a dataset are detected this way.

In Python, `dataset_runner.cached_detection(manifest, camera, image, cache)` returns `None` or `{"feature_count", "detail_outcome"}`, and `dataset_runner.detect_target_detail(image, target)` and `dataset_runner.detection_detail(manifest, camera, image, cache=...)` return a `DetectionDetail` whose `features` is a `Features` table and whose `outcome`, `target` and `rejected` are the payloads above.

## The Detection Cache

Detection dominates the cost of iterating on a calibration: the solvers take milliseconds to seconds, the detectors seconds per image. The `DetectionCache` trait stores detections so a rerun with the same images and the same detector parameters reads files instead of detecting again.

A cache entry is keyed by `CacheKey`:

- **the image content**: a 64-bit FNV-1a digest of the raw file bytes. File modification time is deliberately not used, so moving or copying an image does not invalidate its entry;
- **the detector name**: `"chessboard"`, `"charuco"`, ... (laser extraction uses a `laser:<name>` namespace);
- **the configuration**: a hash of the detector configuration serialized to JSON with sorted keys, together with the crop the image was detected in, the crate's release and the detector's output revision (`CacheKey::for_detection`). Semantically equal configurations collide on purpose; changing any detector parameter, upgrading the detector stack or bumping a detector's output revision gives a new key and so recomputes, while the entries of the other detectors stay valid. The pixels of a lossy image (JPEG, WebP, TIFF) also depend on the version of the image decoder, which can move features by about a hundredth of a pixel, so the key of such an image covers how the running build decodes one.

```rust,no_run
use vision_calibration::detect::{
    CacheKey, CachedFeatures, ChessboardConfig, DetectionCache, DetectorConfig, FsDetectionCache,
    GrayImageView,
};
# fn main() -> anyhow::Result<()> {
# let config = DetectorConfig::Chessboard(ChessboardConfig::new(17, 28, 0.02));

let cache = FsDetectionCache::new("cache/kuka_1");   // created on first write
let bytes = std::fs::read("data/kuka_1/01.png")?;
let key = CacheKey::for_detection(&bytes, &config, None); // no crop

let features = match cache.get(&key)? {
    Some(hit) => hit.features,
    None => {
        let gray = image::load_from_memory(&bytes)?.to_luma8();
        let features = config.detect(GrayImageView::new(gray.width(), gray.height(), gray.as_raw())?)?;
        cache.put(&key, &CachedFeatures::new(features.clone()))?;
        features
    }
};
# Ok(())
# }
```

`FsDetectionCache` writes one JSON file per entry under its root, named `<image>-<detector>-<config>.json` with a portable file-name encoding that is valid on Linux, macOS and Windows, and a detection's detail beside it as `<image>-<detector>-<config>.detail.json` (`get_detail`, `put_detail`), which a calibration never reads. A cache of your own that does not implement the two detail methods stores no detail. Entries are written atomically, so the cache is safe under concurrent readers and writers. The dataset runner takes a `Detection` mode: `Detection::Cached(&cache)` reuses and stores entries, `Detection::Refresh(&cache)` detects every image again and overwrites its entry, and `Detection::Uncached` uses no cache. The cache is any `&dyn DetectionCache`, so an application can supply its own store.

In Python, `vc.FsDetectionCache(root)` is the filesystem cache, passed as `cache=` to `calibrate_dataset` and the `build_*_input` functions (without one, every image is detected). Its `get(key)` and `put(key, features)` take a `CacheKey`; `CacheKey.from_inputs(image_bytes, detector, config)` keys entries you manage yourself.

## Choosing a Target

The detectors differ in what a *partial* view gives you:

- A **chessboard** is labelled from its own top-left corner in each image, so only complete views of the board are safe in a rig or hand-eye run (see above).
- **ChArUco**, **PuzzleBoard** and **coded ring-grid** targets identify every corner or marker, so any visible part of the board is usable and the target frame is the same in every view. This matters when a robot occludes the board or the board is larger than the field of view of some cameras.
- A **plain ring grid** with origin dots is labelled in the board frame too, but only in views that show its origin dots (see above).

On a strongly distorting lens, mind the size of the ring markers in the image: a ring's centre is pulled towards the principal point by a few hundredths of a pixel at 18 px outer radius and by up to a tenth of a pixel at 40 px. Prefer rings of at most 18 to 20 px outer radius in the image on such a lens, or detect through the calibrated lens ([above](#distortion-aware-detection)).

Whatever the target, the accuracy of the calibration is bounded by the accuracy of the detected points. The reprojection floor on real data is usually set by the detector and the print quality, not by the solver. The [per-feature residuals](per_feature_residuals.md) show whether the error is spread evenly or concentrated on a few views or corners.

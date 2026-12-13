# ADR 0038: Distortion-Aware Ring Detection Is a Second Pass of the Run

## Context

Without a lens model, `ringgrid` models each ring marker through the board
homography and a per-marker affine map. Under strong lens distortion the
marker's edges are curved across it and neither map can bend: the fitted
centre is pulled towards the principal point, more for larger rings
(`docs/notes/ringgrid-bias.md` § Strong lens distortion). The calibration
absorbs the pull at a tight reprojection RMS while the focal length,
distortion and hand-eye translation move. `ringgrid` accepts a pixel mapper
(`detect_with_mapper`). The mapper needs a camera model, which is what the
calibration produces: a chicken-and-egg that a second pass breaks.

What `ringgrid` 0.19.3 does with a mapper (read from its source):

- **Ellipse centres** (`center_method = "ellipse"`): the edges are sampled
  and the conics fitted in the working frame, where a ring's edges are
  conics again; the centre is mapped back to image pixels.
- **Photometric centres** (`"photometric"`): the fit still runs in image
  pixels (`detector/photometric_refine.rs`). Its local map from board to
  image becomes the best homography through the marker's mapped
  neighbourhood (a 5 × 5 grid at 0.65 of the outer radius sent through
  `working_to_image`), in place of the board homography and an affine
  correction. It follows the distortion across the marker better, but it is
  projective and cannot bend with it.

## Decision

- **A run-level second pass, opt-in.** The manifest key
  `detector.ringgrid.distortion_aware = {}` (`RinggridDistortionAwareSpec`,
  an empty `#[non_exhaustive]` struct, so options can be added without a
  break) makes `calibrate_dataset_with` (behind `DatasetRun`, project runs,
  `vcal` and the Python dataset runner) calibrate once, build each camera's
  lens from its calibrated `CameraParams`, re-detect every image of that
  camera through it, and calibrate again with the same config, seed and
  options. The second calibration is the result. Absent, nothing changes.
- **The first pass is recorded and checked.** `DatasetCalibration` and a
  project run's record carry `first_pass` (`FirstPass`: per camera its
  features, RMS error, lens, and a typed `LensFallback` when it was not
  re-detected). A camera keeps its plain detections, and the record says
  why, when the first calibration fails the run's quality checks (`assess`
  with the project's thresholds, the defaults for `DatasetRun`; a failed
  check of the camera or of the whole result), when its lens cannot map the
  image's corners and edge midpoints there and back (`OutsideDomain`), when
  its lens folds inside the image (`Folds`, below), or when no lens model
  can be built. When no camera is re-detected the second calibration is
  skipped and the first is the result.
- **A failed second pass keeps the first result.** When the second
  calibration fails (fewer usable views than the problem needs, a solve
  that fails), the run's result is the first calibration, from every
  camera's plain detections, and `FirstPass::second_pass_error` holds the
  error's message. `FirstPass::detection_lens(camera)` is then `None` for
  every camera: the detail and overlays serve the plain detections, the
  ones the result used, and a project's unmatched exclusions are the first
  detection's (the second pass records its matches apart and they replace
  the first's only when it succeeds). Cancellation is not a failure of the
  pass: it ends the run.
- **The domain is checked for folds.** The corner and edge round trips
  cannot see a fold that a strong higher-order coefficient puts between
  them: the inverse converges to one of the preimages and maps back. The
  run also scans the forward map's Jacobian determinant along the
  half-lines from the principal point through the image's corners and edge
  midpoints (in steps of 1/256 of the distance, until the map leaves the
  image), and falls back with `LensFallback::Folds` where its sign changes.
  For a radial distortion the determinant is `(r_d / r) · dr_d/dr`, so this
  is the test `dr_d/dr > 0`; the same test covers tangential terms and a
  tilted sensor. Limit: a fold confined between those eight half-lines, or
  narrower than a step, is not seen.
- **One iteration.** After the first calibration a lens is typically within
  a fraction of a pixel of its truth over the image. Across a marker of
  radius r such an error changes the mapping by about r times its gradient,
  which moves a mapped marker centre by about a thousandth of a pixel. What
  remains after the second pass is the mapped detector's own floor, not the
  lens's error, so a third pass gains nothing measurable.
- **The working frame is the camera's pinhole**: image → working is
  back-projection to the unit-depth plane and the camera's `K`; working →
  image is its inverse. The working frame keeps the image's pixel scale.
  Each map checks its own round trip within 1e-3 px and gives `None`
  otherwise: an inverse that did not converge, or a point past the fold of
  a radial distortion, where the forward map stops being one-to-one. The
  lens model is the camera's (projection, distortion and sensor), through
  core's camera; no camera math in the detect crate. Tested end to end on a
  Brown–Conrady pinhole camera, alone and in a three-camera rig with
  different lenses, one of whose cameras falls back on its coverage; the
  lens maps are unit-tested for a Scheimpflug sensor and an equidistant
  (Kannala–Brandt) camera.
- **The detect crate stays independent of core** (ADR 0006): it takes a
  `PixelMapper` trait of plain `[f64; 2]` maps, and
  `DetectorConfig::detect_with_mapper` / `detect_detailed_with_mapper`.
  Only the ring grid takes a mapper; another detector refuses one with
  `InvalidConfig`. The trait, both methods and
  `CacheKey::for_mapped_detection` are `#[doc(hidden)]` workspace internals
  (AGENTS.md §2), outside the semver promise; the facade does not re-export
  the trait. The dataset run is the supported entry point; the pipeline's
  crate-private `CameraLens` implements the trait.
- **Scale priors in the wrapper.** `ringgrid` runs a mapped detection at one
  marker-scale prior, which serves both of its stages: a seeding pass in
  image pixels and fits in the working frame, where undoing a barrel
  distortion enlarges the markers away from the centre (about 1.5×
  mid-field and 2.4× at a corner under `k1 = −0.38`). The wrapper first runs
  the plain adaptive detection, then the mapped one at the measured range of
  outer diameters in the image and in the working frame (each ellipse's axis
  end points mapped), each widened by a quarter, and at `ringgrid`'s two-tier
  bracket around the image median. Without a measured marker the plain
  detection is the result.
- **Merging the runs.** The first of the runs (in the priors' order) that
  placed the most markers is the base. Markers of the others are added only
  where the base can check them: the base has a working-frame homography
  and at least four placed markers, and the marker has its working-frame
  centre; otherwise the base is the result unchanged. A marker is added at
  a new board position, more than half the base's median marker spacing
  (image) from every base marker, and within 3 px of the base homography's
  prediction in the working frame, first come first served per board
  position in the priors' order. A run anchored one lattice step off, or a
  misdecoded marker, names a new board position at a marker the base
  already has and is dropped.
- **Cache and detail.** A mapped detection's key adds the lens's
  `CameraParams` (JSON) and the mapped algorithm's revision
  (`{"mapped_revision": 1, "lens": …}`) to the plain key
  (`CacheKey::for_mapped_detection`); the plain keys are unchanged. The
  revision is bumped with any change to what a mapped detection returns
  (the scale priors and their margin, the merge rules and tolerances, the
  priors' order), so a cache an earlier revision filled is not served. A
  re-run with the same first calibration hits the cache for both passes.
  `detection_detail_through` and `cached_detection_through` serve the
  second pass's detection for a lens (`FirstPass::detection_lens`); the
  studio serves the latest calibrated run's, and a project's unmatched
  exclusions are those of the detection the result used.
- **Entry points without a calibration refuse the key.** The converters
  (`build_*_input`) and the single-image `detect_target(_detail)` return
  `RunError::DistortionAware` rather than detect plainly (AGENTS.md §5).

## Consequences

- Additive: an optional manifest key, an optional `first_pass` in the
  result and the run record, a `RunError` variant, two detail functions; no
  schema or export version change; default results unchanged bit for bit.
- Cost: each image is detected again through its lens: one adaptive
  detection and four mapped detections, each with `ringgrid`'s own
  internal passes, then a second calibration. Measured on this revision:
  about 4× the run time of a single pass, on the six synthetic
  1280 × 960 views of one camera of the pipeline's test (`k1 = −0.38`,
  photometric centres, release build, no detection cache): CPU time
  3.3–3.7× and wall time 2.4–5.0× that of the plain run (the wall time on
  a machine busy with other builds). With the plain detections already cached (a
  plain run before), the distortion-aware run still took 2.5–3.1× the
  plain run's wall time, because the marker measurement detects each image
  again (and a camera that falls back is detected twice without a cache;
  backlog DETECT-RING-PROBE-CACHE). A repeated run with the same first
  calibration reads every detection from the cache. Runs whose time is
  mostly the solve pay less: an earlier revision (three mapped detections)
  took 2.1× on a real two-camera calibration.
- The ring centres of the second pass carry no ellipses in the detection
  detail: the ellipses are fitted in the working frame.
- Measured on synthetic views with `k1 = −0.38` (outer radius about
  30–45 px in the image), detected through the **true** lens: photometric
  centres go from 0.31 px RMS (−0.29 px towards the principal point) to
  0.10 px RMS (−0.08 px); without distortion the same views give 0.06 px
  with no radial component. Through the run (the lens from the first
  calibration), the calibrated focal length moves from 1.75 px off to
  0.58 px off, and `k1` from 1.8e-3 to 0.7e-3 off. The remaining radial
  pull is the photometric fit's projective local map; a mapper-aware
  photometric model in `ringgrid` would remove it.
- Validated against the truth of etendue's replay of real cells. These are
  real poses and lenses, but the pixels are ideal analytic images (exact
  ring coverage, Gaussian blur σ 0.6 px, no noise), measured before the
  stricter merge preconditions.
  - On a three-camera rig with ≈ 20 px rings, detections went from
    0.084–0.090 to 0.021–0.023 px RMS against the truth. The worst fx/fy
    went from 0.896 to 0.172 px and the hand-eye from 0.270 to 0.064 mm.
  - On ≈ 13 px rings, the worst fx/fy went from 0.367 to 0.078 px.
  - On a six-camera tilted rig (Scheimpflug sensors, the tilted lens map's
    first use beyond unit tests), the worst fx/fy went from 0.436 to
    0.061 px and the hand-eye from 0.075 to 0.016 mm.
  - No camera fell back. The released 1.1.0 and the branch with the key off
    agree to within 2 features, so the gain is the option's.
  - The radial pull left (≈ −0.019 px at 20 px rings, −0.009 px at 13 px)
    is consistent with the photometric local map's r² growth.
- Measured again downstream on etendue's Blender-rendered replays (256
  samples, real poses and lenses, rendered pixels with ground truth): a
  three-camera rig, eye-to-hand, 8 views, with large and small rings, and a
  six-camera tilted rig, eye-in-hand, 20 views. Option off → on:
  - Detections against the truth went from 0.082–0.089 to 0.026–0.027 px
    RMS (large rings), 0.042–0.046 to 0.021–0.022 px (small) and
    0.059–0.063 to 0.021–0.022 px (six-camera); the radial mean from −0.07
    to −0.019, −0.033 to −0.009 and −0.047 to −0.011 px.
  - The worst fx/fy went from 0.82 to 0.20, 0.42 to 0.16 and 0.46 to
    0.08 px; the hand-eye translation from 0.292 to 0.123 mm, 0.059 to
    0.020 mm and 0.067 to 0.014 mm.
  - **The hand-eye rotation got worse on two of the three**: 0.0077° to
    0.0167°, 0.0181° to 0.0149°, 0.0039° to 0.0066°. It follows the
    reference camera's principal-point error (δc / f): the rotation error
    after subtracting that camera's principal-point error divided by its
    focal length is 0.0015–0.0031° in all six runs, unchanged by the
    option, and with every principal point at the truth
    and the option on the large rings give 0.0004° and 0.039 mm, against
    0.0033° and 0.268 mm with it off.
  - So the option removes most of the ring-centre pull and improves the
    intrinsics and the hand-eye translation; it does not by itself improve
    a hand-eye rotation limited by a poorly determined principal point
    (few views). The ideal analytic images above did not show this; the
    rendered images do not reproduce their rotation result.
  - Run time, measured downstream: 3.7–5.4× the plain run.
  - Real captures with a truth are not yet shown
    (`docs/notes/ringgrid-bias.md` § Ground-truth validation).

## Alternatives rejected

- **A camera seed instead of a first calibration** (a `seed` or a device
  spec): available only where one is given; the run's own first
  calibration is always there. A seeded run already starts the first pass
  from its seed.
- **Iterating to convergence**: see "One iteration" above.
- **Correcting the centres with a model of the bias**: the bias depends on
  the marker's size, blur and position; detecting through the lens removes
  it at its source.
- **Smaller rings only** (target-design guidance): stays the advice for
  new targets, but does not help a capture already made.
- **Working-frame priors only**: on the synthetic views they seed fewer
  markers than image priors (the seeding pass runs in image pixels); both
  are kept.
- **A multi-scale mapped detection in `ringgrid`**: the right home for the
  scale handling above, not available in the `ringgrid` the workspace
  uses; the wrapper's priors and merge are replaced by it when it is.

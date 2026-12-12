# ADR 0038: Distortion-Aware Ring Detection Is a Second Pass of the Run

## Context

Without a lens model, `ringgrid` models each ring marker through the board
homography and a per-marker affine map. Under strong lens distortion the
marker's edges are curved across it and neither map can bend: the fitted
centre is pulled towards the principal point, more for larger rings
(`docs/notes/ringgrid-bias.md` § Strong lens distortion). The calibration
absorbs the pull at a tight reprojection RMS while the focal length,
distortion and hand-eye translation move. `ringgrid` accepts a pixel mapper
(`detect_with_mapper`): it detects and fits in a working frame the mapper
defines and reports each centre in image pixels. The mapper needs a camera
model, which is what the calibration produces: a chicken-and-egg that a
second pass breaks.

## Decision

- **A run-level second pass, opt-in.** The manifest key
  `detector.ringgrid.distortion_aware = {}` (`RinggridDistortionAwareSpec`,
  an empty `#[non_exhaustive]` struct, so options can be added without a
  break) makes `calibrate_dataset_with` (behind `DatasetRun`, `vcal` and
  the Python dataset runner) calibrate once, build each camera's lens from
  its calibrated `CameraParams`, re-detect every image of that camera
  through it, and calibrate again with the same config, seed and options.
  The second calibration is the result. Absent, nothing changes.
- **The working frame is the camera's pinhole**: image → working is
  back-projection to the unit-depth plane and the camera's `K`; working →
  image is its inverse. The working frame keeps the image's pixel scale, so
  a ring's size there is close to its size in the image. A pixel whose
  back-projection does not reproject within 1e-3 px is outside the mapper's
  domain. The lens model is the camera's (projection, distortion and
  sensor), through core's camera; no camera math in the detect crate.
- **The detect crate stays independent of core** (ADR 0006): it takes a
  `PixelMapper` trait of plain `[f64; 2]` maps, and
  `DetectorConfig::detect_with_mapper` / `detect_detailed_with_mapper`.
  Only the ring grid takes a mapper; another detector refuses one with
  `InvalidConfig`. The pipeline's crate-private `CameraLens` implements the
  trait. The facade does not re-export the trait: the run is the supported
  entry point.
- **Scale priors in the wrapper.** `ringgrid` runs a mapped detection at one
  marker-scale prior, seeded by a single-scale pass. On a board seen at a
  wide range of marker sizes that finds fewer markers than the adaptive
  detection the single pass uses. The wrapper first runs the adaptive
  detection, then the mapped one at the measured range of outer diameters
  (widened by a quarter each way) and at `ringgrid`'s two-tier bracket
  around their median, and merges the results by board position, starting
  from the run that placed the most markers. Without a measured marker it
  falls back to the plain detection.
- **Cache.** A mapped detection's key adds the lens's `CameraParams` (JSON)
  to the plain key (`CacheKey::for_mapped_detection`); the plain keys are
  unchanged. A re-run with the same first calibration hits the cache for
  both passes.
- **The converters (`build_*_input`) detect once**, without the key: they
  have no calibration to map through. The acceptance bench uses them, so
  the key does not change its numbers.

## Consequences

- Additive: an optional manifest key, a detect-crate trait and two methods,
  a cache-key constructor; no schema or export version change; default
  results unchanged bit for bit.
- A run with the key costs a second detection of every image (the adaptive
  detection and three mapped ones per image) and a second calibration.
- The ring centres of the second pass carry no ellipses in the detection
  detail: the ellipses are fitted in the working frame.
- Measured on synthetic views with `k1 = −0.38` (outer radius about
  30–45 px in the image): the centre error falls from about 0.30 px RMS
  (−0.27 px towards the principal point) to about 0.09 px; the calibrated
  focal length moves from 1.75 px off to 0.6 px off. The real-data effect
  is in `docs/notes/ringgrid-bias.md`.
- The pass is one iteration: the second calibration's lens is not used for
  a third detection.

## Alternatives rejected

- **A camera seed instead of a first calibration** (a `seed` or a device
  spec): available only where one is given; the run's own first
  calibration is always there. A seeded run already starts the first pass
  from its seed.
- **Iterating to convergence**: the second pass removes most of the bias,
  and each further pass costs a full detection.
- **Correcting the centres with a model of the bias**: the bias depends on
  the marker's size, blur and position; detecting through the lens removes
  it at its source.
- **Smaller rings only** (target-design guidance): stays the advice for
  new targets, but does not help a capture already made.
- **A multi-scale mapped detection in `ringgrid`**: the right home for the
  scale handling above, not available in the `ringgrid` the workspace
  uses; the wrapper's priors and merge are replaced by it when it is.

# Ring-grid centres — proof pack

Family: coded and plain ring-grid targets (detector
`vision_calibration_detect::RinggridDetector`, wrapping the external
`ringgrid` crate), on the seeded Scheimpflug route and every planar
workflow. Diagnostic module `crates/vision-calibration-bench/src/ringgrid_bias.rs`.
Dev-facing. What the target itself adds (display offsets, cover, blur shift)
is in [display-targets.md](display-targets.md).

**Findings.** The projective ellipse-centre bias is removed inside the
detector; the pipeline applies no correction. The blur-gradient bias of
photometric centres is nearly a gauge of the calibration. The ring-grid
floor of edge-based centres on a tilted rig was per-detection localization
scatter under defocus blur. Weighting by the detector's centre covariance
ships opt-in. On strongly distorting lenses, ring centres found without a
camera model are pulled towards the principal point, more so for larger
rings; the opt-in second pass through the calibrated lens removes most of the
pull.

Real-data evidence is private captures, not published; it is given as
conclusions in words. The numbers are synthetic or rendered with a known
truth, or `ringgrid`'s own.

## Mechanism

A coded ring marker is two concentric circles (radii `r_in`, `r_out`) on
the board plane. Setting lens distortion aside, the board plane → pixel map
is one homography `H = K · H_tilt · [r1 r2 t]` (the Scheimpflug tilt acts on
normalized coordinates, ADR 0011). A circle with conic matrix `C` images to
`C' = H⁻ᵀ C H⁻¹`, whose centre
`−[[C'₀₀, C'₀₁],[C'₀₁, C'₁₁]]⁻¹ · [C'₀₂, C'₁₂]ᵀ` is not `H·centre` under a
non-affine `H`: the offset is the ellipse-centre bias. It vanishes for an
affine `H` and grows roughly as `(marker radius in px)² × |bottom row of H|`.
Lens distortion moves the inner and outer edges and the model's
reprojection of the centre alike to first order, so it cancels from the
residual; the remainder is second order in the distortion gradient across
the marker. That remainder is not negligible for a photometric centre on a
strongly distorting lens (§ Strong lens distortion).

## Closed-form magnitude

`ringgrid_bias.rs` holds the conic-centre math (`circle_conic`,
`project_conic`, `conic_center`, `predicted_center_bias`); `diagnose`
evaluates it per view and marker from an exported model and pose, with the
no-distortion homography. For small rings on a mildly foreshortened board the
predicted single-conic (outer-edge) bias is well below a pixel, but not
negligible against the reprojection error of a good calibration.

## Why the pipeline applies no correction

The detector's default `CircleRefinementMethod::ProjectiveCenter` fits the
inner and outer edge conics and recovers their common projected centre with
an intrinsics-free two-conic pencil (Wang et al. 2019), exact under a
homography: it cancels exactly the offset above, for perspective and
Scheimpflug tilt alike. A model-based re-correction would double-correct
or reproduce it (its only remainder is the second-order distortion term).
The conic-centre math ships as a tested diagnostic, not a pipeline stage.

**Evidence**: `diagnose` regresses the residual `r = observed − projected` on
the predicted bias `b`; naive ellipse centres would give a coefficient ≈ +1.
On private captures of a tilted rig the coefficient and the cosine between
`r` and `b` are near zero on every camera: the projective bias is absent from
the residual. The math is pinned by
`conic_center_matches_sampled_ellipse_fit`,
`bias_is_nonzero_and_equals_center_minus_projection` and
`affine_homography_has_no_bias`.

## What the floor was made of (edge-based centres)

Edge-based centres on a tilted rig left a higher reprojection error than
PuzzleBoard corners on the same rig, more than the projective bias (removed by
the detector) could explain. `calib-bench diagnose floor` (`floor.rs`,
`--features tier-b`) separates the parts: per view a quartic of the board
position fitted to each image coordinate, outliers rejected, scaled for the
degrees of freedom. It is calibration-free; a camera model is a smooth map and
cannot absorb what the quartic leaves.

On those private captures most of the error was per-detection scatter,
isotropic and uncorrelated between neighbours. Little of it repeated per board
point (the correlation between cameras must be taken in the board frame, as
`diagnose floor` does: [display-targets.md](display-targets.md)), and the
camera-fixed field was small. The detector's documentation reports ≈ 0.28 px
centre error at 3 px blur against ≈ 0.05 px sharp, which matched the scatter.
A lower floor needed a detector change: the photometric centre method that
followed lowers the per-camera error, and reaches the
calibration-free floor on untilted captures.

## Where the blur-gradient bias goes

A photometric centre under a blur gradient lands `b ≈ 1.24·σ·∇σ` (=
`0.62·∇(σ²)`) towards the sharper side (`ringgrid`'s own studies; σ the
fitted PSF width). **Derived**
([scheimpflug-literature.md](scheimpflug-literature.md), *Ring centres under
a blur gradient*): through the focus model `b` is to first order a view
translation, an `fy` scale and a `cy` shift, so the calibration absorbs it.

**Method**: a part of the study harness `scheimpflug_model_study` (archived
at the git tag `archive/studies-2026-12`,
`crates/vision-calibration-bench/examples/scheimpflug_model_study/`).
ringgrid called directly (photometric centres) for each marker's σ; ∇σ the
least-squares plane through the marker and its 8 nearest neighbours
(ringgrid's `attach_blur_gradient_bias` rule); three solves per camera with
identical seeds — raw, corrected (`obs − b`), sign-flipped (`obs + b`) —
each the seeded route then a tight polish (`k1, k2`, tilt, intrinsics and
every pose free); the response is the antisymmetric part.

**Result** on private captures of a tilted rig:

- **Nearly a gauge**, as derived: the camera and the poses take up almost all
  of `|b|²`, and correcting it does not change the residual (ringgrid's
  gradient-term on/off finding agrees). The response is linear, and a
  first-order regression of `b` on the Jacobian of every free parameter
  reproduces the absorbed share.
- **The `fy` scale holds quantitatively**: `fy/fx` moves by the predicted
  size with one sign on every camera.
- **The `cy` prediction does not hold as stated**: the shift has no common
  sign (it trades with poses, distortion and tilt).
- **The tilt moves by less than its σ**: for geometric calibration the
  correction is not worth an accept-path change. It matters where the
  aspect ratio does (CAL-TILT-PUPIL) and where the blur is an observation
  (CAL-TILT-FOCUS).

**Pinned** by `blur_gradient_bias_is_absorbed_with_an_aspect_ratio_signature`
(`crates/vision-calibration/tests/planar_intrinsics_scheimpflug.rs`): an
exact synthetic Scheimpflug scene with the derived field `b =
(k·κ²/fx)·π_xy·D` added (0.075 px RMS): 8e-5 of `|b|²` stays in the
residual (asserted < 2e-3); `Δ(fy/fx)` −4.26e-4 against the first-order
−4.17e-4 (asserted within 15 %); tilt −0.006° (asserted < 0.03°). Real data
leave more in the residual: the real per-marker bias also carries the
neighbourhood-plane scatter (hypothesis).

## The display candidate, checked

The raw `fy/fx` of the studied tilted cameras differs from square by more
than its σ allows. Is it the display's x/y scale? No: untilted cameras in front of
the same kind of display, and cameras in front of a precision print, are much
closer to square (private captures), so the display cannot carry the
difference. The rest belongs to the tilted devices: Steger's aspect family
under the `d = c` model (a pupil magnification `m_p`, whose value by the
aspect law conflicts with the one by the focus tilt's size, see
[tilt-from-focus.md](tilt-from-focus.md)), the blur-gradient bias above, or
non-square pixels. Caveat: the untilted device is another camera and lens, so
this bounds the display, not the tilted sensor.

## ringgrid 0.19: marker blur and centre-covariance weighting

ringgrid 0.19 reports, per photometric centre, the blur (σ, anisotropy),
the statistical centre covariance and the blur-gradient displacement `b`;
the library maps the blur to `Feature::blur` and, opt-in
(`detector.ringgrid.covariance`), weights each marker by
`center_error_cov() = Σ_stat + b bᵀ`. Correcting centres by `b` stays
rejected (above); `b` enters only as uncertainty.

**Method**: the study harness `ringgrid_weighting_study` (archived at the
git tag `archive/studies-2026-12`,
`crates/vision-calibration-bench/examples/ringgrid_weighting_study.rs`).
Arms: (a) ringgrid 0.16, (b) 0.19 unweighted, (c) 0.19 weighted (same
markers and positions as b); each fitted by the seeded Scheimpflug route
(Huber 1; for c the Huber scale is 1σ, and 3σ as a variant). Decision metric:
held-out, folds by image, each held-out view's pose solved on its *sharp*
markers only (camera held, unweighted), those markers scored on the set every
arm detected. a-vs-b mixes calibration and detector change, b-vs-c does not.
A second measure is the agreement of the intrinsics between two captures of
the same cameras with different targets.

**Result** on private captures:

- The new detector (b) adds markers on defocused captures and raises the
  fitted mean there, since the added markers are the blurred ones. On
  untilted captures the mean hardly moves.
- Weighting (c against b) lowers the held-out sharp error on every camera
  with a coded target and on most, not all, with a plain one. It reduces the
  disagreement between the two captures on every parameter.
- The weighted stated σ is smaller and about as honest against that
  disagreement. The unit-weight factor σ̂₀ of the weighted fit is above 1: the
  detector's covariance is short on real images, and the scatter between
  views dominates.
- The weighting reaches the rig and hand-eye solves. No ring-grid capture
  with a laser existed to measure the laser rig.

**Decision.** The weighting ships opt-in (default off, as for corners): it
improves held-out accuracy on the tilted coded captures but not on every
plain one, and the evidence is one rig family; with cover and blur shift on
it trades sharp against all-point accuracy
([display-targets.md](display-targets.md), § Tilted captures with
pixel-aligned targets). Reopen the default with a second tilted capture
family (UQ-RINGGRID-WEIGHT-DEFAULT).

**Pinned** by
`crates/vision-calibration-pipeline/tests/dataset_ringgrid_covariance.rs`:
a rendered ring-grid calibration whose manifest asks for the covariance
reports σ̂₀ (fails without the feature), ellipse centres with the
covariance fail before detection, and a heteroscedastic Monte-Carlo
(blur-dependent covariance, 500 runs, `#[ignore]`, in
`scripts/uncertainty_gates.py`): stated σ of fx, fy, cx, cy, k1, k2 within
10 % of the scatter, mean σ̂₀ within 3 % of 1, weighted RMSE below the
uniform one on every parameter (at 2000 runs: σ ratios 1.00–1.02, σ̂₀
0.993, weighted/uniform RMSE 0.56–0.83).

## Strong lens distortion: ring centres without a camera model

By default the library calls ringgrid without a pixel mapper
(`detect_adaptive`), so the fit models a marker through the board
homography and a per-marker affine correction. Neither can bend: under strong distortion the
ring's edges are curved across the marker, and the fitted centre is pulled
towards the principal point. (ringgrid's `local_map` rustdoc calls the map
"exact" without a mapper; that holds only without lens distortion. The
comment is in the external `ringgrid` crate, not here.)

*Measured* in a downstream simulation study on ideal analytic images (no
rendering artefacts) with a strongly distorting Brown–Conrady lens; reported
here, not re-run by a harness in this repository:

| ring outer radius in the image | centre error RMS px |
|---|---|
| ~40 px | 0.088 |
| ~26 px | 0.040 |
| ~18 px | ~0.024 |
| ~40 px, distortion set to zero | 0.004 |

- The error is image-radial, towards the principal point: mean −0.07 px,
  from −0.02 px near the principal point to −0.12 px at the image edge, and
  it grows with the ring's size.
- In a simulated eye-to-hand rig calibration it becomes ~0.25–0.33 mm of
  hand-eye translation error and +0.4–0.8 px of focal length, while the
  reprojection RMS stays at 0.018 px: the fit absorbs it. More views or a
  second sphere radius for the views reduce the noise-driven error, not this
  bias.
- A second detection pass through ringgrid's `detect_with_mapper` (in use,
  with the first calibration's distortion) brings the error to 0.021–0.027
  px when the mapper is the true camera.

**Current state.** Two answers ship: target-design guidance (rings of at
most 18–20 px outer radius in the image on such lenses; book, "Choosing a
Target" and the capture guide) and the opt-in run-level second pass
`detector.ringgrid.distortion_aware` (ADR 0038): calibrate, re-detect each
camera's images through its calibrated lens, calibrate again.

*Measured* in this repository (pinned by
`crates/vision-calibration-pipeline/tests/dataset_ringgrid_distortion.rs`):
views rendered from ringgrid's own target image through Brown–Conrady
`k1 = −0.38, k2 = 0.10` (`fx = 900`, 1280×960), Gaussian blur 1.5 px,
outer radius about 30–45 px in the image, photometric centres:

| detection | markers (one view) | centre error RMS px | radial mean px |
|---|---:|---:|---:|
| without a mapper | 59 | 0.31 | −0.29 |
| through the true lens | 61 | 0.10 | −0.08 |
| without a mapper, `k1 = k2 = 0` | 60 | 0.06 | +0.005 |

Ellipse centres behave alike (0.30–0.38 px → 0.07–0.24 px over six poses,
the radial part from about −0.25 to −0.03 px). Through the run on six such
views, the second pass moves `fx` from 1.75 px to 0.58 px off the truth and
`k1` from 1.8e-3 to 0.7e-3 off (`fx` 901.754 → 900.582, `k1` −0.38184 →
−0.38073 against 900 and −0.38). On a three-camera rig whose third camera
sees the board only in a corner of its image, that camera fails the
coverage check and keeps its plain detections, while the other two move
`fx` from 1.56 to 0.48 px and from 0.64 to 0.17 px off their truths.

Why the photometric centres keep a −0.08 px pull through the true lens
(read from ringgrid 0.19.3, `detector/photometric_refine.rs`): with a
mapper, ellipse fitting runs in the working frame, but the photometric fit
still runs in image pixels. Its `local_map` becomes a DLT homography fitted
to a 5 × 5 grid of board points at 0.65 of the outer radius, each sent
through `working_to_image`: the best projective map of the marker's
neighbourhood, which follows the distortion better than the board
homography with an affine correction but cannot bend with it. A
mapper-aware photometric model (each model sample through the mapper) is a
`ringgrid` change (backlog DETECT-RING-MAPPED-PHOTOMETRIC).

ringgrid's mapped detection runs at one marker-scale prior, seeded by a
single-scale pass, and finds fewer markers than the adaptive detection. The
wrapper therefore runs the mapped detection at the measured range and at
ringgrid's two-tier bracket around the median diameter and merges by board
position.

One prior serves two frames: the seeding pass detects in image pixels, the
fits run in the working frame, where undoing `k1 = −0.38` enlarges a marker
about 1.5× mid-field and 2.4× at a corner. Priors measured in the working
frame alone (each ellipse's axis end points through the mapper) seeded
fewer markers on the six synthetic views than image priors (per view
63/28/24/29/30/23 against 65/55/45/47/47/22), so the wrapper runs both,
plus the two-tier bracket, and merges. A merged marker must name a new
board position, lie more than half the base's median marker spacing from
every base marker in the image, and lie within 3 px of the base
homography's prediction in the working frame: a run anchored one lattice
step off, or a misdecoded marker, is dropped.

**On private captures** of a rig with strongly distorting lenses, one pass
against two (an earlier revision, not re-run since; captures without a
truth):

- The second pass moves every camera's centres outward, more on the larger
  rings: the sign and the trend of the predicted pull. It finds slightly more
  markers.
- On the features both passes keep, the reprojection RMS changes little and
  in both directions: no ground truth separates "less biased" from "fits
  worse" on these captures.
- On a lens without strong distortion the pass is neutral.
- Hence opt-in: the evidence shows the bias removed as predicted, not a
  calibration that is better by a measure the captures can check.

*Measured* cost of the current revision (four mapped detections, the
merge checks and the quality gate) on the six synthetic views above (one
camera, 1280×960, photometric centres, release build, no detection cache,
on a machine busy with other builds): the plain run took 13.6–16.8 s of
CPU time and 12–56 s of wall time, the distortion-aware run 50.1–56.0 s
of CPU time and 53–133 s of wall time: 3.3–3.7× the CPU time and
2.4–5.0× the wall time of the plain run measured beside it, "about 4×" in
the book and the manifest reference. With the plain detections cached by a plain run before, the
distortion-aware run took 2.5–3.1× the plain run's wall time: the
marker-measuring probe detects each image again (backlog
DETECT-RING-PROBE-CACHE).

### Ground-truth validation

Backlog DETECT-RING-DISTORTION-REAL. *Measured* with etendue's replay of
calibration scenes, truth known, with synthetic pixels. Two kinds of pixels
were measured: ideal analytic images first (§ Ideal analytic images, below),
then the replay's Blender renders (§ Rendered images). The rendered images
confirm the gain in the detections, the intrinsics and the hand-eye
translation, and **do not reproduce the ideal images' hand-eye rotation
result**.

#### Ideal analytic images

**Limits.**

- The Blender renders of the replay were no longer available. The images are
  **ideal analytic images** of the replay scenes: exact supersampled ring
  coverage through the true camera model, Gaussian blur σ 0.6 px, no
  noise.
- This proxy was shown earlier to match the Blender render's detector bias
  on the large rings (0.0877 against 0.0864 px RMS, radial −0.073 against
  −0.071 px).
- Measured on the branch head before the stricter merge preconditions
  (base homography, four placed markers, mapped centre), the merge order
  and the fold scan; not re-measured since.
- This is not a real-capture result. The gate verdict on rendered images
  is still open.

Three arms:

- (a) the released 1.1.0;
- (b) this branch with the key off;
- (c) the key on.

(a) and (b) agree, so the detector-stack update contributes nothing; the gain
is the option's. Each table is (b) → (c), errors against the truth. No camera
fell back in any case.

**Untilted rig** (eye-to-hand, Brown–Conrady), a target with large and one
with small rings:

| quantity | large rings | small rings |
|---|---|---|
| detections vs truth, RMS px | 0.084–0.090 → 0.021–0.023 | 0.038–0.041 → 0.0097–0.0105 |
| radial mean px | −0.068…−0.077 → −0.018…−0.020 | −0.032…−0.035 → −0.008…−0.009 |
| tangential RMS px | 0.023–0.030 → 0.0023–0.0024 | — |
| reprojection RMS px | 0.0112 → 0.0033 | 0.0058 → 0.0034 |
| fx/fy, worst px | 0.896 → 0.172 | 0.367 → 0.078 |
| cx/cy, worst px | 0.266 → 0.040 | 0.119 → 0.024 |
| k1/k2, worst | 2.49e-3 → 5.3e-4 | 9.3e-4 → 2.9e-4 |
| camera in rig | 0.023°, 0.077 mm → 0.004°, 0.020 mm | 0.009°, 0.043 mm → 0.002°, 0.012 mm |
| hand-eye | 0.270 mm, 0.0106° → 0.064 mm, 0.0012° | 0.122 mm, 0.0031° → 0.035 mm, 0.0009° |
| target pose | 0.0016°, 0.015 mm → 0.0002°, 0.002 mm | — |

**Tilted rig** (eye-in-hand, Scheimpflug sensors), the first exercise of the
tilted-sensor lens map beyond its unit tests. Both arms run without
`target.blur_shift`, which the library rightly refuses on images whose blur
does not vary.

| quantity | off → on |
|---|---|
| detections vs truth, RMS px | 0.057–0.060 → 0.012–0.013 |
| radial mean px | −0.046…−0.048 → ≈ −0.010 |
| reprojection RMS px | 0.0071 → 0.0036 |
| fx/fy, worst px | 0.436 → 0.061 |
| cx/cy, worst px | 0.150 → 0.042 |
| tilt, worst | 0.0039° → 0.0020° |
| hand-eye | 0.075 mm, 0.0069° → 0.016 mm, 0.0017° |

- **Every calibrated quantity moves towards the truth** on all three cases.
- **What remains** is a radial pull of about −0.019 px on the large rings
  and −0.009 px on the small ones, against −0.08 px on the still larger
  rings of the synthetic views above. That is consistent with a pull growing
  roughly as the square of the ring radius, and with ringgrid's photometric
  local map as its source (DETECT-RING-MAPPED-PHOTOMETRIC); it is not shown
  to be that.
- **Cost**: the run took several times the wall time of the plain run on a
  loaded machine. Both passes detect a run's images one after another (the
  dataset runner's converters loop over the images, and `ringgrid` has no
  internal parallelism). The second pass is not less parallel than the
  first; it makes five detections per image (the plain probe and four
  through the lens) where the first makes one.

#### Rendered images

*Measured* downstream, on etendue's Blender-rendered replays: 256 samples
per pixel, rendered pixels with ground truth. Three runs, each option off →
on, errors against the truth: an untilted eye-to-hand rig with large and with
small rings (two runs), and a tilted eye-in-hand rig.

| quantity | untilted, large rings | untilted, small rings | tilted |
|---|---|---|---|
| detections vs truth, RMS px | 0.082–0.089 → 0.026–0.027 | 0.042–0.046 → 0.021–0.022 | 0.059–0.063 → 0.021–0.022 |
| radial mean px | −0.07 → −0.019 | −0.033 → −0.009 | −0.047 → −0.011 |
| fx/fy, worst px | 0.82 → 0.20 | 0.42 → 0.16 | 0.46 → 0.08 |
| hand-eye translation | 0.292 → 0.123 mm | 0.059 → 0.020 mm | 0.067 → 0.014 mm |
| hand-eye rotation | 0.0077° → 0.0167° | 0.0181° → 0.0149° | 0.0039° → 0.0066° |

- **The detections, the intrinsics and the hand-eye translation** move
  towards the truth in all three runs, as on the ideal images. The
  rendered detections keep a floor of about 0.02 px against the truth that
  the ideal images (0.010–0.023 px) did not have.
- **The hand-eye rotation is worse with the option on two of the three
  runs.** Its error follows the *reference* camera's principal-point
  error: a principal point off by δc tilts that camera's rays by about
  δc / f, and the hand-eye rotation is solved through the reference
  camera. The rotation error after subtracting the reference camera's
  principal-point error divided by its focal length (δc / f, as an angle)
  is 0.0015–0.0031° in all six runs, unchanged by the option. With
  every principal point held at the truth and the option on, the large
  rings give 0.0004° and 0.039 mm, against 0.0033° and 0.268 mm with it
  off.
- **So the option removes most of the ring-centre pull** and improves the
  intrinsics and the hand-eye translation; **it does not by itself improve
  a hand-eye rotation limited by a poorly determined principal point**,
  which with few views the pull's removal can move either way.
- **Run time**, measured downstream: 3.7–5.4× the plain run.

## Open questions

- The tilted cameras' `fy/fx` excess (above): the sensor's pixel pitch and
  aspect from its datasheet, and the `fy/fx` of a printed target on the
  same rig, decide between the pupil magnification and non-square pixels.
- *Hypothesis.* The weighted gain comes from down-weighting markers whose
  `b` is large; a run with `Σ_stat` alone against `Σ_stat + b bᵀ` decides
  it.
- *Hypothesis.* σ̂₀ > 1 is the per-image σ offset and the unmodelled
  print/display error of the target, not a mis-scaled detector
  covariance; the same weighting on a precision-print capture with a
  tilted camera decides it.
- Whether the stated centre σ can be made honest per blur bin (it is short
  on sharp markers, [display-targets.md](display-targets.md)).
- ringgrid's `local_map` rustdoc calls the map "exact" without a mapper;
  that holds only without lens distortion, and its `DetectedMarker` /
  `PixelMapper` docs imply photometric centres are fitted in the working
  frame (doc fixes in the external crate; backlog DETECT-RING-LOCALMAP-DOC).
- A multi-scale mapped detection in ringgrid would replace the wrapper's
  priors and merge (§ Strong lens distortion).

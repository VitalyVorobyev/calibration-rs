# Display and ring-grid targets — what the target adds to the error

A target shown on a display has a pixel grid, a transparent front layer and
a stack that may not be flat; a ring-grid target's centres depend on the
markers' blur. This note holds what each adds to the reprojection error,
the target-side terms that remove it — per-point offsets, the cover (ADR
0036), the blur shift (ADR 0037) — and the current accuracy on the
accepted captures. The camera side (tilt, residual model, field origin) is
[scheimpflug.md](scheimpflug.md); the ring-grid detector's own proof pack is
[ringgrid-bias.md](ringgrid-bias.md). Dev-facing; private datasets by
registry id, aggregate numbers only. **Measured** marks a number a harness
or test produced, **hypothesis** what is not tested.

## Captures

**Accepted**: tilted six-camera captures with targets drawn on whole display
pixels (`tilted_coded_*`, a coded hex ring grid; `tilted_plain_*`, a plain
rect ring grid; the same cameras at identical robot poses; rig entries
`tilted_coded_he_eih`, `tilted_plain_he_eih`), untilted three-camera display
captures (`rtv3s_rg_small_*`, `rtv3s_rg_large_*`, `rtv3s_pb_a_*`) and a
machined ring-grid plate (`ipgs_*`, `ipgs_rig`).

**Superseded**: `scheimpflug_rig_ringgrid_cam0..5` (coded ring grid) and
`scheimpflug_rig_ref_cam0..5` (PuzzleBoard), the same six tilted cameras
and the same e-ink display, with targets not aligned to the display's pixel
grid; the ring-grid one was declared at the wrong metric scale (its true
pitch is 0.57 of the declared one, measured against the robot's
translations and the plane of sharp focus). **Their pixel results stand;
their millimetre and micrometre results do not**, and their fit baselines
are removed. Results on them are labelled below.

## Tilted captures with pixel-aligned targets

Held-out RMS in px, 5 folds by view; *sharp* is blur σ < 1.5 px; *best,
sharp* the sharp markers under the row's best model. Every row measured by
two separately written implementations (the study harnesses below and the
library).

| stage | capture | no term | cover 1.5 mm | blur shift | both | best, sharp |
|---|---|---|---|---|---|---|
| per camera | coded | 0.165 | – | 0.143 | – | 0.113 |
| per camera | plain | 0.143 | – | 0.108 | – | 0.083 |
| rig | coded | 0.249 | 0.186 | 0.242 | 0.174 | 0.134 |
| rig | plain | 0.198 | 0.154 | 0.176 | 0.123 | 0.096 |

- **The display has a transparent front layer of about 1.5 mm**; a rig's
  shared poses see it, one camera's poses absorb it (§ Target cover).
- **Feature centres shift in proportion to their blur**, along the image
  axis of the tilt, by −0.08 to −0.34 px per px of blur σ; one camera unit
  has no shift on either target. Left out, it biases tilt and principal
  point by up to 4 σ (§ Blur shift). It is a nuisance of camera and target,
  not a camera property, and not specific to tilted sensors.
- **The detector cannot remove the shift yet** (measured). The marker
  images carry an odd blur component that flips sign across the line of
  best focus; a skew term in the edge model halves the calibration's blur
  slope but does not cancel it and worsens coded centres. The
  illumination-ramp × blur coupling is 4–18 % of the shift.
- **The focus-derived tilt is a diagnostic, not a prior**
  ([tilt-from-focus.md](tilt-from-focus.md)).
- **Weighting by the centre covariance is not a default** (measured). With
  cover and blur shift on, it lowers the sharp-marker RMS by 5–23 % and
  raises the all-point RMS by 8–16 %, and moves the tilt by up to 5.6 σ;
  the stated centre σ is short by ×1.4–3.0, most on sharp markers, so the
  weights trust sharp centres about twice too much in variance. Without
  cover and blur shift: [ringgrid-bias.md](ringgrid-bias.md), *ringgrid
  0.19*.
- **Photometric fit residuals on real images are half structured**
  (measured): sensor noise is white, the rest a slowly varying intensity
  mismatch that is not a common profile (3.9 % of variance). The centre
  covariance that accounts for correlated residuals is right when pooled
  (scatter/stated 1.16) but 3× short on sharp markers and about right on
  blurred ones.

## Untilted devices

Mean reprojection error in px (`calib-bench run`, `diagnose floor`,
leave-one-view-out fits), default distortion (`k1 k2 p1 p2`), photometric
ring centres:

| capture | floor (RMS) | intrinsics | rig | hand-eye, rigid robot poses |
|---|---|---|---|---|
| three cameras, PuzzleBoard on whole display pixels | 0.067 | 0.056 | 0.067 | 0.25 |
| three cameras, anti-aliased coded ring grid on the display | 0.030–0.037 | 0.030–0.036 | 0.049–0.054 | 0.34–0.38 |
| two cameras, precision plain ring plate (62 px/mm) | 0.015 | 0.034 | 0.060 | 3.9 |

- **Intrinsics and the rig stage are below 0.1 px on every capture**; the
  held-out error is within 10 % of the fitted one and the calibrated
  residual sits at the calibration-free floor. On the plate that is under
  a micrometre on the target, so neither the pipeline nor the photometric
  centres carry a floor of their own; ellipse centres do (0.16–0.30 px on
  the same images).
- **A target's quality is a length, not a pixel count.** The floor is about
  24 µm on the aliased PuzzleBoard, 18 µm on the whole-pixel one and 8 µm
  on the anti-aliased ring grid; the whole-pixel rendering removes the
  repeatable per-corner offset (16 µm → 4 µm).
- **The tangential terms are real on these lenses** (`p1`, `p2` up to
  2.7e-3, repeating across captures); holding them costs 0.03–0.05 px at
  the rig stage.
- **Hand-eye against the robot poses as given is limited by the robot.**
  Two views commanded to the same pose differ by 0.11 mm on the plate; the
  per-pose discrepancy is about 0.1 mm and 0.1° on both devices and repeats
  within a day; rounding of the pose file explains at most 0.27 px of 4.4.
  The stage scales with magnification (0.3 px at 3.7 px/mm, 4 px at 62
  px/mm): its unit is millimetres at the tool. With per-view robot
  corrections it reproduces the rig number and validates nothing.
- **Rotations about one point leave the target's scale unobservable** (a
  free scale fits 1.11 at no cost): captures need translations and more
  than one rotation centre.

So on untilted optics the detector and pipeline reach the floor; what
remains on the tilted rigs belongs to the tilted optics and their focus
gradient.

## Superseded captures: the pixel results

Photometric against edge-based ring centres on `scheimpflug_rig_ringgrid`
(the private example `scheimpflug_rig_ringgrid_rig`, once per centre
method; pooled RMS px): per-camera intrinsics 0.637 → 0.142, rig stage
0.804 → 0.258, hand-eye stage 0.769 → 0.230, leave-one-camera-out
reprojection 0.877 → 0.268. The opt-in photometric method removes a blur-
and code-dependent bias of edge-based centres, for every target kind of the
detector ([ringgrid-bias.md](ringgrid-bias.md)). Why the rigid rig reaches
0.258 where each camera alone reaches 0.142 was not investigated.

### The display residual and per-point offsets (`scheimpflug_rig_ref`)

PuzzleBoard on the e-ink display, six tilted cameras in a ring, 18 575
corners on 623 board points; the ray meets the board at 11° / 23° / 38°
(10th / median / 90th percentile); neighbouring cameras' median in-plane
view azimuths differ by about 60°, so a board-fixed displacement reaches
each camera along a different image direction. Floor 0.213 px RMS,
calibrated 0.309; a per-corner offset repeating across views and cameras
carries 38 % of the smooth-fit variance.

Method: the study harness `scheimpflug_model_study` (archived at the git tag
`archive/studies-2026-12`,
`crates/vision-calibration-bench/examples/scheimpflug_model_study/`),
`--parts target` (`target.rs`, `target_study.rs`). One joint fit over the
six cameras (own intrinsics, tilt and pose per view, no rig constraint)
with shared target terms; four folds by capture, every target term fitted
on training captures only. Terms: in-plane offsets per point or separable
(`dx` per column, `dy` per row; gauge a planar similarity); shape `w(x,
y)` (H1); a cover layer, `n = 1.5` (H2); a generic view-angle shift
`a₃·tan²θ` (H4-like); an image field per camera (H3), evaluated at the
projection.

| model (held-out captures, all corners) | held-out RMS / mean / median | per-camera mean |
|---|---|---|
| baseline (route) | 0.315 / 0.268 / 0.238 | 0.230–0.311 |
| + offsets per point | 0.269 / 0.228 / 0.202 | 0.205–0.254 |
| + offsets separable | 0.284 / 0.241 / 0.214 | 0.210–0.270 |
| + shape degree 2 / degree 4 (H1) | 0.314 / 0.313 | 0.227–0.309 |
| + shape 4 per camera | 0.294 / 0.249 / 0.220 | 0.219–0.295 |
| + cover (H2); + angle shift `a₃`; + shape 4 + cover | 0.313–0.315 | 0.227–0.311 |
| + field 4 (H3), camera free | 0.270 / 0.229 / 0.200 | 0.194–0.273 |
| + field 4, camera held | 0.280 / 0.237 / 0.208 | 0.205–0.279 |
| + offsets + field 4 | **0.221 / 0.184 / 0.159** | 0.170–0.196 |
| + offsets + field 4, camera held | 0.240 / 0.201 / 0.174 | 0.179–0.218 |

- **The target term that matters is in-plane.** Per-point offsets lower
  every camera's held-out error and take the repeatable per-point part of
  the held-out residual to zero. They are a property of the board: in the
  board frame the six cameras' per-point mean residuals correlate +0.21 on
  held-out captures (+0.24 in `diagnose floor`), positive on 14 of 15
  pairs, and −0.06 with the offsets fitted. In image pixels the same
  correlation is −0.05 (cameras that see the board turned see one offset
  along different directions); `diagnose floor` now takes it in the board
  frame. The offsets are about half a smooth in-plane deformation (the
  display's mapping of the pattern) and half the pixel-grid rounding; the
  separable form, 50 parameters instead of 1200, recovers about two thirds
  of the gain. Whole-pixel rendering removes most of the rounding part
  (§ Untilted devices).
- **H1, the board's shape: present, irrelevant.** A shared shape converges
  to the same shape in every fold and lowers the held-out residual by
  0.002 px; a per-camera shape lowers it more only by growing to
  disagreeing values: it soaks up camera error.
- **H2, a cover with per-camera poses: not detectable.** Neither the cover
  nor `a₃` changes the held-out residual by more than 0.0003 px, and both
  change sign once the camera model can move. A camera's own pose absorbs
  a cover almost entirely; with shared rig poses it is observable (§ Target
  cover).
- **H4, a view-angle detector bias: not seen** in the form any view-angle
  shift takes after the pose; pixel locking (residual against sub-pixel
  phase) 0.002 px in `u`, 0.005 in `v`.
- **H3, the camera field, is as large as the target term**, and the two
  add. A field shared by the six cameras was measured only in the
  observation-evaluated form, which is not a camera model
  ([scheimpflug.md](scheimpflug.md)), so whether it belongs to the lens type
  or the unit is open.

**The floor.** With offsets and a field, every camera's held-out mean is
0.170–0.196 px against the 0.213 px smooth-fit floor. The rest (structure
measured with the observation-evaluated field, so its per-view part is
understated): a per-view smooth part that does not repeat over views and is
not board flex (the same capture's per-view fields correlate between
cameras no more than different captures': −0.06 against −0.06), weakly
tied to view depth (+0.49 at degree 4, not consistent at degree 2); and
per-detection scatter that is not white (neighbouring corners correlate
+0.15 / +0.19 after the per-view quartic; held-out larger in `v` than `u`).
A display pixel is 0.5–0.75 camera pixel at this scale, so each view
samples the display at a different phase: an aliasing pattern fits that
(hypothesis). No camera term reaches 0.1 px with this target and detector;
a cleaner target signal comes first, which the pixel-aligned captures are.

## Target cover

Design: [ADR 0036](../adrs/0036-target-cover-refraction.md). Code:
`core::types::target_cover` (the exit point),
`optim::factors::reprojection_model::reproj_covered_residual`,
`optim::params::cover`, the rig and hand-eye stages in
`pipeline::rig_family`. Tests: `optim/tests/target_cover.rs`,
`pipeline/tests/target_cover.rs`, the core unit tests. Real data: the study
harness `target_cover_study` (archived at the git tag
`archive/studies-2026-12`,
`crates/vision-calibration-bench/examples/target_cover_study.rs`).

**Model.** Pattern on `z = 0`, cover of thickness `t` and index `n` on the
camera's side. For a pattern point `P` and camera centre `C`, `d = C − P`,
`h = |d_z|`, `D² = d_x² + d_y²`, the exit point is
`Q = P + (tμd_x, tμd_y, ±t)` where `μ` solves

```text
G(μ) = n·μ·√((h − t)² + D²(1 − tμ)²) − (1 − tμ)·√(1 + D²μ²) = 0,
```

from `μ₀ = 1/√(n²h² + (n² − 1)D²)` by four Newton steps. Only `D²` enters
(smooth at normal incidence); a negative `t` continues it analytically; `C`
comes from the current pose chain, never the observed pixel. Measured (core
unit tests): agrees with bisection to < 1e-15 m over `t` 1–5 mm, `n`
1.33–2.0, `h` 0.05–1 m, incidence 0–80°; `t = 0` and `n = 1` are the
identity; paraxial rise `t(1 − 1/n)`; dual-number derivative matches
finite differences.

**Observability** (measured):
- Plane offset along the normal and global scale are exact gauges
  (`plane_offset_and_global_scale_are_gauges`: cost unchanged to 1e-6, `t`
  unchanged / scaled by 1.25).
- The index is not identifiable in practice
  (`refractive_index_is_not_identifiable`: fits at `n` 1.33 and 2.0 of data
  made at 1.5 are within 0.00013 px; `t` moves +1.3 % and +15.6 %), so `n`
  is given (default 1.5).
- One camera does not observe `t`: each view's pose absorbs the normal
  rise exactly and the rest nearly (single-camera held-out change ≤ 0.0015
  px, the study harness `rig_consistency`, archived at the git tag
  `archive/studies-2026-12`,
  `crates/vision-calibration-bench/examples/rig_consistency/`). Estimation
  with one camera per view is refused
  (`single_camera_estimation_is_rejected`, `validate_target_input`).

**Synthetic** (measured; four cameras in a ring 35° off the board normal at
0.2 m, f = 1150 px, 21 × 16 board of 6 mm pitch, 12 views, 0.1 px):

| test | result |
|---|---|
| recovery, `t` = 1.5 mm, both backends | 1.4959 ± 0.0093 mm; backends agree to 1e-8 m |
| extrinsics, rotation error | 0.46 mrad with the term, 2.40 mrad without |
| no gain, plain data | `t̂` = −0.0099 ± 0.0095 mm; extrinsics move < 1e-4; held-out 0.1006 px with and without |
| given cover, noiseless | mean error < 1e-6 px; thickness listed fixed |
| hand-eye (eye-in-hand, exact robot) | 1.5001 ± 0.0072 mm |
| Monte-Carlo σ(t), 200 trials | scatter 0.0097 mm vs stated 0.0093 mm (1.04); mean 1.4991 mm |
| pipeline from scratch (3 cameras) | rig extrinsics 1.4906 ± 0.0073, rig hand-eye 1.4909 ± 0.0066 mm |

**Real data** (measured, rig stages only, regenerated registry with
display pixel 0.169 mm; held-out 5 folds by view, a held-out view with ≥ 2
cameras gets one rig pose with cameras, extrinsics and cover held):

| capture | cover | fitted RMS px | held-out RMS px | `t` mm |
|---|---|---|---|---|
| `tilted_coded_he_eih` (6 cams, 20 views) | none / given 1.5 / estimated | 0.2387 / 0.1826 / 0.1826 | 0.2490 / 0.1858 / 0.1858 | 1.505 ± 0.027 (folds 1.495–1.524) |
| `tilted_plain_he_eih` (6 cams, 19 views) | none / given / estimated | 0.1854 / 0.1517 / 0.1516 | 0.1980 / 0.1544 / 0.1544 | 1.601 ± 0.039 (folds 1.567–1.645) |
| `rtv3s_rg_small_pfree` (3 cams, 8 views) | none / given / estimated | 0.0604 / 0.0523 / 0.0522 | 0.0706 / 0.0592 / 0.0593 | 1.61 ± 0.18 (folds 1.49–1.69) |
| `rtv3s_rg_large_pfree` (3 cams, 8 views) | none / given / estimated | 0.0638 / 0.0551 / 0.0549 | 0.0741 / 0.0616 / 0.0613 | 1.74 ± 0.18 (folds 1.68–1.81) |
| `rtv3s_pb_a_pfree` (3 cams, 8 views) | none / given / estimated | 0.0803 / 0.0747 / 0.0747 | 0.0870 / 0.0788 / 0.0789 | 1.49 ± 0.16 (folds 1.40–1.55) |
| `rtv3s_rg_small16_pfree` (3 cams, 16 views) | none / given / estimated | 0.0578 / 0.0505 / 0.0504 | 0.0600 / 0.0519 / 0.0519 | 1.62 ± 0.12 (folds 1.53–1.64) |

The three-camera rows free `p1, p2`. The entries without `_pfree` hold
them, and these lenses have real tangential terms (§ Untilted devices).
Holding them doubles the per-camera held-out error (0.083–0.12 px against
0.035–0.067) and biases `t` low by 0.11–0.18 mm on every capture. The
earlier rows were taken that way (`rtv3s_rg_small` 1.50 ± 0.30,
`rtv3s_rg_large` 1.60 ± 0.27, `rtv3s_pb_a` 1.34 ± 0.31). The cover's own
component, √(none² − given²), is the same within 10 % either way.

Every display capture gains held-out: −25 % and −22 % on the six-camera
captures, −9 … −17 % on the three-camera ones. Modelling the cover moves
the extrinsics (estimated against none):

| capture | rotation max / median mrad | translation max / median mm |
|---|---|---|
| coded | 2.03 / 1.38 | 0.131 / 0.073 |
| plain | 2.69 / 1.84 | 0.106 / 0.058 |
| three-camera, `p1, p2` free | 1.6–1.9 / 1.0–1.2 | 0.06–0.18 / 0.05–0.11 |

It also moves the focal lengths by up to 1.7–1.8 px (0.6 px).
**Agreement**: the two six-camera estimates differ by 0.096 mm, 2.0
combined stated σ; the delete-a-fold jackknife (g = 5) gives σ 0.020 mm
(coded, stated 0.027) and 0.060 mm (plain, stated 0.039), against which the
difference is 1.5σ. So one cover of about 1.5–1.6 mm, and the plain
capture's stated σ probably short by about 1.5× (hypothesis; a
delete-one-view jackknife or a third capture decides it). The given 1.5 mm
and the estimate fit equally well (fitted and held-out equal to 0.0001 px).

**Second device** (measured by the study harness, the library's `vcal run`
with `target_cover` estimated agrees within 0.005 mm on two captures; harness
on the local branch `study/cover-falsify`). The three-camera captures are an
untilted device on the same display, with sharp images.

- **The cover is a property of the display, not of the tilted rig.** Four
  captures give `t` 1.49–1.74 mm, each 7–11σ from zero counting a 0.035 mm
  model floor, pooled 1.61 ± 0.09 mm (χ² 0.8 on 3 dof). Ellipse centres give
  1.57–1.68 mm and PuzzleBoard corners 1.49 mm, within 1σ of the
  photometric ones. Replicas without a cover predict a held-out loss of
  +0.003…+0.014 px from imposing 1.5 mm; every capture gains instead.
- **Whether the cover limits the rig depends on the geometry.** It explains
  0.75–0.84 of the rig gap, (none² − given²)/(none² − per camera²), on the
  six-camera captures (blur shift on), and 0.34–0.45 on the three-camera
  ones. The spread of incidence over the cameras is similar (median 16°
  against 12–18°). But the incidence is lower (median 18–19° against
  23–25°), so the displacement beyond the paraxial plane offset is about
  half, and the scale is 3.9 against 6.6 px/mm. The cover's signal per
  point is 2.6–4.4× smaller, as is its observed component.
- **A second rig-only term remains** on both devices after the cover:
  0.038–0.046 px on the three-camera captures and 0.058–0.098 px on the
  six-camera ones. On the three-camera captures it is concentrated in views
  tilted toward +x/+y (0.77–0.78 of its energy on two capture days), where
  the cover's own spread is smallest. A target-fixed field common to the
  cameras explains 8–19 % of it, cross-validated. An image-fixed field per
  camera explains nothing once `p1, p2` are free. Hypothesis: a target-side
  error that depends on the tilt direction and that per-camera poses absorb
  (display flatness, or a stack one layer does not describe). The reader
  rotated 180° in-plane at the same poses decides target side against
  camera or robot side.

**Through the library route** (measured 2026-12-11 on the `RigHandeyeProblem`
steps as `calib-bench run` takes them; no cover, stated 1.5 mm, and estimated
from 0; held-out by 5 folds over views, one rig pose solved per held-out view
with everything else held; tiny-solver and factrs agree to 1e-10 px on the rig
stage). The rig-stage numbers above reproduce to the last digit:

| capture | held-out rig RMS px, none / stated / estimated | gain, stated | `t` mm, estimated |
|---|---|---|---|
| `tilted_coded_he_eih` | 0.2421 / 0.1737 / 0.1737 | −28 % | 1.534 ± 0.027 |
| `tilted_plain_he_eih` | 0.1761 / 0.1231 / 0.1229 | −30 % | 1.636 ± 0.036 |
| `tilted_coded_ell_he_eih` | 0.6067 / 0.5700 / 0.5675 | −6 % | 2.05 ± 0.06 |
| `tilted_plain_ell_he_eih` | 0.6464 / 0.6316 / 0.6316 | −2 % | 1.60 |
| `rtv3s_rg_small_pfree` | 0.0706 / 0.0592 / 0.0593 | −16 % | 1.61 ± 0.16 |
| `rtv3s_rg_large_pfree` | 0.0741 / 0.0616 / 0.0613 | −17 % | 1.74 ± 0.16 |
| `rtv3s_pb_a_pfree` | 0.0870 / 0.0788 / 0.0789 | −9 % | 1.49 ± 0.14 |
| `rtv3s_rg_small16_pfree` | 0.0600 / 0.0519 / 0.0519 | −13 % | 1.62 ± 0.10 |

The σ come from the hand-eye export, with the robot poses refined.

- Every camera of every capture improves, fitted and held-out (45 of 45);
  the three-camera ellipse-centre captures gain 4–9 %. The three-camera
  captures pool to 1.609 ± 0.066 mm (χ² 1.5 on 3 dof).
- **Replicas with no cover:** imposing 1.5 mm worsens the held-out RMS in
  120 of 120 draws (+0.005…+0.014 px on the three-camera captures, +0.043…+0.076 px
  on the six-camera ones; Gaussian and wild-by-view noise), with `t̂`
  within ±0.08 mm of zero. Every capture gains instead, by about what the
  1.5 mm replicas predict. A stated thickness adds no parameter, so the gain
  is a cover in the data, not freedom of the model.
- **Hand-eye with rigid robot poses** (three-camera `_pfree_rigid`): a
  stated cover lowers the fitted hand-eye RMS by 0.006–0.008 px, and the
  held-out error of views predicted from the robot pose alone by
  0.010–0.014 px. An *estimated* thickness there comes out at 2.1–3.5 mm
  (folds 1.2–4.2 mm, several times its stated σ), and it predicts held-out
  views worse than the stated value: it takes up robot error. State the
  thickness for hand-eye work, and estimate it only at the rig stage. When
  the robot poses are refined, the per-view corrections absorb the cover,
  and the hand-eye stage repeats the rig stage.
- **Ellipse centres** on `tilted_coded_ell_he_eih` give 2.05 ± 0.06 mm,
  against 1.57–1.68 mm with ellipse centres elsewhere. Hypothesis: the
  ellipse centre's perspective bias grows with the viewing angle and enters
  the thickness. An image-level replica (ellipses rendered with no cover)
  would decide it.
- The six-camera hand-eye stage does not close on these captures with rigid
  robot poses, with or without a cover (CAL-TILTED-HANDEYE-CLOSE), so the
  cover's effect on that hand-eye is not measured.

**The tilted captures are eye-in-hand.** The rig rides on the robot and the
display is static; the capture's own acquisition record says so
(`eye_in_hand_static_target`). The registry also carried the same captures
as eye-to-hand (`tilted_*_he_eth`, `_rigid`); those entries were the wrong
mode and are removed. Measured in a downstream study on the same captures
(reported here, not re-run in this repository):
- A linear hand-eye on the rig-stage target poses leaves 61–64 mm of
  translation residual as eye-to-hand, about 2.6 mm as eye-in-hand.
- The eye-to-hand run of `tilted_plain` reached its reprojection only
  through robot-pose corrections of 16° / 43 mm RMS; `tilted_coded`
  diverged (about 1e21 px).
- Even as eye-in-hand, the recorded robot poses and the images disagree
  systematically by about 0.3° and 2 mm: commanded 20° tilts are observed
  as 19.3–19.6°, and pure lifts rotate the target by 0.14–0.23°. That is
  why the rigid fits do not close (CAL-TILTED-HANDEYE-CLOSE).
- The bench agrees (measured 2026-12-12, `calib-bench run`): with refined
  robot poses, `tilted_coded_he_eih` and `tilted_plain_he_eih` correct
  each view by a mean 0.27° / 1.94 mm and 0.32° / 1.87 mm (the worst view
  at 3.0–3.3× the robot prior), and `tilted_plain_he_eih_rigid` ends at
  14.8 px hand-eye RMS.

**Negative control: the machined plate, no cover** (measured):

| capture | cover | fitted RMS px | held-out RMS px | `t` mm |
|---|---|---|---|---|
| `ipgs_rig` (photometric) | none / given 1.5 / estimated | 0.0770 / 1.2421 / 0.0715 | 0.0862 / 1.5074 / 0.0784 | −0.036 ± 0.003 (folds −0.037 to −0.033) |
| `ipgs_ell_rig` (ellipse centres) | none / given 1.5 / estimated | 0.4495 / 1.2678 / 0.4488 | 0.4533 / 1.5082 / 0.4522 | −0.034 ± 0.010 (folds −0.040 to −0.026) |

- A cover that is not there is refused by the data (held-out 3–17× worse,
  the extrinsic rotation pulled by 15–52 mrad): the term is observable on a
  real two-camera rig.
- **The estimate on an uncovered plate is not zero**: −0.035 mm, 11σ
  (photometric) and 3σ (ellipse), the same with both centre methods (so not
  the ellipse-centre perspective bias), stable over folds; it lowers the
  held-out RMS by 9 % and moves `fx` by 4.4 px. The plate has an
  angle-dependent error that the thickness takes up. Consequences: an
  estimated thickness carries a model error the stated σ does not include
  (about 0.035 mm here, the size of the display captures' stated σ); an
  estimate is not a test for whether a cover exists; a cover is declared
  only for a target that has one.

**Laser** (ADR 0036 § Laser stages): where the line scatters is declared
on the cover (`laser_scatter`, no default). On the top (`cover_top`) the
laser points lie on the plane `z = ±t` of the target frame, unrefracted; on
the pattern (`pattern`) see § Laser on the pattern below. Code: `TargetCover::top_surface_in_view`,
`optim::factors::laserline` (`laser_surface_pose`, `on_cover`), the three
laser problems. Tests: `pipeline/tests/laser_target_cover.rs`, the backend
parity test over every camera model, `optim/tests/rig_laserline_consider.rs`
(the upstream thickness's share of the planes' covariance against finite
differences: error 3.4e-7 of its scale). Synthetic (measured; three cameras
on a 35° ring at 0.2 m, f = 1150 px, a laser plane per camera, 12 views,
eye-in-hand with exact robot poses, 0.1 px on corners and laser pixels; the
joint tests keep every other board row and column, 11 × 8 corners, the
single-camera test the full 21 × 16):

| test | result |
|---|---|
| joint, `t` = 1.5 mm estimated from 0, both backends | 1.4872 ± 0.0125 mm on each; backends agree to < 1e-3 σ; `fx` and extrinsic rotations within 1.74 σ |
| joint planes, mean offset at the stripe, with the term | 80, −114, −37 µm (σ there 69, 80, 57 µm) |
| joint, noise-free: plane bias at the stripe without the term | 59, 244, 250 µm (0.85, 3.05, 4.36 σ of the noisy scene); with the term < 0.01 µm |
| no gain, plain data | `t̂` = −0.0093 ± 0.0127 mm; planes move ≤ 0.22 σ_d; reprojection 0.12498 vs 0.12497 px, laser residual unchanged to 4 digits |
| laserline device, stated 1.5 mm, full board | plane RMS at the stripe 2.5 µm with, 34.1 µm without (mean −17.9) |
| rig laserline device, upstream truth and cover | plane RMS 0.9–1.1 µm with, 378–423 µm without |
| Monte-Carlo, joint, 300 trials | RMS z: thickness 0.968, plane normal 1.016, plane d 1.013, plane at the stripe 1.008 |
| wrong surface: line on the pattern (exact ray tracing, apex at each camera's foot on its plane) fitted as `cover_top` | planes −368, −176, −207 µm at the stripe (z −5.3, −2.2, −3.6); joint `t` 1.4922 ± 0.0126 mm vs corners alone 1.4929 ± 0.0136; laser residual 15.1, 19.1, 16.8 µm vs 14.8, 15.7, 15.0 on top-scattered data; noise-free misfit 6–10 µm; no laser cover term instead: −311, +86, +38 µm |
| `Pattern` by a collimated sheet (rejected; ray-traced bound, `n` 1.5) | max error about 0.3·`a²` mm at `t` 2 mm and θ 45–60°; 2 mm, `a` 0.29 (± 60 mm at 0.2 m): 8–25 µm max, 3–9 µm mean over θ 15–60°; `a` 0.51: up to 87 µm |

How much of the offset the uncovered fit absorbs depends on the plane's
tilt against the board: one camera's plane moves by 59 µm, the other two by
about 250 µm. A single camera with its own poses absorbs most of it (34 µm
RMS against 378–423 µm with the rig's poses held). On the full board (one
draw, an earlier version of the test) the joint gave 1.4913 ± 0.0065 mm and
an uncovered bias of 31, 216, 263 µm against σ 35, 42, 30 µm. The archived
`rig_consistency` figure (32 µm against 50 µm plane-fit RMS on real data)
was not re-measured. Whether one camera's laser lines over many plane
orientations determine `t` is open (hypothesis, ADR 0036 open questions).

### Laser on the pattern

**Physics.** A clear cover passes the laser's sheet: it refracts entering,
scatters on the pattern (the e-ink pigment), and the camera sees the line
through the cover, refracted again. With the angles inside the cover and
`ĥ` the horizontal directions toward the laser and the camera, the entry
point `E` and the point `X` where the camera's ray meets the top are
`E − X = t (tan θ′_l ĥ_l − tan θ′_c ĥ_c)`: the two refractions partly
cancel, and a laser on the camera's line of sight would enter where the
line is seen. The laser plane holds `E`, so the residual is `n·E + d`
(ADR 0036, amendment of 2026-12-16; `core::cover_refract_to_pattern`,
`core::cover_laser_entry_point`, `optim::factors::laserline`
`pattern_plane_offset`). A fan is not a plane inside the cover, so the
model takes each laser's apex (config, no default).

**Evidence that the line is on the pattern** (the laser frames of
`tilted_coded_*` and `tilted_plain_*`, 405 nm lasers, 240 tiles; a study
outside this repository, aggregates):

| observation | measured | top-surface scatter would give |
|---|---|---|
| line flux against the pattern's brightness at the same pixels | correlation 0.68 (coded), 0.77 (plain), median per tile | none |
| line on black ink / on white ink | 0.19–0.26 | 1 |
| pattern lit beside the line | visible to about ±3 mm at 0.3–0.7 % of the peak | absent |
| mixing fraction between the two surfaces fitted to the stripes (0 top, 1 pattern) | 1.01 ± 0.06 (coded, own calibration) | 0 |
| second line from the top surface | none; a shoulder of 3–4 % of the white-ink return over black ink | the only line |
| line centre over black ink | moves 0.15 ± 0.07 px (coded), 0.23 ± 0.04 px (plain) toward the top-surface return | no change |

**Synthetic** (measured; `pipeline/tests/laser_target_cover.rs`, the rig of
the table above, exact ray-traced scatter on the pattern, 1.5 mm, `n` 1.5):

| test | result |
|---|---|
| rig laserline device, truth upstream, noise-free, `pattern` | plane RMS at the stripe 0.009–0.012 µm (point-to-plane), 0.0001 µm (line distance) |
| the same, apexes 5 mm off | 1.3–2.1 µm RMS |
| the same data fitted as `cover_top` / with no cover | −204, −199, −204 µm / +170, +214, +188 µm (positive: the plane beyond the light, seen from the camera) |
| laserline device (one camera), stated cover, noise-free | `pattern` 0.003 µm RMS; `cover_top` −246 µm |
| joint, noise-free, `t` estimated from 0 | 1.500000 mm; planes 0.009–0.012 µm |
| joint, 0.1 px | `t` 1.4922 ± 0.0126 mm; plane means −166, 21, −4 µm against σ 70, 81, 58; cameras within 2.03 σ |
| backend parity, `CoverPattern` | tiny-solver and factrs residuals and Jacobians agree (`backend/parity_tests.rs`) |

| Monte-Carlo, joint, `pattern`, 300 trials (`pattern_sigma_matches_noise_redraws`, registered in `scripts/uncertainty_gates.py`) | RMS z: thickness 0.979, plane normal 0.994, plane d 1.000, plane at the stripe 0.987 |

**Real data** (measured 2026-12-16, not in the bench; rig laserline device
on the laser frames of the two tilted captures, six cameras, default line
residual, the 1.5 mm cover stated, apexes from the device's mechanical
design, stripe centres by a thresholded centre of mass; aggregates over the
six cameras):

| | no cover | `cover_top` | `pattern` |
|---|---|---|---|
| mean laser residual, white-ink unsaturated columns, coded / plain (px) | 0.270 / 0.321 | 0.144 / 0.153 | 0.122 / 0.135 |
| the same, all columns (px) | 0.305 / 0.329 | 0.226 / 0.242 | 0.212 / 0.232 |
| plane shift against `pattern` at the stripes (µm, magnitude) | 154–167 | 226–238 | — |
| planes of the two captures, each on its own hand-eye calibration: mean distance at the stripes (µm, magnitude; min / median / max) | 105 / 206 / 316 | 107 / 206 / 321 | 106 / 204 / 321 |
| planes of the two captures on one calibration (the coded one's, same robot poses): the same | 1 / 3 / 7 | 3 / 9 / 11 | 1 / 6 / 8 |

Reading:
- `pattern` fits best on both captures (12–15 % under `cover_top` on white
  ink, half the uncovered residual), and the choice moves every plane by
  0.16–0.24 mm, as the synthetic rows predict.
- **It does not improve the agreement between the two captures.** That
  disagreement, 0.1–0.3 mm, is the same under all three models: with one
  upstream calibration for both captures the planes agree within 11 µm
  under any of them. It comes from the two hand-eye calibrations (their
  cameras, extrinsics and target poses differ), not from the laser model;
  its sign follows the planes' orientation, as a common shift of the
  target along its normal would. Not resolved here.
- So between-capture agreement cannot tell the surfaces apart; the
  evidence for `pattern` is the photometry above and the residual.

**Choosing** (the book's wording): a clear cover over a diffuse pattern,
`pattern`; a matte or anti-glare top, `cover_top`. Extract the line on
light areas, or show a blank light screen for the laser frames.

### Thickness from the laser lines alone

Measured 2026-12-16: the rig laserline device as above, the corners'
calibration held (its poses are those of the stated 1.5 mm cover), and
only the laser path's thickness scanned, 0.3 to 2.7 mm in 0.3 mm steps,
no robust loss; the minimum of a parabola through the summed squared
residual, pooled and per laser. The ± is the standard error of the six
lasers' mean.

| capture, columns | `pattern`: pooled; per laser min / median / max; mean ± | `cover_top`: pooled; mean ± |
|---|---|---|
| coded, white ink | 1.522; 1.41 / 1.54 / 1.57; 1.518 ± 0.024 mm | 1.346; 1.339 ± 0.022 mm |
| plain, white ink | 1.538; 1.42 / 1.52 / 1.63; 1.530 ± 0.029 mm | 1.455; 1.457 ± 0.038 mm |
| coded, all columns | 1.518; 1.523 ± 0.022 mm | 1.342; 1.342 ± 0.015 mm |
| plain, all columns | 1.563; 1.567 ± 0.026 mm | 1.453; 1.454 ± 0.029 mm |

The laser RMS at the stated 1.5 mm is 0.147 / 0.163 px (coded / plain,
white ink) against 0.265 / 0.313 px at 0.3 mm. Under `pattern` the lasers
give the corners' thickness on both captures, and the two captures agree
(0.012 mm apart, 0.3 σ). Under `cover_top` they give 0.18–0.20 mm less than
the corners and differ between the captures by 0.12 mm (2.7 σ). The laser
values are conditional on the corners' poses, so they are a consistency
check of the path, not an independent measurement of the pose's depth.

### One thickness for the display

| evidence | `t` mm |
|---|---|
| corners, `tilted_coded_he_eih` | 1.534 ± 0.027 |
| corners, `tilted_plain_he_eih` | 1.636 ± 0.036 |
| corners, `rtv3s_rg_small_pfree`, `rtv3s_rg_large_pfree`, `rtv3s_pb_a_pfree`, `rtv3s_rg_small16_pfree` | 1.61 ± 0.16, 1.74 ± 0.16, 1.49 ± 0.14, 1.62 ± 0.10 |
| laser lines (`pattern`), coded / plain | 1.518 ± 0.024 / 1.530 ± 0.029 |
| pooled, stated σ | 1.546 ± 0.014, χ² 10.5 on 7 dof |
| pooled, with the 0.035 mm model floor of the uncovered plate | 1.555 ± 0.022, χ² 5.9 on 7 dof |

One cover of about 1.55 mm explains the corners of six captures on two
devices and the laser lines of two; the largest pull is the plain capture's
corners (+2.5 σ of its stated σ, which the jackknife above found short by
about 1.5×). The stated 1.5 mm is 2.5 σ under the pooled value with the
floor; fitted and held-out residuals do not tell 1.5 from 1.55 (above).
The private registry states 1.55 mm for these captures from 2026-12-16;
every table in this note was measured with 1.5 mm stated.

### Is one layer enough?

The display is a stack (cover lens and touch layer, a front-light guide,
adhesive, perhaps an air gap, the e-ink film's protective sheet).

**Theory.** Through parallel layers a ray at `u = tan θ` runs sideways by
`D(u) = Σ tᵢ tan θᵢ`, `tan θᵢ = u/√(nᵢ² + (nᵢ² − 1)u²)`, independent of the
order. A corner appears shifted on the pattern plane by `S(u) = H·u − D(u)`
(`H = Σ tᵢ`). Expanding,
`S = u·Σ tᵢ(1 − 1/nᵢ) + u³·Σ tᵢ(nᵢ² − 1)/(2nᵢ³) + O(u⁵)`.
- The `u` term is the paraxial rise; it is a shift of the target along its
  normal, an exact gauge with the pose (§ Observability). So
  `Σ tᵢ(1 − 1/nᵢ)` is never observed.
- The first observable is the `u³` coefficient. `(n² − 1)/(2n³)` is 0.1827,
  0.1844, 0.1852, 0.1866, 0.1904 at `n` = 1.47, 1.49, 1.50, 1.52, 1.60: the
  fitted `t` at `n` = 1.5 is the total solid thickness within 3 %.
- The index enters at `u⁵` only: a 1.5 mm, `n` 1.5 slab refitted at `n`
  1.33 / 1.45 / 1.6 / 2.0 leaves at most 2.6 / 0.6 / 1.1 / 3.6 µm over
  0–50° (`t` 1.555 / 1.502 / 1.514 / 1.686), against 115 µm of observable
  signal. Hence `n` is stated.
- An air gap (`n` = 1) contributes `t·u` to both `H·u` and `D`: nothing to
  `S`, exactly. For a line on the pattern the laser's and the camera's rays
  both cross the gap straight, and since the order of layers is free the
  gap can be moved above the stack, where it is air: also exactly nothing.
  The gap matters only for what lies on the top face (a matte-top line, the
  top-face return), which sits `H`, not the solid thickness, above the
  pattern.

Worst error of the best single slab (`n` 1.5; `t` and the gauge free)
against a stack, on the pattern (computed, not from data):

| stack (mm / index) | fitted `t` | max error 0–40° / 0–50° / 0–60° |
|---|---|---|
| 0.7 / 1.52 + 0.5 / 1.49 + 0.2 / 1.47 (solid 1.40) | 1.400 | 0.006 / 0.019 / 0.049 µm |
| the same with a 0.1 or 0.3 mm air gap | 1.400 | the same |
| 1.1 / 1.52 + 0.3 / 1.60 (solid 1.40) | 1.396 | 0.11 / 0.38 / 1.08 µm |
| 1.0 / 1.59 + 0.5 / 1.49 (solid 1.50) | 1.492 | 0.18 / 0.60 / 1.68 µm |

At 6 px/mm that is under 0.004 px at 50° and 0.01 px at 60°. No
multi-layer parameter is identifiable from corners or pattern-scattered
lines on these rigs.

**Data** (measured 2026-12-16 on the per-feature residuals of the two
six-camera hand-eye calibrations with the stated 1.5 mm cover and refined
robot poses; incidence 8° / 25° / 42° / 54° and 7° / 23° / 40° / 52° at the
5th / 50th / 95th percentile / maximum; the residual resolved along the
image of the in-plane direction toward the camera's foot, in µm on the
target):

| | coded | plain |
|---|---|---|
| radial mean per incidence bin (8 bins, 0–60°), range | −3.7 … +1.9 µm | −2.4 … +2.1 µm |
| largest bin mean against its standard error over views | 1.9 | 1.5 |
| radial mean per 60° azimuth sector, range | −0.9 … +1.0 µm | −0.1 … +0.8 µm |
| tangential mean per sector, largest | 0.007 px | 0.007 px |
| a further slab fitted to the residual (jackknife over views) | −0.03 ± 0.07 mm | −0.01 ± 0.04 mm |
| a second, index-like term beside it | opposite signs on the two captures; condition number 5000–6000 | |

- No radial signature beyond 4 µm (0.02 px) at any angle; the pixel RMS
  there is 0.12–0.17 px. A mis-modelled stack of the sizes above would
  leave under 1 µm, far below this.
- **Single slab sufficient**: to about 2 µm by theory for any plausible
  stack, and with no residual trend above 4 µm / 0.02 px in the data. No
  extension is implemented, because none could be identified.
- The 3–4 % secondary laser return (a shoulder beside the main line over
  black ink, on the side of the top face) is not resolved as a peak, so its
  depth is not measured: the top face lies 0.9–3.4 px from the main line at
  these poses, an intermediate layer proportionally less, and the line is
  1.5–2.9 px wide. Open; a laser frame through a strip of matte tape would place the
  top face, and a narrower line or a steeper camera the shoulder.
- What one slab does not explain is the second rig-only term (§ Second
  device) and the difference between the two hand-eye calibrations'
  target depths; neither has the cover's angular form.

### Where the cover is modelled (audit, 2026-12-16)

| workflow | cover in the config | export | laser surface |
|---|---|---|---|
| planar intrinsics (any sensor) | stated | `target_cover`, listed fixed | – |
| rig extrinsics, rig hand-eye | stated or estimated (≥ 2 cameras per view) | `target_cover`; σ under `target.cover_thickness` | rig hand-eye carries `laser_scatter` for its laser fits |
| laserline device | stated; `laser_scatter` required; `laser_apex` with `pattern` | `target_cover`, `laser_scatter` | both |
| rig laserline device | from its upstream calibration; `laser_apexes_cam` with `pattern` | the same; the upstream σ(t) enters the planes' covariance | both |
| joint rig hand-eye laser | stated or estimated through `handeye.target` | the same, σ(t) joint | both |
| single-camera hand-eye | stated (both stages) | `target_cover`, listed fixed | – |

Gaps (listed, not closed by this change):
- Single-camera hand-eye took no cover before this change; it takes a
  stated one now (synthetic, exact robot poses, 1.5 mm: target height
  error −3 µm with, −666 µm without; reprojection 0.126 against 0.164 px;
  `pipeline/tests/target_cover.rs`). One camera cannot estimate it.
- **One cover per physical display is not a stored object.** A thickness
  estimated at the rig stage reaches the laser fits through the rig
  hand-eye export only; a project or device file does not carry it, so a
  later planar or laserline run restates it by hand.
- The studio shows no cover (the generated API types have it); the CLI
  takes it from the manifest or the config file only.
- Defaults: none changes here. Candidates for a later release, each a
  results-moving default: nothing for the cover itself (a target without
  one must not get one); for the rig stages of a declared display target,
  estimating rather than stating would be the default worth a study.

## Blur shift

Design: [ADR 0037](../adrs/0037-blur-coupled-centre-shift.md). Code:
`core::types::blur_shift`, `optim::factors::reprojection_model`
(`split_blur_shift`, `add_blur_shift`), `optim::params::blur_shift`, the
per-camera and rig stages in `pipeline::rig_family::stages`,
`pipeline::planar_intrinsics::steps` (`refine_blur_shift`), the hand-eye
stage in `pipeline::rig_family::handeye`. Tests: `optim/tests/blur_shift.rs`,
`pipeline/tests/blur_shift.rs`, the core unit tests, the Python schema and
session tests. Real data: the study harness `blur_shift_study` (archived at
the git tag `archive/studies-2026-12`,
`crates/vision-calibration-bench/examples/blur_shift_study.rs`).

**Model**: `u_obs = π(θ; T·P) + σ·c + noise`, `σ = √((ψ_xx + ψ_yy)/2)` the
feature's measured blur width (`PointBlur::sigma_px`), `c = (c_u, c_v)` per
camera, evaluated at the model's prediction (`σ` is a covariate). A point
without a blur cannot carry the term (typed error).

**Gauge**: `σ̄·c` is a principal-point shift (exact). With `r =
std(σ)/σ̄` the regressor and a constant correlate at `1/√(1 + r²)` and the
variance of `c` is inflated by `1 + 1/r²`. Estimated only at `r ≥ 0.05`
(correlation 0.9988, inflation 401), else `Error::BlurShiftUnobservable`
before any work; held at a given value it is accepted (measured, optim and
pipeline tests). A gauge guard, not a usefulness rule.

**Synthetic** (measured, `optim/tests/blur_shift.rs`; BC5 `k1 −0.15, k2
0.08`, tilt (0.04, −0.025) rad, 14 views of a 9 × 7 board up to ±0.5 rad,
`σ = 0.6 + 8·|z − 0.52|/0.52` px, 0.1 px noise):
- Recovery, both backends: injected `c = (0.12, −0.20)`, estimated (0.150 ±
  0.023, −0.242 ± 0.024); principal point and tilt within 1.7σ; backends
  agree to < 1e-6 in `c` and 0.1 % in σ(c).
- No gain: `c = (−0.008 ± 0.023, −0.027 ± 0.024)`; camera moved ≤ 0.25σ;
  held-out 0.1381 → 0.1384 px (2-D; noise floor 0.141).
- Bias without the term, noiseless: cx −0.29 px, cy −1.20 px, tilt_x
  −0.053°, tilt_y −0.005° (tilt_x 1.5σ, cy 1.2σ at 0.1 px); with the term
  < 5e-6. The bias does not shrink with data, σ does.
- Monte-Carlo (200 draws, `#[ignore]`d, 1.5 s): scatter/stated 0.944 (u),
  0.976 (v), unbiased.
- Rig and hand-eye: two cameras with different shifts recovered within 3σ,
  with and without a given 1.5 mm cover, both backends; in the hand-eye BA
  with exact robot poses σ(c) drops from 0.016 to 0.007.
- Pipeline from scratch (`pipeline/tests/blur_shift.rs`): planar, rig
  extrinsics and rig hand-eye recover three cameras' shifts within 3σ
  (σ 0.004–0.007); missing and equal blur refused at the first step with the
  camera named; the joint laser config refuses the shift.

### Real data

Measured by the archived harness. 5 folds by view (`v mod 5`); a held-out
view's pose solved with camera and `c` held; 2-D pixel errors; *sharp* `σ <
1.5 px`; `c ± σ` the full fit's stated σ, `(jk)` the fold jackknife; Δ the
full fit with the term minus without, in σ of the fit without. Tilted
cameras by the seeded route (ADR 0011).

| id | views | σ̄ px | spread | held-out RMS, all | held-out RMS, sharp | c_u ± σ (jk) | c_v ± σ (jk) | Δcx/σ | Δcy/σ | Δtilt_x/σ | Δtilt_y/σ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `tilted_coded_cam0` | 20 | 2.17 | 0.537 | 0.1618 → 0.1440 (−11 %) | 0.1369 → 0.1077 (−21 %) | −0.0243 ± 0.0098 (0.0030) | −0.0816 ± 0.0107 (0.0065) | +1.45 | +1.57 | +1.52 | +1.42 |
| `tilted_coded_cam1` | 20 | 2.23 | 0.559 | 0.1511 → 0.1504 (−0 %) | 0.1142 → 0.1122 (−2 %) | +0.0163 ± 0.0084 (0.0038) | −0.0143 ± 0.0090 (0.0090) | −0.78 | +0.28 | +0.36 | −0.67 |
| `tilted_coded_cam2` | 20 | 2.24 | 0.555 | 0.1887 → 0.1597 (−15 %) | 0.1518 → 0.1173 (−23 %) | −0.0062 ± 0.0094 (0.0053) | −0.1061 ± 0.0101 (0.0095) | +1.09 | +1.92 | +2.24 | +1.14 |
| `tilted_coded_cam3` | 20 | 2.12 | 0.543 | 0.1605 → 0.1445 (−10 %) | 0.1324 → 0.1108 (−16 %) | −0.0158 ± 0.0099 (0.0023) | −0.0849 ± 0.0110 (0.0111) | +0.88 | +1.82 | +2.17 | +0.87 |
| `tilted_coded_cam4` | 20 | 2.17 | 0.541 | 0.1781 → 0.1361 (−24 %) | 0.1699 → 0.1225 (−28 %) | −0.0120 ± 0.0056 (0.0019) | −0.1223 ± 0.0061 (0.0025) | +0.37 | +2.41 | +3.56 | +0.59 |
| `tilted_coded_cam5` | 20 | 2.18 | 0.544 | 0.1461 → 0.1208 (−17 %) | 0.1364 → 0.1065 (−22 %) | −0.0071 ± 0.0070 (0.0015) | −0.0910 ± 0.0075 (0.0039) | −2.04 | +2.49 | +2.13 | −2.20 |
| `tilted_plain_cam0` | 11 | 1.26 | 0.393 | 0.1579 → 0.1225 (−22 %) | 0.1194 → 0.0911 (−24 %) | −0.0556 ± 0.0201 (0.0022) | −0.2259 ± 0.0207 (0.0179) | +0.60 | +0.90 | +1.44 | +0.44 |
| `tilted_plain_cam1` | 16 | 1.29 | 0.418 | 0.0920 → 0.0915 (−1 %) | 0.0734 → 0.0729 (−1 %) | +0.0059 ± 0.0117 (0.0023) | −0.0208 ± 0.0119 (0.0026) | −0.09 | +0.15 | +0.21 | −0.06 |
| `tilted_plain_cam2` | 19 | 1.35 | 0.424 | 0.1291 → 0.1105 (−14 %) | 0.0991 → 0.0827 (−17 %) | +0.0046 ± 0.0115 (0.0014) | −0.1351 ± 0.0117 (0.0027) | −0.13 | +1.09 | +1.51 | +0.13 |
| `tilted_plain_cam3` | 19 | 1.37 | 0.411 | 0.1305 → 0.1115 (−15 %) | 0.1004 → 0.0830 (−17 %) | −0.0110 ± 0.0117 (0.0028) | −0.1415 ± 0.0120 (0.0053) | +0.25 | +1.76 | +1.75 | +0.16 |
| `tilted_plain_cam4` | 17 | 1.32 | 0.400 | 0.1890 → 0.1111 (−41 %) | 0.1494 → 0.0890 (−40 %) | +0.0155 ± 0.0110 (0.0017) | −0.3365 ± 0.0112 (0.0098) | −0.57 | +2.36 | +3.96 | −0.42 |
| `tilted_plain_cam5` | 13 | 1.27 | 0.386 | 0.1488 → 0.0996 (−33 %) | 0.1137 → 0.0776 (−32 %) | −0.0823 ± 0.0150 (0.0059) | −0.2436 ± 0.0153 (0.0123) | +0.43 | +2.18 | +2.18 | −0.27 |
| `rtv3s_rg_small_cam0` | 8 | 0.54 | 0.056 | 0.0426 → 0.0424 (−0 %) | (all sharp) | −0.2806 ± 0.2126 (0.1152) | −0.1537 ± 0.2095 (0.0463) | +0.90 | +0.69 | – | – |
| `rtv3s_rg_small_cam1` | 8 | 0.51 | 0.075 | 0.0342 → 0.0353 (+3 %) | (all sharp) | −0.0736 ± 0.1429 (0.1093) | −0.0945 ± 0.1398 (0.2234) | −0.09 | −0.14 | – | – |
| `rtv3s_rg_small_cam2` | 8 | 0.64 | 0.125 | 0.0323 → 0.0299 (−7 %) | (all sharp) | +0.2315 ± 0.2166 (0.1628) | +0.6273 ± 0.1613 (0.1048) | −2.05 | −6.82 | – | – |
| `rtv3s_rg_large_cam0` | 8 | 0.57 | 0.125 | 0.0480 → 0.0470 (−2 %) | (all sharp) | −0.1040 ± 0.0655 (0.0304) | −0.2234 ± 0.0640 (0.1492) | −0.10 | +0.55 | – | – |
| `rtv3s_rg_large_cam1` | 8 | 0.55 | 0.125 | 0.0382 → 0.0379 (−1 %) | (all sharp) | +0.0494 ± 0.0455 (0.0274) | −0.0978 ± 0.0450 (0.0645) | +0.14 | −0.16 | – | – |
| `rtv3s_rg_large_cam2` | 8 | 0.65 | 0.125 | 0.0338 → 0.0339 (+0 %) | (all sharp) | −0.0101 ± 0.0785 (0.0507) | +0.1034 ± 0.0735 (0.0942) | +0.08 | −1.01 | – | – |
| `ipgs_cam1` | 28 | 2.18 | 0.662 | 0.0503 → 0.0471 (−6 %) | 0.0399 → 0.0373 (−7 %) | −0.0226 ± 0.0019 (0.0024) | −0.0078 ± 0.0021 (0.0073) | +7.07 | −2.13 | – | – |
| `ipgs_cam2` | 28 | 2.17 | 0.681 | 0.0458 → 0.0400 (−13 %) | 0.0378 → 0.0344 (−9 %) | +0.0136 ± 0.0020 (0.0054) | −0.0271 ± 0.0022 (0.0035) | +2.43 | +5.39 | – | – |

Rig stage (per-camera stage then rig BA; held-out views with the rig pose
solved, everything else held; pooled RMS over six cameras, all / sharp):

| id | none | cover given 1.5 mm | term | both | term, `c` held in the BA | both, `c` held |
|---|---|---|---|---|---|---|
| `tilted_coded_he_eih` | 0.2490 / 0.2113 | 0.1858 / 0.1543 | 0.2421 / 0.1997 | 0.1737 / 0.1341 | 0.2447 / 0.2003 | 0.1763 / 0.1347 |
| `tilted_plain_he_eih` | 0.1980 / 0.1664 | 0.1544 / 0.1208 | 0.1761 / 0.1504 | 0.1231 / 0.0956 | 0.1763 / 0.1504 | 0.1231 / 0.0956 |

Rig BA `c_v` with both terms, cameras 0–5: coded −0.055, +0.012, −0.076,
−0.053, −0.104, −0.065 (σ ≈ 0.007, jk 0.003–0.008); plain −0.225, −0.013,
−0.130, −0.135, −0.332, −0.239 (σ 0.011–0.016, jk 0.002–0.030); `c_u`
within ±0.09, mostly within 2σ of zero.

- **Tilted cameras: a clear held-out gain** where `c` is significant
  (−10 … −41 % all points, −16 … −40 % sharp, on 10 of 12 cameras), and the
  camera moves (tilt_x 1.4–4.0σ, cy 0.9–2.5σ).
- **The same camera is null on both targets** (`cam1`); `c_v < 0` on the
  other five on both: the shift follows the camera's optics.
- **`c` is not a camera property**: the plain target (smaller rings, σ̄
  1.3 px) gives a `c_v` 1.3–2.8× the coded target's (σ̄ 2.2 px) on the same
  cameras (on three cameras like 1/ring radius, on two not at all); hence
  `c` lives outside `CameraParams`.
- **Rig stage**: the term composes with the cover and adds most when the
  cover is modelled (−6.5 % coded, −20 % plain against the cover alone;
  alone −3 % and −11 %). Refining `c` in the rig BA is 1.0–1.5 % better on
  the coded rig and equal on the plain one; the default refines it.
- **Negative controls are not null.** Untilted ring grids (`rtv3s_rg_*`,
  all sharp, spread 0.06–0.13): `c` within 2σ of zero on 5 of 6, held-out
  −7 … +3 %; `rtv3s_rg_small_cam2` has `c_v` 3.9σ from zero and its cy moves
  6.8σ of the fit without the term (σ(cy) grows ~8× with it). The plate
  (`ipgs_cam1..2`, spread 0.66–0.68): small but significant `c` (|c|
  0.014–0.027, 6–12σ), held-out −6 and −13 %, principal point moving 2–7σ
  (σ 4–5 px there).
- **σ(c)**: on the tilted captures the stated σ is 2–5× the fold jackknife
  (a reproducible residual inflates the residual-scaled σ); on the plate
  the jackknife is up to 3.5× the stated σ. Neither is a repeatability.

**Ruled out before this term** (not re-run): extra lens terms; tilt or
principal-point substitution; a free residual field at the observed pixels
(the observation-evaluated field artefact); a blur-gradient centre
correction; structured high-order σ fields; the 38-parameter field;
detector-side fixes. A quadratic term in σ added nothing over the linear
one.

## Terms studied for tilted rigs

Five additive terms requested for tilted-sensor rigs on covered display
targets (issue 536) were built as residuals through `optim::problem`
(2026-12-19; with every new term at zero the rebuilt rig stage reproduces the
released one to 3e-6 px) and scored on held-out views against a baseline with
`detector.ringgrid.min_confidence: 0.30`, on the two tilted captures and the
three-camera rig. A term goes in if, beyond fold spread, it improves the
coded-vs-plain laser plane distance, the agreement of the two captures'
intrinsics and poses, or the held-out error on a fixed marker set, and harms
none.

The baseline itself, confirmed by a second implementation: the coded-vs-plain
laser plane distance is 231 µm with the default detector and 33 µm at a floor
of 0.30 (flat over 0.275 to 0.325, 150 µm at 0.40), about the split-half
noise of 30 µm. The laser fit residual is the same at every floor, so it does
not show the disagreement.

| Term | On top of the floor | Verdict |
|---|---|---|
| Pupil walk `z = e·tan²θ`, one `e` | held-out −16 %; camera-to-rig translation agreement worse by 27 ± 11 µm; plane distance +6 ± 10 µm | not accepted |
| Blur gradient `κσ∇σ` | κ = −0.5 and −8.2 on the two captures; plane distance +26 ± 11 µm | rejected |
| Target shape, tilted rig | held-out −3 %; plane distance +30 ± 8 µm | rejected there |
| Target shape, three-camera rig | held-out 0.0617 → 0.0430 px, every view and fold; bow carries nearly all | accepted (CAL-TARGET-SHAPE) |
| Joint solve of two captures | cost ×1.03; coded held-out +0.0023 ± 0.0008 px | undecided: needs a third capture |

The pupil coefficient shifts with the detector floor by many times its σ,
which a lens property would not do; an independent value of the lens's pupil
aberration would decide it. The blur gradient was estimated from a smooth fit
of σ² per image, since the detector exposes no per-feature ∇σ, which weakens
its rejection. A held-out split on one capture cannot tell a bow from another
effect fixed in the display's frame: a capture with the pattern shifted or
rotated on the display would. The study's harness is not in the repository,
so no test pins these numbers.

## The study harnesses

Archived at the git tag `archive/studies-2026-12` under
`crates/vision-calibration-bench/examples/`: `scheimpflug_model_study/`,
`tilt_identifiability/`, `blur_shift_study.rs`, `target_cover_study.rs`,
`ringgrid_weighting_study.rs`, `tilt_focus_study.rs`, `tilted_limits.rs`
and `rig_consistency/`; `git checkout archive/studies-2026-12` restores them
for a new capture. Findings that must not regress are pinned by library
tests (named in each note); a finding attributed to a harness alone is not
pinned on main.

## Open questions

**Target offsets** (CAL-TARGET-OFFSETS; the design sketch, not built, not
measured beyond the study above):
- **Where**: the configs' `target` group, next to the cover and composing
  with it (offsets move the pattern points, the cover maps them to the exit
  point). A target geometry value in core (nominal points plus an offset
  per point id, board frame, metres) that every planar workflow reads
  instead of the bare points, so the offsets reach every problem type
  without solver changes.
- **Two sources**: (a) a table measured once per target and display
  setting, applied as fixed, its σ entering the covariance as consider
  parameters; (b) an estimate, free target points in a joint multi-view,
  multi-camera solve, gauge a planar similarity, a point free only with
  enough observations (8 in the study), exported with its covariance block
  in the shape (a) reads. The separable form is a possible cheaper mode.
- **Not a default**: it needs orientation diversity (several cameras, or a
  board turned in the image), else the offsets trade with the distortion.
- On pixel-aligned captures the rounding part is gone (§ Untilted
  devices); whether the smooth in-plane part is worth the term there is
  not measured.

**Cover** (CAL-TARGET-COVER-FOLLOWUPS):
- The nonzero estimate on the uncovered plate (hypothesis: the plate's
  flatness or another angle-dependent detector effect): fit a board-shape
  term with the cover free and see `t̂` move to zero, or capture the plate
  turned over.
- The plain capture's σ(t) short by about 1.5× (hypothesis): a
  delete-one-view jackknife or a third capture of the display.
- Whether the display's front glass is in fact 1.5 mm is not known; the
  data do not separate 1.5 from 1.6 mm at the residual level.

**Blur shift** (CAL-BLUR-SHIFT-FOLLOWUPS):
- The cause (hypothesis: the photometric ring centre has a
  blur-proportional bias on any optics, largest behind a tilted sensor; on
  the plate the term may also take up a field error correlated with blur).
  A capture with the target turned 180° in its plane separates a
  target-side from a camera-side cause; a synthetic render of rings
  through the detector at controlled blur and perspective, a third ring
  size or a point target measures the detector's share; a plate capture at
  deliberately varied focus.
- σ(c) against a repeat capture split in halves.

**Display residual** (superseded capture):
- Repeated captures at one pose: sensor noise changes between them, a
  display aliasing pattern does not.
- The same rig against a printed board, or the display slightly defocused:
  separates the detector-on-display scatter from the lens.
- Views at one image position over a range of depths: the depth-dependent
  camera error. Views beyond 45°: the only way a cover becomes visible to
  a single camera.

**Accuracy** (the remaining items of the accuracy studies):

| open question | settles it |
|---|---|
| Cause of the defocus- and depth-coupled displacement (about 0.06 px on the ring-grid rig) | the same poses at two apertures: a geometric term stays, a defocus term scales with blur (CAM-FIELD-ORIGIN, [scheimpflug.md](scheimpflug.md)) |
| Whether a window or filter in front of the lenses is tilted to the lens axis (hypothesis: a tilted plate gives a depth-dependent, non-radial shift) | the hardware description; then a plate model with three or four parameters |
| The disagreement between the distortion- and focus-derived tilt | the datasheets (pitch, focal length, f-number, pupil magnification); a capture at two focus settings ([tilt-from-focus.md](tilt-from-focus.md)) |
| About 0.05 px of scatter on sharp markers beyond the pixel-noise covariance | repeated frames at one fixed pose; a printed target |
| Why the rigid rig reaches 0.258 px where each camera alone reaches 0.142 px (superseded capture) | not investigated |
| The stated hand-eye translation σ, large against the robot's translation, and no stated σ for rig extrinsics (superseded capture) | not investigated |
| On the untilted devices: robot repeatability against drift against kinematic error; a view-by-view disagreement between the plate capture's two cameras that follows the tool orientation (rig flex or a view-angle centre bias); a shared out-of-plane display shape of about 0.35 mm | repeated visits to one pose over a session |

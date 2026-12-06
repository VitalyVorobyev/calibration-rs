# Ring-grid ellipse-center bias — proof pack

Family: coded ring-grid targets on the seeded Scheimpflug intrinsics route
(`ScheimpflugIntrinsicsProblem`; detector `vision_calibration_detect::RinggridDetector`
wrapping the external `ringgrid` crate; bench accept path
`vision_calibration_bench::run::run_scheimpflug_intrinsics`).

**Finding:** the six ring-grid cameras floor at ~0.46 px mean reprojection
(committed baselines `scheimpflug_rig_ringgrid_cam*`: 0.42–0.51 px per camera), ~0.19 px
above the puzzleboard sibling on the same rig (`scheimpflug_rig_ref_cam*`, ~0.27 px).
That floor is not the projected ellipse-center bias of the ring markers: the
bias is ~0.09 px here and is removed inside the detector. The floor is
per-detection localization scatter under defocus blur, and the pipeline applies no correction.

## Mechanism

A coded ring marker is two concentric circles (radii `r_in`, `r_out`) on the
board plane. Setting lens distortion aside, the board plane → pixel map is a
single homography

```
H = K · H_tilt · [r1 r2 t]
```

with intrinsics `K`, the Scheimpflug tilt homography `H_tilt` (tilt acts on
normalized coordinates — ADR 0011), and the planar pose `[r1 r2 t]` from
`cam_se3_target`. A circle with conic matrix `C` images to

```
C' = H⁻ᵀ C H⁻¹.
```

The **ellipse center** of `C'` —
`center = −[[C'₀₀, C'₀₁],[C'₀₁, C'₁₁]]⁻¹ · [C'₀₂, C'₁₂]ᵀ` — is *not*
`H·center` of the circle under a genuinely projective (non-affine) `H`; the
offset is the ellipse-center bias. It vanishes for an affine `H` (bottom row
`[0 0 1]`) and grows roughly as `(marker radius in px)² × |bottom row of H|`.

Lens distortion displaces the observed edge, but to first order that
displacement is common to the inner and outer edges *and* to the model's
reprojection of the center, so it cancels from the residual; the remainder is
second order in the distortion gradient across the ~4 px marker.

## Closed-form magnitude

`crates/vision-calibration-bench/src/ringgrid_bias.rs` holds the conic-center
math: `circle_conic`, `project_conic` (`C' = H⁻ᵀ C H⁻¹`), `conic_center`, and
`predicted_center_bias(H, cx, cy, r) = center(H⁻ᵀ C H⁻¹) − H·(cx, cy)`.
`diagnose` evaluates it per (view, marker) from an exported model + pose,
using the no-distortion homography above.

On the six private ring-grid cameras, with the calibrated model and poses
(outer radius 4.8 mm, inner 3.2 mm; measured with `ringgrid` 0.7), the
predicted single-conic (outer-edge) bias is:

| camera | n_obs | bias mean | median | p95 | max (px) |
|--------|------:|----------:|-------:|----:|---------:|
| cam0 | 1196 | 0.107 | 0.090 | 0.273 | 0.420 |
| cam1 | 1041 | 0.109 | 0.092 | 0.294 | 0.434 |
| cam2 |  576 | 0.094 | 0.092 | 0.154 | 0.241 |
| cam3 | 1193 | 0.114 | 0.099 | 0.300 | 0.452 |
| cam4 |  746 | 0.091 | 0.089 | 0.159 | 0.232 |
| cam5 |  572 | 0.084 | 0.087 | 0.135 | 0.155 |

~0.09 px mean (max ≤ 0.45 px). The measured image scale is ≈ 3.4–3.5 px/mm
(`diagnose floor`), so the 4.8 mm outer radius is ≈ 16.6 px, not a few
pixels; the bias is small because the board plane is only mildly foreshortened
and it scales with the square of the pixel radius times the foreshortening.
That is well below both the floor and the gap to the puzzleboard sibling, so
even uncorrected it could not explain the gap.

## Why the pipeline applies no correction

The `ringgrid` detector's default `CircleRefinementMethod::ProjectiveCenter`
removes the *projective* part of this bias at the observation level: it fits
the inner and outer edge conics and recovers their common projected center
with an intrinsics-free two-conic pencil (Wang et al. 2019) that is exact
under a homography — it cancels exactly the `C'`-center-vs-`H·center` offset
above, for perspective and Scheimpflug tilt alike. `RinggridDetector` runs
the detector with that default.

A model-based re-correction in the pipeline would therefore either
double-correct the removed bias (strictly harmful) or reproduce the
detector's correction, whose only unmodeled remainder is the second-order
distortion term (negligible here). The conic-center math ships as a tested
diagnostic module, not a pipeline stage.

## Evidence

`diagnose` regresses the calibration residual `r = observed − projected` on
the predicted bias `b` (outer conic). If the detector reported *naive*
ellipse centers, `r` would contain `b` and the coefficient `Σ(r·b)/Σ|b|²`
would be ≈ +1. Measured (`ringgrid` 0.7):

| camera | residual mean | median | p95 | max (px) | resid/bias coeff | mean cos | corr(bias, radius) |
|--------|-------------:|-------:|----:|---------:|-----------------:|---------:|-------------------:|
| cam0 | 0.460 | 0.361 | 1.084 | 6.270 | −0.035 | 0.019 | −0.027 |
| cam1 | 0.501 | 0.347 | 1.292 | 5.616 | +0.086 | −0.021 | +0.055 |
| cam2 | 0.485 | 0.366 | 1.325 | 5.165 | +0.003 | 0.048 | +0.065 |
| cam3 | 0.463 | 0.355 | 1.050 | 7.189 | −0.031 | 0.030 | −0.011 |
| cam4 | 0.425 | 0.350 | 0.993 | 3.563 | +0.023 | 0.086 | −0.017 |
| cam5 | 0.487 | 0.410 | 1.092 | 2.985 | −0.104 | 0.065 | +0.053 |

The residual means matched the `calib-bench accept` per-camera means of the
same run to three decimals, validating the diagnostic. The coefficient is
≈ 0 (|·| ≤ 0.104) and the mean cosine between `r` and `b` is ≈ 0
(|·| ≤ 0.086): **the predicted projective bias is absent from the residual
field**, and what remains is orthogonal noise. `corr(bias, radius) ≈ 0`
shows no peripheral-growth pattern.

Conclusion: the projective ellipse-center bias is absent from the residual
field. What the floor is made of is measured in the next section.

## What the floor is made of

`calib-bench diagnose floor --dataset scheimpflug_rig_ringgrid_cam0 …
scheimpflug_rig_ringgrid_cam5` (module `floor.rs`; needs `--features tier-b`
and the private data) measures it on the six cameras together. The smooth-fit
part is calibration-free: per view, a quartic polynomial of the board position
fitted to each image coordinate, outliers rejected, residuals scaled for the
degrees of freedom. A camera model is a smooth map and cannot absorb what
such a fit leaves. Aggregate results (5422 inlier detections, 79 views):

| quantity | value |
|----------|-------|
| image scale | 3.4–3.5 px/mm (outer radius 4.8 mm ≈ 16.6 px) |
| smooth-fit (quartic) RMS / median per camera | 0.33–0.44 / 0.22–0.30 px (pooled 0.39 / 0.26) |
| cubic RMS (convergence check) | 0.37–0.52 px (pooled 0.44) |
| calibrated RMS / median on the same points | 0.47–0.62 / 0.31–0.36 px (pooled 0.54 / 0.34) |
| smooth systematic gap, `sqrt(calib² − smooth²)` | 0.31–0.45 px |
| per-marker repeatable part (board frame) | 22 µm of 105 µm total, 4.4 % of variance |
| split-half correlation of marker offsets | 0.29 |
| neighbour correlation of fit residuals | −0.20 … 0 (the fit itself induces ≈ −0.1) |
| σ_u / σ_v, radial / tangential | 0.27 / 0.28, 0.28 / 0.27 px: isotropic |
| camera-fixed field (6×4 cells), variance explained | 3–10 %, cell means ≤ 0.2 px |
| board-fixed field per camera / pooled | 2–9 % / 1.7 % |
| between-camera correlation of board-fixed means (image frame, see below) | mean −0.02 over 15 pairs |
| per-view mean vector | none (noise-corrected variance ≤ 0) |

Reading. Most of the error is per-detection scatter that a quartic in board
position cannot fit: isotropic, uncorrelated between neighbours, and of the
same size in every direction about the image centre (so not a radial or
tilt-related effect). Only ≈ 4 % of it repeats per board point, and the
per-point offsets of different cameras are uncorrelated, so a printing error
of the board (which all cameras share) is not what is seen. (That
correlation was taken in image pixels, which understates a shared board
offset when the cameras see the board turned; `diagnose floor` now takes it
in the board frame, see [display-target-residual.md](display-target-residual.md).
The 4 % repeatable share above is board-frame and stands.) The
camera-fixed field is a few percent, with cell means within their error bars
mostly below 0.2 px: a better lens model would remove at most that, not the
floor. The calibrated residual exceeds the smooth-fit scatter by 0.3–0.45 px
RMS; that gap is the part a better smooth model or per-view pose freedom could
in principle reach, and it is what remains to explain, but even closing it
completely leaves ≈ 0.4 px of scatter.

Conclusion: the ring-grid floor is dominated by per-detection localization
scatter under defocus blur, not by marker size (the markers are ≈ 17 px in
radius), print error or the projective centre bias, which is absent (above).
The detector's own documentation reports ≈ 0.28 px centre error at 3 px blur
against ≈ 0.05 px on sharp synthetic images, which matches the measured
0.27 px per axis. Lower floors need a detector change (sharper images, or an
estimator less sensitive to blur), not a camera-model or target change.

- **Gate:** `calib-bench accept` gates each `scheimpflug_rig_ringgrid_cam*` entry at
  0.7 px (~1.4× the worst committed per-camera mean, 0.508 px).
- **Diagnostic module + tests:** `ringgrid_bias.rs`
  (`conic_center_matches_sampled_ellipse_fit`,
  `bias_is_nonzero_and_equals_center_minus_projection`,
  `affine_homography_has_no_bias`); the `#[ignore]`d
  `diagnose_private_ringgrid` reproduces the tables above from the private
  dataset under `--features tier-b`.
- **Related:** ADR 0011 (seeded Scheimpflug route),
  [scheimpflug-intrinsics.md](scheimpflug-intrinsics.md),
  [planar-intrinsics.md](planar-intrinsics.md),
  [scheimpflug-literature.md](scheimpflug-literature.md).

## Where the blur-gradient bias goes

A photometric centre under a blur gradient lands `b ≈ 1.24·σ·∇σ` towards
the sharper side (`ringgrid` ADR-022 / ADR-029; σ the fitted PSF width,
∇σ its image gradient). **Derived**
([scheimpflug-literature.md](scheimpflug-literature.md), *Ring centres under
a blur gradient*): through the focus model, `b` is to first order a view
translation, an `fy` scale and a `cy` shift, so the calibration absorbs it
and the residual does not show it.

**Method** (a part of the study harness `scheimpflug_model_study`, archived
at the git tag `archive/studies-2026-12`,
`crates/vision-calibration-bench/examples/scheimpflug_model_study/`; the
real-data table below is from it). ringgrid is called directly (photometric
centres, the accept path's layout) for each marker's σ; ∇σ is the
least-squares plane through the marker and its 8 nearest accepted neighbours
(ringgrid's `attach_blur_gradient_bias` rule: ≥ 4 fits, non-degenerate), and
`b = −1.24·σ·∇σ`. Three solves per camera with identical seeds: raw,
corrected (`obs − b`) and sign-flipped (`obs + b`), each the seeded route
then a tight polish (`k1, k2`, tilt, intrinsics and every pose free; `k3,
p1, p2` held). The response is the antisymmetric part `(corr − anti)/2`.
This applies the bias *law* as a correction, a proxy for ringgrid's archived
per-marker gradient term, which removes ~90 % of the same bias.

**Measured** (4921 observations, 110 views, six cameras; "/σ" is the
response over the raw solve's stated σ):

| camera | median / p95 \|b\| px | fy/fx raw | Δ(fy/fx) | /σ | Δfy px | Δcy px | Δτx ° (/σ) | share of \|b\|² left in the residual |
|---|---|---:|---:|---:|---:|---:|---|---:|
| cam0 | 0.020 / 0.068 | 1.00808 | +3.5e-4 | +1.91 | +0.62 | +0.10 | +0.028 (+0.44) | 0.067 |
| cam1 | 0.025 / 0.090 | 1.00913 | +4.5e-4 | +1.69 | +0.67 | −0.15 | +0.029 (+0.36) | 0.082 |
| cam2 | 0.017 / 0.086 | 1.00744 | +4.6e-4 | +1.18 | +0.62 | −0.14 | +0.026 (+0.20) | 0.091 |
| cam3 | 0.020 / 0.062 | 1.00886 | +3.1e-4 | +0.90 | +0.63 | −0.08 | +0.031 (+0.25) | 0.061 |
| cam4 | 0.011 / 0.047 | 1.00760 | +3.5e-4 | +1.47 | +0.65 | −0.23 | +0.011 (+0.14) | 0.088 |
| cam5 | 0.014 / 0.060 | 1.00948 | +3.7e-4 | +0.76 | +0.36 | −0.21 | +0.008 (+0.05) | 0.105 |

Pooled: 92.1 % of `|b|²` (5.63 px²) is taken up by the camera and the
poses and 7.9 % stays in the residual. The pooled mean residual moves by
−0.003 px (0.109 → 0.106 px; the sign flip +0.004 px). The response is
linear: the symmetric part is 2–4 orders below the antisymmetric one, the
two backends agree to 3–4 figures, and the three solves end in one basin.
A first-order regression of `b` on the Jacobian of every free parameter
and pose reproduces the absorbed share to the fourth digit and the
parameter changes within a few per cent (10–25 % for `cx, cy`). On poses
alone it explains 72 %; on `cx, cy, fx, fy` and poses 91 %, but with a
different split (it flips `Δfx` and halves `Δfy`): the distortion and the
tilt take part of it. Per view: lateral translations up to 0.05 mm, along
the axis 0.04–0.08 mm, rotations ≤ 0.024°.

**Readings.**

- The bias is nearly a gauge, as derived: correcting it does not change
  the residual, which agrees with ringgrid's gradient-term on/off finding.
- The `fy` scale holds quantitatively. Predicted ≈ 4e-4 relative; measured
  `Δ(fy/fx)` +3.1 … +4.6e-4, the same sign on all six, 0.8–1.9 σ. This is
  the parameter it moves most.
- The `cy` prediction does not hold as stated. `Δcy` is −0.23 … +0.10 px
  with no common sign: the principal point trades with the poses, the
  distortion and the tilt, and only the full set fixes the split.
- The tilt moves ≤ 0.44 σ (≤ 0.031°). For geometric calibration on this
  rig the correction is not worth the accept path's change. It matters
  where the aspect ratio does (CAL-TILT-PUPIL) and when the blur itself
  is an observation (CAL-TILT-FOCUS).

**Pinned** by `blur_gradient_bias_is_absorbed_with_an_aspect_ratio_signature`
(`crates/vision-calibration/tests/planar_intrinsics_scheimpflug.rs`): an
exact Scheimpflug scene of the studied rig's geometry (720×540, `f` 1145,
`k1` −0.41, `k2` 0.2, τx −5°, 16 views at 0.17–0.33 m, 2418 points) with
the derived field `b = (k·κ²/fx)·π_xy·D` added (rms 0.075 px). Measured
there: 8e-5 of `|b|²` stays in the residual (asserted < 2e-3);
`Δ(fy/fx)` −4.26e-4 against the first-order −k·κ²·π_y²/fx² = −4.17e-4
(ratio 1.02, asserted within 15 %); tilt moves −0.006° (asserted
< 0.03°). The real data leave 6–10 % in the residual against 8e-5 here:
the derived field is smooth, the real per-marker bias also carries the
neighbourhood-plane scatter (**hypothesis**).

**Open.** (1) The study's pooled raw residual (mean 0.109, RMS 0.129 px)
is not the 0.137 px quoted from ringgrid's documents: a different solve or
residual definition; ringgrid's own harness on these captures decides it.
(2) **Hypothesis**: the raw `fy/fx` is 1.0074–1.0095 on all six, 20–50 σ
from square. Three candidates: the e-ink target's x and y scales differ
(display pixel pitch, row and column snapping;
[display-target-residual.md](display-target-residual.md)); the `d = c`
model absorbing Steger's aspect family for a tilt about a pixel axis
(0.85 % at `τ_d` = 5.2° would need `m_p ≈ 1.75`;
[scheimpflug-literature.md](scheimpflug-literature.md)); or non-square
pixels. The `fy/fx` of a printed, non-display target on the same rig, and
the datasheet pitch against tilt-from-focus's `pitch/m_p` = 5.29 µm
(`m_p ≈ 1.75` would need a 9.3 µm pitch), decide between them.

**The display candidate, checked** (measured 2026-11-22, `calib-bench run
--dataset <id>` per entry, default configs, `fy/fx` from the record's
intrinsics; σ not extracted). Untilted three-camera device on the same
kind of e-ink display, anti-aliased rendering:

| entries | target | `fy/fx`, cam0 / cam1 / cam2 | mean residual px |
|---|---|---|---|
| `rtv3s_rg_small_cam0..2` | ring grid | 1.00088 / 1.00083 / 1.00137 | 0.03 |
| `rtv3s_rg_large_cam0..2` | ring grid | 1.00095 / 1.00061 / 1.00140 | 0.03 |
| `rtv3s_pb_b_cam0..2` | PuzzleBoard | 1.00085 / 1.00096 / 1.00160 | — |
| `imx226_pb_cam0` | PuzzleBoard on the display, another camera | 0.99970 | — |
| `ipgs_cam1`, `ipgs_cam2` | precision print | 1.00011, 0.99981 | 0.034 |

Each camera repeats across the three display captures to about 3e-4, the
cameras on the precision print are square to 2e-4, and a fourth camera on
the display is square to 3e-4, so the three-camera device's +0.1 % is
mostly its own. So the display's x/y
scale, together with those cameras' own aspect, is at most +0.06 … +0.16 %:
it cannot carry the +0.74 … +0.95 % of the tilted cameras. About 0.6–0.85 %
is left to the tilted devices themselves, which leaves two candidates:
Steger's aspect family under the `d = c` model (0.7 % at `τ_d` = 5.2° is
`τ_s ≈ 8.5°`, `m_p ≈ 1.66`, a pitch of 8.8 µm by tilt-from-focus's
`pitch/m_p`), or non-square pixels on that sensor. The sensor's model name
(its pitch) decides: a pitch near 8.8 µm supports `m_p`, a square pitch far
from it does not. Caveats: the untilted device is a different camera and
lens, so this bounds the display, not the tilted sensor; and the display
captures compared are anti-aliased, the tilted ones aliased (snapping moves
points by a fraction of a display pixel and keeps the mean scale).

## ringgrid 0.19: marker blur and centre-covariance weighting

Measured 2026-12-04 (DETECT-RINGGRID-018 with UQ-RINGGRID-COV). ringgrid
0.19 reports, per photometric centre, the blur (σ, anisotropy), the
statistical centre covariance and the blur-gradient displacement `b`; the
library maps the blur to `Feature::blur` and, opt-in
(`detector.ringgrid.covariance`), weights each marker by
`center_error_cov() = Σ_stat + b bᵀ`. Correcting centres by `b` stays
rejected (above); `b` enters only as uncertainty.

**Method** (the study harness `ringgrid_weighting_study`, archived at the
git tag `archive/studies-2026-12`,
`crates/vision-calibration-bench/examples/ringgrid_weighting_study.rs`;
every real-data number of this section is from it).
Each private ring-grid entry's views are detected once per arm and dumped:
(a) ringgrid 0.16 as on main, (b) 0.19 unweighted, (c) 0.19 weighted (the
registry entry plus `covariance = {}`; same markers and positions as b).
Each dump is fitted by the seeded Scheimpflug route (BC5 + tilt, Huber 1;
for c the Huber scale is 1σ, for c3 3σ). The decision metric is held-out:
5 folds by image index, the route fitted to the other folds, each held-out
view's pose solved on its *sharp* markers only (blur σ < 1.5 px as b's
detector measured it; camera held, unweighted, Huber 1 px), and those
markers scored. "Common markers" are the sharp markers every arm detected;
each arm is scored against its own detected positions, so the a-vs-b
comparison mixes calibration and detector change, b-vs-c does not (same
positions). Plain arm a failed on cam0/4/5 (0, 1 and 0 usable views) and
ran on 5, 4 and 11 views for cam1–3.

**Measured** (`noise` σ̂₀ is the unit-weight factor of the weighted fit):

**scheimpflug_rig_ringgrid_cam0..5**

| cam | features a / b | mean px a / b / c | RMS px a / b / c | σ̂₀ c | held-out sharp RMS px, common markers a / b / c / c3 | n |
|---|---|---|---|---|---|---|
| 0 | 973 / 1760 | 0.136 / 0.178 / 0.197 | 0.158 / 0.209 / 0.268 | 1.79 | 0.0999 / 0.0976 / 0.0951 / 0.0945 | 532 |
| 1 | 900 / 1687 | 0.076 / 0.141 / 0.150 | 0.091 / 0.176 / 0.215 | 1.23 | 0.0539 / 0.0558 / 0.0515 / 0.0516 | 453 |
| 2 | 785 / 1717 | 0.102 / 0.156 / 0.175 | 0.120 / 0.187 / 0.244 | 1.41 | 0.0772 / 0.0772 / 0.0733 / 0.0732 | 480 |
| 3 | 944 / 1783 | 0.101 / 0.150 / 0.160 | 0.119 / 0.183 / 0.217 | 1.41 | 0.0699 / 0.0751 / 0.0667 / 0.0664 | 508 |
| 4 | 649 / 1565 | 0.131 / 0.169 / 0.188 | 0.149 / 0.198 / 0.254 | 1.61 | 0.0973 / 0.0938 / 0.0907 / 0.0906 | 437 |
| 5 | 670 / 1508 | 0.112 / 0.146 / 0.164 | 0.128 / 0.173 / 0.221 | 1.51 | 0.0866 / 0.0917 / 0.0861 / 0.0858 | 427 |

**tilted_coded_cam0..5**

| cam | features a / b | mean px a / b / c | RMS px a / b / c | σ̂₀ c | held-out sharp RMS px, common markers a / b / c / c3 | n |
|---|---|---|---|---|---|---|
| 0 | 1892 / 2629 | 0.104 / 0.133 / 0.149 | 0.120 / 0.160 / 0.203 | 1.51 | 0.0824 / 0.0849 / 0.0848 / 0.0838 | 889 |
| 1 | 1942 / 2572 | 0.079 / 0.117 / 0.121 | 0.098 / 0.147 / 0.173 | 1.16 | 0.0582 / 0.0629 / 0.0604 / 0.0596 | 849 |
| 2 | 1677 / 2523 | 0.101 / 0.152 / 0.170 | 0.117 / 0.187 / 0.253 | 1.44 | 0.0709 / 0.0738 / 0.0706 / 0.0703 | 837 |
| 3 | 1844 / 2532 | 0.095 / 0.126 / 0.137 | 0.113 / 0.157 / 0.196 | 1.33 | 0.0700 / 0.0724 / 0.0711 / 0.0701 | 878 |
| 4 | 1415 / 2393 | 0.110 / 0.146 / 0.165 | 0.123 / 0.176 / 0.228 | 1.56 | 0.0901 / 0.0880 / 0.0858 / 0.0857 | 810 |
| 5 | 1595 / 2337 | 0.090 / 0.116 / 0.128 | 0.104 / 0.142 / 0.177 | 1.41 | 0.0741 / 0.0801 / 0.0760 / 0.0757 | 813 |

**tilted_plain_cam0..5**

| cam | features a / b | mean px a / b / c | RMS px a / b / c | σ̂₀ c | held-out sharp RMS px, common markers a / b / c / c3 | n |
|---|---|---|---|---|---|---|
| 0 | — / 3232 | — / 0.126 / 0.132 | — / 0.152 / 0.196 | 2.04 | — / 0.0976 / 0.0956 / 0.0954 | 2265 |
| 1 | 2121 / 4130 | 0.130 / 0.070 / 0.072 | 0.172 / 0.087 / 0.098 | 1.43 | 0.0910 / 0.0431 / 0.0457 / 0.0466 | 1106 |
| 2 | 1443 / 4854 | 0.160 / 0.105 / 0.108 | 0.209 / 0.127 / 0.157 | 1.76 | 0.1102 / 0.0682 / 0.0729 / 0.0725 | 841 |
| 3 | 4299 / 5245 | 0.176 / 0.107 / 0.111 | 0.234 / 0.129 / 0.156 | 1.88 | 0.0932 / 0.0675 / 0.0678 / 0.0681 | 2342 |
| 4 | — / 4383 | — / 0.160 / 0.171 | — / 0.187 / 0.237 | 2.35 | — / 0.1119 / 0.1104 / 0.1104 | 2998 |
| 5 | — / 3731 | — / 0.122 / 0.128 | — / 0.147 / 0.180 | 2.18 | — / 0.0920 / 0.0905 / 0.0904 | 2580 |


Coded-vs-plain intrinsics agreement (tilted_coded_camK against
tilted_plain_camK, same six cameras, separate captures; z =
Δ/√(σ_coded² + σ_plain²), σ the stated σ, view-scatter-inflated):

| param | RMS Δ b | RMS Δ c | c / b | RMS z b | RMS z c | RMS z c3 |
|---|---:|---:|---:|---:|---:|---:|
| fx px | 1.81 | 1.39 | 0.77 | 0.63 | 0.74 | 0.66 |
| fy px | 1.58 | 1.20 | 0.76 | 0.56 | 0.67 | 0.57 |
| cx px | 2.31 | 1.54 | 0.67 | 1.55 | 1.39 | 1.30 |
| cy px | 1.31 | 0.85 | 0.65 | 1.33 | 1.58 | 1.14 |
| k1 | 0.0062 | 0.0048 | 0.77 | 1.07 | 1.54 | 1.38 |
| k2 | 0.042 | 0.025 | 0.59 | 1.00 | 1.20 | 1.15 |
| tilt_x rad | 0.0017 | 0.0008 | 0.48 | 0.97 | 0.61 | 0.50 |
| tilt_y rad | 0.0011 | 0.0007 | 0.64 | 1.27 | 1.03 | 0.92 |
| pooled z | | | | 1.09 | 1.15 | 1.00 |

Arm a has three camera pairs only (pooled z 2.14).

**Readings.**

- *Measured.* The bump alone (b) adds 1.3–2.4× markers on the tilted
  coded and Scheimpflug-rig captures (the defocused rows), lets the plain
  board run on all six cameras (11–19 of 20 views; 0.16: 0–11), and raises
  the fitted mean residual by 29–87 % on the coded entries, since the added
  markers are the blurred ones. On the untilted entries
  (`rtv3s_rg_*`, `ipgs_*`) markers rise 5–64 % and the mean residual
  moves by −0.008 … +0.008 px.
- *Measured.* On held-out sharp markers b is within ±0.008 px of a on
  every coded camera, worse on 8 of 12 (by up to 0.006 px), confounded by
  the detector change; on the plain cameras a ran on 4–11 views and b
  beats it by 0.025–0.048 px.
- *Measured.* Weighting (c against b, identical positions) lowers the
  held-out sharp RMS on all 12 coded and Scheimpflug-rig cameras (by
  0.0001–0.0084 px, median 0.003 px) and on 4 of 6 plain ones (worse on
  plain cam1, +0.0026, and cam2, +0.0047). It reduces the coded–plain
  disagreement on every parameter, by 23–52 %.
- *Measured.* The weighted fit's stated σ is about a third smaller and
  about as honest against the coded–plain scatter (pooled z 1.15 against
  1.09; 1.00 with Huber 3σ). σ̂₀ is 1.2–2.4: the detector's covariance is
  short by that factor on these captures, and the view scatter (3–24)
  still dominates the stated σ.
- *Measured.* The weighting reaches the rig and hand-eye solves: the
  `tilted_coded_he_eih`, `tilted_plain_he_eih`, `rtv3s_rg_small` and
  `ipgs_rig` results change between b and c with identical positions.
  The laser rig shares the observation path; no private ring-grid laser
  entry exists to measure it.
- *Hypothesis.* The weighted gain comes from down-weighting the markers
  whose `b` is large (blur gradient); a run with `Σ_stat` alone against
  `Σ_stat + b bᵀ` decides it.
- *Hypothesis.* σ̂₀ > 1 is the per-image σ offset and the unmodelled
  print/display error of the e-ink target, not a mis-scaled detector
  covariance; the same weighting on a precision-print capture with a
  tilted camera decides it.

**Decision.** The weighting ships opt-in (default off, as for corners):
it improves held-out accuracy on the tilted coded captures but not on
every plain one, and the evidence is one rig family. Ellipse centres move
with the bump too (`tilted_coded_ell_cam0`, `_cam3`: markers 1743 → 2811,
1731 → 2771; mean 0.389 → 0.448, 0.340 → 0.397 px). Reopen the default
with a second tilted capture family. The accept baselines of
`scheimpflug_rig_ringgrid_cam*` fail with the bump (counts 649–973 →
1508–1783, mean +29 … +87 %); they are not re-frozen here.

**Pinned** by
`crates/vision-calibration-pipeline/tests/dataset_ringgrid_covariance.rs`:
a rendered ring-grid calibration whose manifest asks for the covariance
reports σ̂₀ (fails without the feature), ellipse centres with the
covariance fail before detection, and a heteroscedastic Monte Carlo
(blur-dependent covariance across the field, 500 runs, `#[ignore]`,
in `scripts/uncertainty_gates.py`) where the stated σ of fx, fy, cx, cy,
k1, k2 is within 10 % of the scatter, mean σ̂₀ within 3 % of 1, and the
weighted RMSE below the uniform one on every parameter (measured at 2000
runs: σ ratios 1.00–1.02, σ̂₀ 0.993, weighted/uniform RMSE 0.56–0.83).

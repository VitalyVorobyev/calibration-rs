# Ring-grid centres — proof pack

Family: coded and plain ring-grid targets (detector
`vision_calibration_detect::RinggridDetector`, wrapping the external
`ringgrid` crate), on the seeded Scheimpflug route and every planar
workflow. Diagnostic module `crates/vision-calibration-bench/src/ringgrid_bias.rs`.
Dev-facing; private datasets by registry id, aggregate numbers only. What
the target itself adds (display offsets, cover, blur shift) and the current
accuracy table are in [display-targets.md](display-targets.md).

**Findings.** The projective ellipse-centre bias is removed inside the
detector; the pipeline applies no correction. The blur-gradient bias of
photometric centres is nearly a gauge of the calibration. The ring-grid
floor on the studied tilted rig was per-detection localization scatter under
defocus blur. Weighting by the detector's centre covariance ships opt-in.
On strongly distorting lenses, ring centres found without a camera model
are pulled towards the principal point, more so for larger rings; the
opt-in second pass through the calibrated lens removes most of the pull.

The first three sections were measured on `scheimpflug_rig_ringgrid_cam0..5`,
a superseded capture (its target was not pixel-aligned and its metric scale
was declared wrong, [display-targets.md](display-targets.md)): the pixel
results below stand; its metric quantities are left out, and its fit
baselines were removed.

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

## Closed-form magnitude (measured, `ringgrid` 0.7)

`ringgrid_bias.rs` holds the conic-centre math (`circle_conic`,
`project_conic`, `conic_center`, `predicted_center_bias`); `diagnose`
evaluates it per view and marker from an exported model and pose, with the
no-distortion homography. Predicted single-conic (outer-edge) bias:

| camera | n_obs | bias mean | median | p95 | max (px) |
|--------|------:|----------:|-------:|----:|---------:|
| cam0 | 1196 | 0.107 | 0.090 | 0.273 | 0.420 |
| cam1 | 1041 | 0.109 | 0.092 | 0.294 | 0.434 |
| cam2 |  576 | 0.094 | 0.092 | 0.154 | 0.241 |
| cam3 | 1193 | 0.114 | 0.099 | 0.300 | 0.452 |
| cam4 |  746 | 0.091 | 0.089 | 0.159 | 0.232 |
| cam5 |  572 | 0.084 | 0.087 | 0.135 | 0.155 |

About 0.09 px mean: the outer radius is about 17 px, but the board plane is
only mildly foreshortened.

## Why the pipeline applies no correction

The detector's default `CircleRefinementMethod::ProjectiveCenter` fits the
inner and outer edge conics and recovers their common projected centre with
an intrinsics-free two-conic pencil (Wang et al. 2019), exact under a
homography: it cancels exactly the offset above, for perspective and
Scheimpflug tilt alike. A model-based re-correction would double-correct
or reproduce it (its only remainder is the second-order distortion term).
The conic-centre math ships as a tested diagnostic, not a pipeline stage.

**Evidence** (measured): `diagnose` regresses the residual `r = observed −
projected` on the predicted bias `b`; naive ellipse centres would give a
coefficient ≈ +1.

| camera | residual mean | median | p95 | max (px) | resid/bias coeff | mean cos(r, b) | corr(bias, radius) |
|--------|-------------:|-------:|----:|---------:|-----------------:|---------:|-------------------:|
| cam0 | 0.460 | 0.361 | 1.084 | 6.270 | −0.035 | 0.019 | −0.027 |
| cam1 | 0.501 | 0.347 | 1.292 | 5.616 | +0.086 | −0.021 | +0.055 |
| cam2 | 0.485 | 0.366 | 1.325 | 5.165 | +0.003 | 0.048 | +0.065 |
| cam3 | 0.463 | 0.355 | 1.050 | 7.189 | −0.031 | 0.030 | −0.011 |
| cam4 | 0.425 | 0.350 | 0.993 | 3.563 | +0.023 | 0.086 | −0.017 |
| cam5 | 0.487 | 0.410 | 1.092 | 2.985 | −0.104 | 0.065 | +0.053 |

The residual means match the `calib-bench accept` per-camera means of the
same run to three decimals. The coefficient (|·| ≤ 0.104) and the cosine
(|·| ≤ 0.086) are ≈ 0: the projective bias is absent from the residual.
Pinned by `conic_center_matches_sampled_ellipse_fit`,
`bias_is_nonzero_and_equals_center_minus_projection`,
`affine_homography_has_no_bias`; the `#[ignore]`d `diagnose_private_ringgrid`
reproduces the tables from the private dataset under `--features tier-b`.

## What the floor was made of (edge-based centres)

With edge-based centres the six cameras floored at about 0.46 px mean
reprojection (their fit baselines, since removed, 0.42–0.51 px per
camera), about 0.19 px above the PuzzleBoard sibling `scheimpflug_rig_ref`
(about 0.27 px); the projective bias (0.09 px, removed by the detector)
could not explain that gap.

`calib-bench diagnose floor --dataset scheimpflug_rig_ringgrid_cam0 …
cam5` (`floor.rs`, `--features tier-b`): per view a quartic of the board
position fitted to each image coordinate, outliers rejected, scaled for the
degrees of freedom — calibration-free; a camera model is a smooth map and
cannot absorb what it leaves. 5422 inlier detections, 79 views (measured):

| quantity | value |
|----------|-------|
| smooth-fit (quartic) RMS / median per camera | 0.33–0.44 / 0.22–0.30 px (pooled 0.39 / 0.26) |
| cubic RMS (convergence check) | 0.37–0.52 px (pooled 0.44) |
| calibrated RMS / median on the same points | 0.47–0.62 / 0.31–0.36 px (pooled 0.54 / 0.34) |
| smooth systematic gap, `sqrt(calib² − smooth²)` | 0.31–0.45 px |
| per-marker repeatable part (board frame) | 4.4 % of the variance |
| split-half correlation of marker offsets | 0.29 |
| neighbour correlation of fit residuals | −0.20 … 0 (the fit itself induces ≈ −0.1) |
| σ_u / σ_v, radial / tangential | 0.27 / 0.28, 0.28 / 0.27 px: isotropic |
| camera-fixed field (6×4 cells), variance explained | 3–10 %, cell means ≤ 0.2 px |
| board-fixed field per camera / pooled | 2–9 % / 1.7 % |
| per-view mean vector | none (noise-corrected variance ≤ 0) |

Most of the error was per-detection scatter, isotropic and uncorrelated
between neighbours; only ≈ 4 % repeated per board point (the cross-camera
correlation of those offsets must be taken in the board frame, which
`diagnose floor` now does: [display-targets.md](display-targets.md)); the
camera-fixed field a few per cent. The detector's documentation reports
≈ 0.28 px centre error at 3 px blur against ≈ 0.05 px sharp, which matched
the measured 0.27 px per axis. Lower floors needed a detector change: the
photometric centre method that followed takes the per-camera intrinsics on
this capture from 0.637 to 0.142 px pooled RMS
([display-targets.md](display-targets.md)), and reaches the calibration-free
floor on the untilted captures.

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

**Measured** (4921 observations, 110 views; "/σ" over the raw solve's
stated σ):

| camera | median / p95 \|b\| px | fy/fx raw | Δ(fy/fx) | /σ | Δfy px | Δcy px | Δτx ° (/σ) | share of \|b\|² left in the residual |
|---|---|---:|---:|---:|---:|---:|---|---:|
| cam0 | 0.020 / 0.068 | 1.00808 | +3.5e-4 | +1.91 | +0.62 | +0.10 | +0.028 (+0.44) | 0.067 |
| cam1 | 0.025 / 0.090 | 1.00913 | +4.5e-4 | +1.69 | +0.67 | −0.15 | +0.029 (+0.36) | 0.082 |
| cam2 | 0.017 / 0.086 | 1.00744 | +4.6e-4 | +1.18 | +0.62 | −0.14 | +0.026 (+0.20) | 0.091 |
| cam3 | 0.020 / 0.062 | 1.00886 | +3.1e-4 | +0.90 | +0.63 | −0.08 | +0.031 (+0.25) | 0.061 |
| cam4 | 0.011 / 0.047 | 1.00760 | +3.5e-4 | +1.47 | +0.65 | −0.23 | +0.011 (+0.14) | 0.088 |
| cam5 | 0.014 / 0.060 | 1.00948 | +3.7e-4 | +0.76 | +0.36 | −0.21 | +0.008 (+0.05) | 0.105 |

Pooled: 92.1 % of `|b|²` is taken up by the camera and the poses, 7.9 %
stays in the residual; the pooled mean residual moves by −0.003 px (0.109 →
0.106; the sign flip +0.004). The response is linear (symmetric part 2–4
orders below), the backends agree to 3–4 figures, the three solves end in
one basin. A first-order regression of `b` on the Jacobian of every free
parameter reproduces the absorbed share to the fourth digit; on poses alone
it explains 72 %, on `cx, cy, fx, fy` and poses 91 % with a different split
(the distortion and the tilt take part of it). Per view the rotations
move by ≤ 0.024°.

- **Nearly a gauge**, as derived: correcting it does not change the
  residual (ringgrid's gradient-term on/off finding agrees).
- **The `fy` scale holds quantitatively**: predicted ≈ 4e-4 relative,
  measured `Δ(fy/fx)` +3.1 … +4.6e-4, same sign on all six, 0.8–1.9σ.
- **The `cy` prediction does not hold as stated**: `Δcy` −0.23 … +0.10 px,
  no common sign (it trades with poses, distortion and tilt).
- **The tilt moves ≤ 0.44σ** (≤ 0.031°): for geometric calibration the
  correction is not worth an accept-path change. It matters where the
  aspect ratio does (CAL-TILT-PUPIL) and where the blur is an observation
  (CAL-TILT-FOCUS).

**Pinned** by `blur_gradient_bias_is_absorbed_with_an_aspect_ratio_signature`
(`crates/vision-calibration/tests/planar_intrinsics_scheimpflug.rs`): an
exact Scheimpflug scene of the rig's geometry (720×540, `f` 1145, `k1`
−0.41, `k2` 0.2, τx −5°, 16 views, 2418 points) with the derived field `b =
(k·κ²/fx)·π_xy·D` added (0.075 px RMS): 8e-5 of `|b|²` stays in the
residual (asserted < 2e-3); `Δ(fy/fx)` −4.26e-4 against the first-order
−4.17e-4 (asserted within 15 %); tilt −0.006° (asserted < 0.03°). The real
data leave 6–10 % in the residual: the real per-marker bias also carries the
neighbourhood-plane scatter (hypothesis).

## The display candidate, checked

The raw `fy/fx` of the six tilted cameras is 1.0074–1.0095, 20–50σ from
square. Is it the e-ink display's x/y scale? Measured (`calib-bench run
--dataset <id>`, default configs, `fy/fx` from the record; σ not extracted)
on an untilted three-camera device and the same kind of display,
anti-aliased rendering:

| entries | target | `fy/fx`, cam0 / cam1 / cam2 | mean residual px |
|---|---|---|---|
| `rtv3s_rg_small_cam0..2` | ring grid | 1.00088 / 1.00083 / 1.00137 | 0.03 |
| `rtv3s_rg_large_cam0..2` | ring grid | 1.00095 / 1.00061 / 1.00140 | 0.03 |
| `rtv3s_pb_b_cam0..2` | PuzzleBoard | 1.00085 / 1.00096 / 1.00160 | — |
| `imx226_pb_cam0` | PuzzleBoard on the display, another camera | 0.99970 | — |
| `ipgs_cam1`, `ipgs_cam2` | precision print | 1.00011, 0.99981 | 0.034 |

Each camera repeats across the three display captures to about 3e-4; the
precision-print cameras are square to 2e-4 and a fourth camera on the
display to 3e-4, so the three-camera device's +0.1 % is mostly its own. The
display's x/y scale (with those cameras' own aspect) is at most
+0.06 … +0.16 %: it cannot carry the tilted cameras' +0.74 … +0.95 %. The
rest, about 0.6–0.85 %, belongs to the tilted devices: Steger's aspect
family under the `d = c` model (a pupil magnification `m_p` of 1.67–1.90 by
the aspect law, against 2.30 by the focus tilt's size — the open `m_p`
conflict of [tilt-from-focus.md](tilt-from-focus.md)), the blur-gradient
bias above (+3.1 … +4.6e-4), or non-square pixels. Caveats: the untilted
device is another camera and lens, so this bounds the display, not the
tilted sensor; and those display captures are anti-aliased, the tilted ones
were aliased.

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
Arms per private ring-grid entry: (a) ringgrid 0.16, (b) 0.19 unweighted,
(c) 0.19 weighted (same markers and positions as b); each fitted by the
seeded Scheimpflug route (Huber 1; for c the Huber scale is 1σ, c3 3σ).
Decision metric: held-out, 5 folds by image, each held-out view's pose
solved on its *sharp* markers only (σ < 1.5 px, camera held, unweighted),
those markers scored; "common markers" are the sharp markers every arm
detected. a-vs-b mixes calibration and detector change, b-vs-c does not.
Arm a failed on `scheimpflug_rig_ringgrid` cam0/4/5 and ran on 5, 4 and 11
views for cam1–3. σ̂₀ is the weighted fit's unit-weight factor (measured):

| entries, cam | features a / b | mean px a / b / c | RMS px a / b / c | σ̂₀ c | held-out sharp RMS px, common markers a / b / c / c3 | n |
|---|---|---|---|---|---|---|
| `scheimpflug_rig_ringgrid` 0 | 973 / 1760 | 0.136 / 0.178 / 0.197 | 0.158 / 0.209 / 0.268 | 1.79 | 0.0999 / 0.0976 / 0.0951 / 0.0945 | 532 |
| 1 | 900 / 1687 | 0.076 / 0.141 / 0.150 | 0.091 / 0.176 / 0.215 | 1.23 | 0.0539 / 0.0558 / 0.0515 / 0.0516 | 453 |
| 2 | 785 / 1717 | 0.102 / 0.156 / 0.175 | 0.120 / 0.187 / 0.244 | 1.41 | 0.0772 / 0.0772 / 0.0733 / 0.0732 | 480 |
| 3 | 944 / 1783 | 0.101 / 0.150 / 0.160 | 0.119 / 0.183 / 0.217 | 1.41 | 0.0699 / 0.0751 / 0.0667 / 0.0664 | 508 |
| 4 | 649 / 1565 | 0.131 / 0.169 / 0.188 | 0.149 / 0.198 / 0.254 | 1.61 | 0.0973 / 0.0938 / 0.0907 / 0.0906 | 437 |
| 5 | 670 / 1508 | 0.112 / 0.146 / 0.164 | 0.128 / 0.173 / 0.221 | 1.51 | 0.0866 / 0.0917 / 0.0861 / 0.0858 | 427 |
| `tilted_coded` 0 | 1892 / 2629 | 0.104 / 0.133 / 0.149 | 0.120 / 0.160 / 0.203 | 1.51 | 0.0824 / 0.0849 / 0.0848 / 0.0838 | 889 |
| 1 | 1942 / 2572 | 0.079 / 0.117 / 0.121 | 0.098 / 0.147 / 0.173 | 1.16 | 0.0582 / 0.0629 / 0.0604 / 0.0596 | 849 |
| 2 | 1677 / 2523 | 0.101 / 0.152 / 0.170 | 0.117 / 0.187 / 0.253 | 1.44 | 0.0709 / 0.0738 / 0.0706 / 0.0703 | 837 |
| 3 | 1844 / 2532 | 0.095 / 0.126 / 0.137 | 0.113 / 0.157 / 0.196 | 1.33 | 0.0700 / 0.0724 / 0.0711 / 0.0701 | 878 |
| 4 | 1415 / 2393 | 0.110 / 0.146 / 0.165 | 0.123 / 0.176 / 0.228 | 1.56 | 0.0901 / 0.0880 / 0.0858 / 0.0857 | 810 |
| 5 | 1595 / 2337 | 0.090 / 0.116 / 0.128 | 0.104 / 0.142 / 0.177 | 1.41 | 0.0741 / 0.0801 / 0.0760 / 0.0757 | 813 |
| `tilted_plain` 0 | — / 3232 | — / 0.126 / 0.132 | — / 0.152 / 0.196 | 2.04 | — / 0.0976 / 0.0956 / 0.0954 | 2265 |
| 1 | 2121 / 4130 | 0.130 / 0.070 / 0.072 | 0.172 / 0.087 / 0.098 | 1.43 | 0.0910 / 0.0431 / 0.0457 / 0.0466 | 1106 |
| 2 | 1443 / 4854 | 0.160 / 0.105 / 0.108 | 0.209 / 0.127 / 0.157 | 1.76 | 0.1102 / 0.0682 / 0.0729 / 0.0725 | 841 |
| 3 | 4299 / 5245 | 0.176 / 0.107 / 0.111 | 0.234 / 0.129 / 0.156 | 1.88 | 0.0932 / 0.0675 / 0.0678 / 0.0681 | 2342 |
| 4 | — / 4383 | — / 0.160 / 0.171 | — / 0.187 / 0.237 | 2.35 | — / 0.1119 / 0.1104 / 0.1104 | 2998 |
| 5 | — / 3731 | — / 0.122 / 0.128 | — / 0.147 / 0.180 | 2.18 | — / 0.0920 / 0.0905 / 0.0904 | 2580 |

Coded-vs-plain intrinsics agreement (`tilted_coded_camK` against
`tilted_plain_camK`, same cameras, separate captures; `z =
Δ/√(σ_coded² + σ_plain²)`, σ view-scatter-inflated):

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

(Arm a has three camera pairs only, pooled z 2.14.)

- *Measured.* The bump alone (b) adds 1.3–2.4× markers on the defocused
  tilted captures, lets the plain board run on all six cameras (11–19 of 20
  views; 0.16: 0–11), and raises the fitted mean by 29–87 % on the coded
  entries (the added markers are the blurred ones). On the untilted entries
  (`rtv3s_rg_*`, `ipgs_*`) markers rise 5–64 % and the mean moves by
  −0.008 … +0.008 px.
- *Measured.* On held-out sharp markers b is within ±0.008 px of a on every
  coded camera (confounded by the detector change); on the plain cameras a
  ran on 4–11 views and b beats it by 0.025–0.048 px.
- *Measured.* Weighting (c against b) lowers the held-out sharp RMS on all
  12 coded and Scheimpflug-rig cameras (0.0001–0.0084 px, median 0.003) and
  on 4 of 6 plain ones (worse on cam1 +0.0026, cam2 +0.0047), and reduces
  the coded–plain disagreement on every parameter by 23–52 %.
- *Measured.* The weighted stated σ is about a third smaller and about as
  honest against the coded–plain scatter (pooled z 1.15 against 1.09; 1.00
  with Huber 3σ). σ̂₀ is 1.2–2.4: the detector's covariance is short by
  that factor here, and the view scatter (3–24) still dominates.
- *Measured.* The weighting reaches the rig and hand-eye solves
  (`tilted_coded_he_eih`, `tilted_plain_he_eih`, `rtv3s_rg_small`,
  `ipgs_rig` change between b and c). No private ring-grid laser entry
  exists to measure the laser rig.
- Ellipse centres move with the bump too (`tilted_coded_ell_cam0`,
  `_cam3`: markers 1743 → 2811, 1731 → 2771; mean 0.389 → 0.448, 0.340 →
  0.397 px).

**Decision.** The weighting ships opt-in (default off, as for corners): it
improves held-out accuracy on the tilted coded captures but not on every
plain one, and the evidence is one rig family; with cover and blur shift on
it trades sharp against all-point accuracy
([display-targets.md](display-targets.md), § Tilted captures). Reopen the
default with a second tilted capture family (UQ-RINGGRID-WEIGHT-DEFAULT).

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
rendering artefacts), Brown–Conrady `k1 ≈ −0.36`; reported here, not re-run
by a harness in this repository:

| ring outer radius in the image | centre error RMS px |
|---|---|
| ~40 px | 0.088 |
| ~26 px | 0.040 |
| ~18 px | ~0.024 |
| ~40 px, distortion set to zero | 0.004 |

- The error is image-radial, towards the principal point: mean −0.07 px,
  from −0.02 px near the principal point to −0.12 px at the image edge, and
  it grows with the ring's size.
- In an 8-view, three-camera eye-to-hand calibration it becomes ~0.25–0.33
  mm of hand-eye translation error and +0.4–0.8 px of focal length, while
  the reprojection RMS stays at 0.018 px: the fit absorbs it. More views or
  a second sphere radius for the views reduce the noise-driven error,
  not this bias.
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
single-scale pass. On one view the adaptive detection found 40 markers,
the single-scale pass at a prior spanning the measured diameters 19, and the
mapped detection seeded by it 22. The wrapper therefore runs the mapped
detection at the measured range and at ringgrid's two-tier bracket around
the median diameter and merges by board position: 41 (ellipse) and 44
(photometric) markers on that view.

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

*Measured* on the three-camera eye-to-hand captures (`rtv3s_rg_small`,
`rtv3s_rg_large` and their `_ell` ellipse-centre twins; Brown–Conrady
`k1` −0.34 to −0.37 on all three cameras; registry configs, one pass
against two; measured with the image-frame priors only and before the
merge checks and the first-pass quality gate were added, not re-run
since):

| entry | centres | features 1 → 2 | radial shift of common centres px | common-feature RMS px | max \|Δfx\| px | Δt `rig_se3_base` mm |
|---|---|---:|---:|---:|---:|---:|
| `rtv3s_rg_small` | photometric | 2945 → 3150 | +0.021 to +0.025 | 0.087–0.124 → 0.089–0.125 | 1.7 | 0.14 |
| `rtv3s_rg_large` | photometric | 1241 → 1274 | +0.046 to +0.054 | 0.084–0.118 → 0.085–0.115 | 1.1 | 0.12 |
| `rtv3s_rg_small_ell` | ellipse | 2901 → 3039 | +0.039 to +0.041 | 0.099–0.143 → 0.098–0.138 | 1.0 | 0.07 |
| `rtv3s_rg_large_ell` | ellipse | 1234 → 1247 | +0.067 to +0.073 | 0.093–0.128 → 0.092–0.127 | 0.8 | 0.16 |

- The second pass moves every camera's centres outward (the per-camera
  mean of the shift's component away from the principal point), twice as
  much on the larger rings: the sign and size of the predicted pull.
- It finds 1–7 % more markers.
- On the features both passes keep, the reprojection RMS changes by
  −9 % to +3 %: no ground truth separates "less biased" from "fits
  worse" on these captures. The focal lengths move by up to 1.7 px and the
  camera-to-base translation by 0.07–0.16 mm.
- On a lens without strong distortion (`ipgs_cam1`, planar, 28 views) the
  pass is neutral: centres move 0.001 px, the common-feature RMS 0.0496 →
  0.0498 px, 5197 → 5178 features; the run takes 2.1× as long.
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
DETECT-RING-PROBE-CACHE). The 2.1× of `ipgs_cam1` above is the earlier
revision's.

### Ground-truth validation

Backlog DETECT-RING-DISTORTION-REAL. *Measured* with etendue's replay of
real calibration cells, truth known: the real cells' poses and lenses, with
synthetic pixels. Two kinds of pixels were measured: ideal analytic images
first (§ Ideal analytic images, below), then the replay's Blender renders
(§ Rendered images). The rendered images confirm the gain in the
detections, the intrinsics and the hand-eye translation, and **do not
reproduce the ideal images' hand-eye rotation result**.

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

(a) and (b) agree to within 2 features, so the detector-stack update
contributes nothing; the gain is the option's. Each table is (b) → (c),
errors against the truth:

**Three-camera rig** (eye-to-hand, 8 views × 3 cameras, coded hex ring
grid, Brown–Conrady); no camera fell back on either target.

| quantity | large rings (outer radius ≈ 20 px) | small rings (≈ 13 px) |
|---|---|---|
| features (of 1462 / 3360) | 1220 → 1289 | 3003 → 3151 |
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

**Six-camera tilted rig**: eye-in-hand, 20 views × 6 cameras, coded ring
grid, Scheimpflug sensors.

- This is the first exercise of the tilted-sensor lens map beyond its unit
  tests. All six cameras were re-detected and none fell back.
- Both arms run without `target.blur_shift`, which the library rightly
  refuses on images whose blur does not vary.

| quantity | off → on |
|---|---|
| features (of 25217) | 21345 → 23043 |
| detections vs truth, RMS px | 0.057–0.060 → 0.012–0.013 |
| radial mean px | −0.046…−0.048 → ≈ −0.010 |
| reprojection RMS px | 0.0071 → 0.0036 |
| fx/fy, worst px | 0.436 → 0.061 |
| cx/cy, worst px | 0.150 → 0.042 |
| tilt, worst | 0.0039° → 0.0020° |
| hand-eye | 0.075 mm, 0.0069° → 0.016 mm, 0.0017° |

- **Every calibrated quantity moves towards the truth** on all three cases.
- **What remains** is a radial pull of about −0.019 px at ≈ 20 px rings
  and −0.009 px at ≈ 13 px, against −0.08 px on the synthetic 30–45 px
  rings above. That is consistent with a pull growing roughly as the
  square of the ring radius, and with ringgrid's photometric local map as
  its source (DETECT-RING-MAPPED-PHOTOMETRIC); it is not shown to be that.
- **Cost seen there.** This is indicative only: the machine was heavily
  loaded by other builds.
  - The three-camera runs took 5–6× the wall time of the plain run.
  - The six-camera run's mapped pass took 2204 s for 120 images, at about
    one core.
  - Both passes detect a run's images one after another (the dataset
    runner's converters loop over the images, and `ringgrid` has no
    internal parallelism). The second pass is not less parallel than the
    first; it makes five detections per image (the plain probe and four
    through the lens) where the first makes one.

#### Rendered images

*Measured* downstream, on etendue's Blender-rendered replays: 256 samples
per pixel, the real cells' poses and lenses, rendered pixels with ground
truth. Three runs, each option off → on, errors against the truth:

- a three-camera rig, eye-to-hand, 8 views, with large and with small
  rings (two runs);
- a six-camera tilted rig, eye-in-hand, 20 views.

| quantity | three-camera, large rings | three-camera, small rings | six-camera tilted |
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
  which with few views (8 here) the pull's removal can move either way.
- **Run time**, measured downstream: 3.7–5.4× the plain run.

## Open questions

- The study's pooled raw residual (mean 0.109, RMS 0.129 px) is not the
  0.137 px quoted from ringgrid's documents: a different solve or residual
  definition; ringgrid's own harness on these captures decides it.
- The tilted cameras' `fy/fx` excess (above): the sensor's pixel pitch and
  aspect from its datasheet, and the `fy/fx` of a printed target on the
  same rig, decide between the pupil magnification and non-square pixels.
- *Hypothesis.* The weighted gain comes from down-weighting markers whose
  `b` is large; a run with `Σ_stat` alone against `Σ_stat + b bᵀ` decides
  it.
- *Hypothesis.* σ̂₀ > 1 is the per-image σ offset and the unmodelled
  print/display error of the e-ink target, not a mis-scaled detector
  covariance; the same weighting on a precision-print capture with a
  tilted camera decides it.
- Whether the stated centre σ can be made honest per blur bin (it is 3×
  short on sharp markers, [display-targets.md](display-targets.md)).
- ringgrid's `local_map` rustdoc calls the map "exact" without a mapper;
  that holds only without lens distortion, and its `DetectedMarker` /
  `PixelMapper` docs imply photometric centres are fitted in the working
  frame (doc fixes in the external crate; backlog DETECT-RING-LOCALMAP-DOC).
- A multi-scale mapped detection in ringgrid would replace the wrapper's
  priors and merge (§ Strong lens distortion).

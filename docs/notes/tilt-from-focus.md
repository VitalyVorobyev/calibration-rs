# Tilt from focus — what marker blur says about the Scheimpflug tilt

Family: single-camera intrinsics on a tilted sensor
([scheimpflug.md](scheimpflug.md)). The library determines the tilt only
through lens distortion: without it a tilted pinhole is a rotated plain
pinhole, `K·H(τ) = K'(τ)·R(τ)`. Focus is tied to the lens axis too. This
note derives what each marker's blur says about the lens, tests it on exact
synthetic optics and on private captures of a tilted rig (not published,
conclusions in words), and states what the focus tilt is good for: an
independent check, not a prior or a replacement. Dev-facing. Published
precedents, Steger's `d` as a route to `m_p`, and the depth-of-field wedge
are in [scheimpflug-literature.md](scheimpflug-literature.md).

**Derived** marks algebra (pinned by a test where it says so),
**measured** a number a harness or test prints, **hypothesis** what neither
shows.

**Harnesses.** The study harness `scheimpflug_model_study` (archived at the
git tag `archive/studies-2026-12`,
`crates/vision-calibration-bench/examples/scheimpflug_model_study/`):
`focus.rs` (model, fit, inversion, the exact paraxial thick lens),
`focus_study.rs` (`--parts focus` real data, `--parts focussweep`
synthetic), `centroid.rs` (`--parts centroid`, the signed-defocus test).
The study harness `tilt_focus_study` (archived at the git tag
`archive/studies-2026-12`,
`crates/vision-calibration-bench/examples/tilt_focus_study.rs`; parts
`focus`, `policies`) for the captures of two patterns. On main the pipeline's
`analysis::focus` tests (`recovers_the_plane_from_the_thick_lens`,
`focus_tilt_is_the_thick_lens_tilt` and those named under *In the library*)
check the thick-lens relations end to end; the `focus.rs` tests named below
are archived with the harness.

```text
git checkout archive/studies-2026-12
cargo run --release -p vision-calibration-bench --features tier-b \
    --example scheimpflug_model_study -- \
    --registry <registry.json> \
    --out <dir> --parts focus,centroid <dataset-id>...
cargo run … -- --registry <any> --out <dir> --parts focussweep --draws 40
```

## Short answers

1. **The relation** (derived). In the frame of the plain pinhole `K'` (`z`
   the sensor normal), a marker at `X = z·(x, y, 1)` has blur `σ² = σ0² +
   κ²·(1/z − π·(x, y, 1))²`, `π·X = 1` the plane of sharp focus (PoF), `κ =
   D·f'/4` (`D` the entrance pupil, `f'` in px). The lens axis is `a ∝ π +
   e_z/v0`, `v0 = f'·pitch`: the tilt **direction** needs no metric datum,
   its **size** needs the pixel pitch and, for a thick lens, the pupil
   magnification `m_p`; the comparison with the distortion route fixes
   `pitch/m_p`, not the pitch. Exactly (first order in the pupil size) the
   pupil lies square to the camera's `e_z`, not to the sensor normal:
   `σ_geo = (D/4)·|1 − π·X|/(e_z·X)·‖J_c‖`, a factor
   `‖J_c‖·(n·X)/(e_z·X)/f'` on `κ` (0.99–1.01 across the image at 5°,
   0.97–1.05 at 11.5° × 5.7°). The library carries it.
2. **Synthetic** (measured): from exact thick-lens blur the tilt comes back
   with ≤ 0.01° bias and 0.013° scatter at the studied settings (≤ 0.09° at
   15°), robust to magnification, base blur, PSF combination and depth
   range; it fails only when the depth of field covers the scene (f/16),
   and the implied pitch is `pitch/m_p` to 0.3 %.
3. **Real data** (private captures): the 5-parameter model explains most of
   the blur variance; the plane and the tilt's sign agree with the distortion
   route on every camera; the **size** matches at one `m_p` up to a spread
   between units; the **direction** differs per unit by a stable azimuth, the
   same on different patterns; the scale-free aspect law gives another `m_p`,
   a conflict.
4. **Verdict**: blur determines the PoF and the tilt direction with no
   datum. Use it as an **independent check** (direction now, size once
   `pitch/m_p` is known); **not a prior** (holding the focus tilt gained
   nothing beyond the noise of the held-out error, and `m_p` is unsettled);
   **not a replacement** (it needs `m_p` and carries a per-unit systematic
   of its own size).
5. **The disagreement is not the defocus coupling alone**: refitting the
   distortion route with a defocus/depth law moves every camera's tilt
   towards its focus tilt but closes only a part of the gap in size and none
   of the direction gap ([scheimpflug.md](scheimpflug.md), *The tilt bias*).

## Derivation

**Thin lens, `K'` frame.** Projection centre `O` the lens centre, sensor
the plane `z = −v0`, lens axis `a`, focal length `F`. A point at axial
depth `z_a = a·X` focuses at `v` with `1/z_a + 1/v = 1/F`; its chief ray
meets the sensor at `v_s = v0·z_a/z`; the cone from the aperture `D` has
there the diameter `c = D·v_s·|1/v − 1/v_s|`. Substituting,

```text
1/v − 1/v_s = (1/z_a)·(X·(a/F − e_z/v0) − 1)   ⇒   c = D·v0·|1 − π·X| / z,
π = a/F − e_z/v0 .
```

So the in-focus points form the plane `π·X = 1`, and in pixels `c/pitch =
D·f'·|1/z − π·(x, y, 1)|` (**derived**). Lens plane, sensor plane and PoF
meet in one line (Scheimpflug). Inverting: `a ∝ π + e_z/v0`, `1/F = |π +
e_z/v0|` (test `inversion_thin_exact_thick_scaled`, 1e-12).

**Any lens, object space.** The spot is the pinhole image of the entrance
pupil's shadow cast through `X` onto the PoF: an angular diameter `D·|1/z −
1/z*|`, `z*` the PoF's depth along the ray. The blur model is the same for
a thick lens with `D` the entrance pupil and `π` the true PoF (**derived**;
`focus::Lens::spot_sigma` traces it ray by ray, test
`spot_follows_the_defocus_model` within 3 %).

**Thick lens.** With pupil magnification `m_p`, the chief-ray map is
`K_s·R(τ_s)·diag(1/m_p, 1/m_p, 1)`, whose RQ decomposition gives
(**derived**, tests `calibrated_tilt_is_physical_over_pupil_magnification`,
`inversion_thin_exact_thick_scaled`)

```text
tan τ_d = tan τ_s / m_p                       (what distortion measures)
tan τ_f = tan τ_d · (m_p + μ) / (1 + μ + (1 − m_p)·tan² τ_d)
```

`τ_s` the sensor's physical tilt, `τ_d` the library's (distortion-defined)
tilt, `τ_f` the thin-lens inversion of the true PoF, `μ` the axial
magnification at focus. At small `μ` focus measures the physical tilt,
distortion the tilt over `m_p`; the pitch at which `τ_f = τ_d` is the true
pitch over `m_p` (measured ratios 1.427, 1.175, 0.833, 0.714 for `m_p` 0.7,
0.85, 1.2, 1.4). For a tilt about one sensor axis, in the calibrated camera
frame `π_⊥ = −g/v0`, `π_z = m_p·(1/F − 1/v0)` (`g` the sensor's slope to
the lens plane), and the library's tilt has normal `(−c·π_x, −c·π_y, 1)`,
`c = v0/m_p` (derived, pinned by the library tests).

**What is determined, and from what**: the PoF `π` (3 numbers), the axial
focus distance and the PoF angle from blur and the `K'` poses; the tilt
direction and sign from nothing more; the entrance pupil `D = 4κ/f'` if the
detector's σ is the disc's per-axis σ (hypothesis); the tilt size from
`v0 = f'·pitch` (or `F`) and `m_p`.

**Assumptions** (derived unless marked): `m_p ≠ 1` leaves the blur model
unchanged and scales the inverted `tan τ` by `(m_p + μ)/(1 + μ)`; any smooth
positive factor on the spot width (Gaussian against disc, vignetting's
cat's-eye pupil) rescales `κ` only — the PoF is the zero set of the defocus;
base blur in another combination than quadrature moves the tilt 0.02–0.03°
(measured, synthetic); spherical aberration would make the two sides of focus
differ (not seen on the private captures); field curvature `c` shifts `π_xy` by
`2c·(axis offset)` and a curvature term detects it; correlated per-view blur
errors make the stated σ short (use the view jackknife); the pitch-free
part is gauge-invariant.

**Data requirement.** Blur well above `σ0` over the covered field (depth of
field much smaller than the depth range seen); depth variation *within*
views, which separates `κ` from `π_xy` (one frontal distance: σ 0.16°
instead of 0.013°, synthetic); coverage of the image rows the PoF crosses.

## Synthetic validation (measured)

Exact paraxial thick lens (`focus::Lens`: the PoF as the conjugate of the
sensor, the spot as the pupil's shadow, 64 samples). Baseline: a short-focus
lens at a wide aperture, tilted by a few degrees about one axis, views of a
ring grid at varied depth and orientation, noise 4 % + 0.06 px and the
detector's 0.2 px floor on the blur; 40 draws per cell; the true pitch in the
inversion.

| cell | τx error ° (mean ± sd) | stated σ ° | scatter/stated | pitch*/pitch | EV | \|z\| curvature |
|---|---|---:|---:|---|---:|---:|
| baseline | −0.003 ± 0.013 | 0.011 | 1.13 | 0.999 ± 0.003 | 0.99 | 2.7 |
| null, τ = 0 | −0.001 ± 0.005 (τy 0.000 ± 0.003) | 0.004 | 1.4 | — | 0.97 | 0.9 |
| tilt −2° / −10° / −15° | −0.002 / −0.029 / −0.088 (sd 0.006–0.094) | 0.006–0.065 | 1.0–1.4 | 0.994–0.999 | 0.99 | 1–11 |
| tilt (0°, 15°) | τy +0.135 ± 0.168 | 0.012 | 1.3 | 0.991 | 0.99 | 28 |
| tilt (−10°, 10°) | −0.060 ± 0.066, τy +0.061 ± 0.068 | 0.047 | 1.4 | 0.994 | 0.99 | 16 |
| F 4 / 12 / 25 mm | −0.002 … −0.024 (sd 0.014–0.026) | 0.013–0.018 | 1.1–1.4 | 0.995–1.000 | 0.98–0.99 | 1–3 |
| `m_p` 0.7 / 0.85 / 1.2 / 1.4 | +2.15 / +0.88 / −0.84 / −1.44 (sd 0.012) | 0.011 | 0.9–1.1 | 1.427 / 1.175 / 0.833 / 0.714 | 0.99 | 2–4 |
| f/2 / f/4 / f/8 | ±0.01 (sd 0.021 / 0.047 / 0.130) | 0.016–0.094 | 1.3–1.4 | 1.00 ± 0.004–0.026 | 0.99 / 0.95 / 0.72 | 1–2 |
| f/16 (depth of field ≥ scene) | +0.06 ± 0.44, 2 of 40 fail | 0.32 | 1.4 | 1.02 ± 0.09 | 0.19 | 0.9 |
| depth range 40 / 10 mm | 0.00 ± 0.039 / 0.055 | 0.030–0.041 | 1.3 | 1.00 ± 0.01 | 0.99 | 3 |
| one distance, frontal | +0.04 ± 0.16 | 0.15 | 1.1 | 1.01 ± 0.03 | 0.99 | 3 |
| 3 / 5 / 40 views | sd 0.068 / 0.034 / 0.009 | | 1.1–1.2 | 1.00 | 0.99 | 1–4 |
| noise 2 % / 10 % / 20 % | sd 0.005 / 0.023 / 0.047 | | 1.0 | 1.00 | 1.00 / 0.96 / 0.86 | 1–6 |
| + per-view 5 % blur jitter | −0.015 ± 0.078 | 0.016 | **4.8** | 1.00 ± 0.015 | 0.98 | 2.7 |
| base blur 0.3 / 1.2 px | sd 0.011 / 0.016 | | 1.1–1.2 | 1.00 | 0.99 | 2–3 |
| field curvature 1 / 3 / 6 /m (wrong model) | −0.021 / −0.062 / −0.132 (sd 0.02–0.09) | 0.012–0.024 | 1.7–3.6 | 0.996 / 0.988 / 0.975 | 0.97–0.99 | **21 / 58 / 113** |
| combination exponent 1.5 / 3 (wrong model) | −0.030 / +0.016 | 0.012 | 1.1–1.3 | 0.994 / 1.003 | 0.99 | 1.2 / 4.5 |
| `m_p` 0.7, tilt (−10°, 5°) (τ_d −14.1°, 7.0°) | +4.21, τy −2.15 | 0.036 | 1.5 | 1.428 | 0.99 | 13 |

The tilt is recovered to a few hundredths of a degree wherever the defocus
exceeds the base blur; the bias at 10–15° is the spot's second-order shape
(flagged by the curvature statistic). The direction is unbiased in every
cell, `m_p` included. Field curvature is the model error that matters, and
the fit reveals it (`|z|` 21–113 against 1–3). The stated σ is honest for
independent blur errors and 4.8× short with view-correlated ones.

## Signed defocus and the residual

Hypothesis tested: the defocus-coupled displacement of the residual
([scheimpflug.md](scheimpflug.md)) is an optical centroid shift
proportional to *signed* defocus, `g·(a + B·n)`, `g = κ·(1/z − π·(x, y,
1))` (`n` the normalized image position). Linearized held-out fits about
the route (the `field` harness), `g` from each camera's PoF (a covariate),
against depth, unsigned blur and image-field terms, with a plain synthetic
set as the null. Private captures of a tilted ring-grid rig:

- **The sign is not separately testable from positions** (derived): at a
  fixed image position `g` is affine in `1/z`, so `g·f(n)` is a
  depth-coupled term plus an image-fixed field tied to the PoF; next to a
  free image field signed `g` and depth are the same term. `a·κ/z`
  is exactly a pose translation (a gauge).
- **The unsigned blur is a separate term**: `|g|` lowers the held-out error
  on top of depth and the image field, and `|g|` from the fitted PoF does as
  well as the empirical geometric blur. The null gains nothing.
- **The radial-vignetting reading is not supported**: the fitted `a` would be
  an implausibly large pupil-centroid offset on axis, and vignetting predicts
  `a ≈ 0` and a radial `Re z`, not the `Re z̄` that is stable over the
  cameras. The stable `Re z̄·g` is a depth-dependent anamorphic
  magnification; one optical reading (hypothesis) is sagittal and
  tangential entrance pupils at different axial positions (an astigmatic
  pupil of the tilted lens). A capture that changes focus or aperture at
  fixed poses separates a defocus-coupled shift from a pupil term; views
  through focus at one image position cannot.

## Two patterns

Private captures of two ring patterns with the same tilted cameras at
identical poses; blur from ringgrid 0.19 photometric centres; the library's
`fit_focus` with the view jackknife at each camera's seeded calibration
(`tilt_focus_study`).

- **The fit** works on every camera. The residual keeps structure at the
  largest blurs; leaving those markers out does not move the tilt, so the
  misfit, and any non-linearity of the detector's width at large blur, does
  not matter for it. A plain pattern loses its largest blurs (the detector
  rejects σ > R/4 in photometric mode).
- **The patterns agree on the direction**, and less well on the plane's depth.
- **Lens constant.** Matching the focus tilt's size to the distortion tilt's
  gives an `m_p` per unit; the patterns agree per camera, and the spread
  between units is real. The mean is a fit (circular); the per-unit spread is
  the test.
- **Direction.** The azimuths of the focus and the distortion tilt differ by
  a stable per-unit amount well above its σ: not noise and not the pattern.
  On one capture the two tilts' sizes anti-correlate across units, which two
  estimates with independent errors would not: one of the routes carries a
  unit-dependent systematic.
  Rotating the calibrated frame against the lens moves the camera's tilt by
  the rotation and the focus tilt by 2 % of it (measured, thick-lens
  synthetic), so either the calibrated frame's axis is not the lens's, or the
  distortion route's direction is biased (hypothesis; the lens rotated 180°
  in its mount decides it).
- **Conflict on `m_p`, unresolved.** The tilt's aspect law `fy/fx = cos τ_s
  cos τ_d + m_p sin τ_s sin τ_d` (derived, scale-free) gives a smaller `m_p`
  from the measured `fy/fx` than the focus tilt's size does. The
  blur-gradient centre bias is a near-gauge of `fy` (hypothesis: it biases
  the aspect; [ringgrid-bias.md](ringgrid-bias.md)).
- **The target's scale matters.** A wrong declared pitch scales `π`, `κ`, `D`
  and `F`; ratios, angles and signs do not change. The robot's translations
  measure the scale.

**The tilt in a calibration.** Compared on held-out sharp markers and across
the two patterns: (a) the distortion tilt, as now; (b) the training folds'
focus tilt fixed, for a range of `m_p` (the camera moved to it through the
exact gauge `K·H(τ) = K₂·H(τ₂)·R`, then `p1, p2` and the rest free); (c) tilt
zero, `p1, p2` free. The tilt is worth keeping: (c) is worse on average. The
fixed focus tilt is no better than the distortion tilt, within the noise, at
any `m_p`, and worse when `m_p` is far off. The fixed tilt
is the strongest prior, so a focus prior cannot gain more.

## In the library

`analysis::fit_focus` is the 5-parameter model as a diagnostic, with three
changes from the harness fit: one blur offset per image, summing to zero
(the detector's covariance holds only within an image; a free common level
trades with `σ0²` and `κ`); the pixel term `1/12` in the prediction; and the spot's local scale `s` in the
defocus term (the calibrated camera's scale times `(n·X)/(e_z·X)` over the
distortion-free sensor scale: the pupil's obliquity, *Short answers* 1).
Weighted least squares by the stated blur covariance; every point weighted
or none. It reports `π`, `κ`, `σ0²` with covariance, the image line where
the focus reaches infinity and the depth-of-field wedge
([scheimpflug-literature.md](scheimpflug-literature.md), *Depth of field*),
and, given the pixel pitch and `m_p` with its σ (`FocusOptions::lens`), the
tilt (`FocusFit::sensor_tilt`; `NotCrossed` when no view crosses the
plane). Pinned by the pipeline's `analysis::focus` tests (measured):
- the exact thick lens (`m_p` 1 and 0.8, and a tilt of 11.5° × 5.7°,
  noise-free): `|Δπ|/|π|` ≤ 1e-5, `κ` +0.01 % (+0.12 % at 11.5°), residual
  ≤ 1.1e-4 px (with the pupil square to `n` instead: 0.10–0.31 %,
  +0.16 … +1.0 %, 0.0045–0.032 px, a `π_z` bias of 6.2σ at 11.5°);
- the tilt at `m_p` 0.8–2.2 about either axis and 11.5° × 5.7° at `m_p` 1
  (error ≤ 2e-6 rad), null tilt, the frame rotated against the lens (2 %
  of the rotation);
- the local scale against a closed-form `k1` camera;
- Monte-Carlo σ of every reported quantity (scatter/stated 0.94–1.06 over
  1000 draws, with and without injected offsets; the tilt 0.99–1.04);
- a common blur level is not a parameter: with crossing views 0.02 px moves
  `κ` by +2.9σ, `σ0²` by +12.7σ and the plane by ≤ 0.17σ; without a
  crossing (`NotCrossed`) 0.05 px moves the plane along `n` by 0.9σ and its
  direction by ≤ 0.03σ;
- the opt-in delete-one-view jackknife (`FocusOptions::view_jackknife`)
  covers a per-image blur gradient and a random common level where the
  stated σ is 2–5× short (scatter/jackknife 0.94–1.01).

The blur comes from chessboard and PuzzleBoard corners (`measure_blur`)
and, from ringgrid 0.19, every photometric ring centre.

## Open questions

Moved from the backlog, which keeps the tasks (CAL-TILT-FOCUS,
CAL-BLUR-STUDY).

- **The `m_p` conflict and the direction gap** (above): the sensor's pixel
  pitch, the lens's focal length, f-number and pupil magnification (or
  exit-pupil position) from the datasheets give an absolute tilt per unit;
  one unit with the lens rotated 180° in its mount separates a lens
  element's field tilt (rotates with it) from a sensor tilt (does not).
- **Pose-only captures** (for a device whose aperture and focus are fixed;
  the display and the poses are free): (1) two patterns at every pose with no
  motion between them — an optical displacement is common to both, a detector
  bias is not; ring centres against the smooth map of the same pose's
  corners, as a function of blur, needs no calibration (CAM-FIELD-ORIGIN);
  (2) a third of the views with the rig rolled about 90° — the display's
  x/y scale and offsets turn with the board, the camera's `fy/fx` and
  distortion do not (CAL-TILT-PUPIL, CAL-TARGET-OFFSETS); (3) a
  through-focus set, the board stepped along its normal across the PoF,
  plus tilted views with depth variation (sharpens the unsigned-blur term
  and the focus fit, not the centroid-against-pupil question); (4) 5–10
  frames at one pose and one pose revisited at start and end (noise floor,
  drift); (5) translations and more than one rotation centre, the image
  corners, many views per camera.
- **Two views** (CAL-TILT-FOCUS). Two-view fits come back `Undetermined`.
  *Hypothesis*: the seed's free quadratic is rank-deficient for two planar
  views; the rank of its normal matrix decides it. Not met on real data.
- **Corner blur as a calibration signal** (CAL-BLUR-STUDY, a study on the
  PuzzleBoard captures with `measure_blur`, then on captures with
  corners and rings at identical poses). If the residual variance grows
  with blur, the candidate weights are a two-parameter noise model
  `σ_px² = a + b·σ_blur²`, judged by held-out error
  (`analysis::compare_camera_models`). The detector's own stated σ was
  rejected as a weight
  ([feature-covariance-study.md](feature-covariance-study.md)); blur is a
  different regressor. *Expectation*: a saddle is point-symmetric, so a
  centre shift along the blur gradient should have a much smaller
  coefficient than the rings' 0.62 ([ringgrid-bias.md](ringgrid-bias.md)).
  Known limits of the data: the corner blur estimator declines beyond a
  blur of 0.3 cell, so the most defocused corners are missing; a print
  with softened edges (an anti-aliased target) adds a blur fixed in board
  units, which in pixels scales with the magnification and needs its own
  term before a focus model reads it.

# Tilt from focus — what marker blur says about the Scheimpflug tilt

Family: single-camera intrinsics on a tilted sensor
([scheimpflug.md](scheimpflug.md)). The library determines the tilt only
through lens distortion: without it a tilted pinhole is a rotated plain
pinhole, `K·H(τ) = K'(τ)·R(τ)`. Focus is tied to the lens axis too. This
note derives what each marker's blur says about the lens, tests it on exact
synthetic optics and on two tilted six-camera rigs, and states what the
focus tilt is good for: an independent check, not a prior or a
replacement. Dev-facing; private datasets by registry id, aggregate numbers
only. Published precedents, Steger's `d` as a route to `m_p`, and the
depth-of-field wedge are in [scheimpflug-literature.md](scheimpflug-literature.md).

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
`focus`, `policies`) for the second rig. On main the pipeline's
`analysis::focus` tests (`recovers_the_plane_from_the_thick_lens`,
`focus_tilt_is_the_thick_lens_tilt` and those named under *In the library*)
check the thick-lens relations end to end; the `focus.rs` tests named below
are archived with the harness.

```text
git checkout archive/studies-2026-12
cargo run --release -p vision-calibration-bench --features tier-b \
    --example scheimpflug_model_study -- \
    --registry crates/vision-calibration-bench/registry/private.json \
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
   0.97–1.05 at 11.5° × 5.7°). The library carries it; the first rig's
   harness numbers used the sensor-frame form.
2. **Synthetic** (measured): from exact thick-lens blur the tilt comes back
   with ≤ 0.01° bias and 0.013° scatter at the studied settings (≤ 0.09° at
   15°), robust to magnification, base blur, PSF combination and depth
   range; it fails only when the depth of field covers the scene (f/16),
   and the implied pitch is `pitch/m_p` to 0.3 %.
3. **Real data** (measured, two rigs of the same six-unit design): the
   5-parameter model explains 0.78–0.96 of the blur variance; the plane
   and the tilt's sign agree with the distortion route on every camera;
   the **size** matches at `m_p` 2.30 (6 % unit spread); the **direction**
   differs per unit by −14 … +7° of azimuth, the same on both patterns and
   both rigs; the scale-free aspect law gives `m_p` 1.67–1.90, a conflict.
4. **Verdict**: blur determines the PoF and the tilt direction with no
   datum. Use it as an **independent check** (direction now, size once
   `pitch/m_p` is known); **not a prior** (holding the focus tilt gains at
   most ≈ 1 % held-out, and `m_p` is unsettled between 1.7 and 2.3);
   **not a replacement** (it needs `m_p` and carries a per-unit systematic
   of its own size).
5. **The disagreement is not the defocus coupling alone**: refitting the
   distortion route with a defocus/depth law moves every camera's tilt
   towards its focus tilt but closes only 13–51 % of the τx gap and none of
   the direction gap ([scheimpflug.md](scheimpflug.md), *The tilt bias*).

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
(measured); spherical aberration would make the two sides of focus differ
(measured on the first rig: ≤ 0.04 px); field curvature `c` shifts `π_xy` by
`2c·(axis offset)` and a curvature term detects it; correlated per-view blur
errors make the stated σ short (use the view jackknife); the pitch-free
part is gauge-invariant.

**Data requirement.** Blur well above `σ0` over the covered field (depth of
field much smaller than the depth range seen); depth variation *within*
views, which separates `κ` from `π_xy` (one frontal distance: σ 0.16°
instead of 0.013°); coverage of the image rows the PoF crosses. Both rigs
studied here meet it.

## Synthetic validation (measured)

Exact paraxial thick lens (`focus::Lens`: the PoF as the conjugate of the
sensor, the spot as the pupil's shadow, 64 samples), 720×540, `f'` = 1145
px, tilt −5.16°, `F` = 6 mm, f/1.22, focus 0.23 m, 20 views of a 14×15 ring
grid at 0.17–0.33 m, ±0.45 rad, base blur 0.72 px, noise 4 % + 0.06 px,
the detector's 0.2 px floor; 40 draws per cell; the true pitch in the
inversion.

| cell | τx error ° (mean ± sd) | stated σ ° | scatter/stated | pitch*/pitch | EV | \|z\| curvature |
|---|---|---:|---:|---|---:|---:|
| baseline | −0.003 ± 0.013 | 0.011 | 1.13 | 0.999 ± 0.003 | 0.99 | 2.7 |
| null, τ = 0 | −0.001 ± 0.005 (τy 0.000 ± 0.003) | 0.004 | 1.4 | — | 0.97 | 0.9 |
| tilt −2° / −10° / −15° | −0.002 / −0.029 / −0.088 (sd 0.006–0.094) | 0.006–0.065 | 1.0–1.4 | 0.994–0.999 | 0.99 | 1–11 |
| tilt (0°, 15°) | τy +0.135 ± 0.168 | 0.012 | 1.3 | 0.991 | 0.99 | 28 |
| tilt (−10°, 10°) | −0.060 ± 0.066, τy +0.061 ± 0.068 | 0.047 | 1.4 | 0.994 | 0.99 | 16 |
| F 4 / 12 / 25 mm (μ 0.018–0.12) | −0.002 … −0.024 (sd 0.014–0.026) | 0.013–0.018 | 1.1–1.4 | 0.995–1.000 | 0.98–0.99 | 1–3 |
| `m_p` 0.7 / 0.85 / 1.2 / 1.4 | +2.15 / +0.88 / −0.84 / −1.44 (sd 0.012) | 0.011 | 0.9–1.1 | 1.427 / 1.175 / 0.833 / 0.714 | 0.99 | 2–4 |
| f/2 / f/4 / f/8 | ±0.01 (sd 0.021 / 0.047 / 0.130) | 0.016–0.094 | 1.3–1.4 | 1.00 ± 0.004–0.026 | 0.99 / 0.95 / 0.72 | 1–2 |
| f/16 (depth of field ≥ scene) | +0.06 ± 0.44, 2 of 40 fail | 0.32 | 1.4 | 1.02 ± 0.09 | 0.19 | 0.9 |
| depth 0.23–0.27 / 0.245–0.255 m | 0.00 ± 0.039 / 0.055 | 0.030–0.041 | 1.3 | 1.00 ± 0.01 | 0.99 | 3 |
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

## The first rig (`scheimpflug_rig_ringgrid`, superseded capture)

Six cameras, 17–22 views, 786–1206 markers each, blur 0.6–8.1 px. The
capture's declared target scale is wrong (the true pitch is 0.571 of the
declared one, measured against the robot and the PoF), so its metric
quantities (`π` in 1/m, `κ`, `D`, `F`, the absolute `pitch/m_p`) do not
stand; a common scale error rescales every camera alike, so the ratios,
angles and signs below do (rescaled, its plane matches the second rig's
per camera, see *Two patterns, six cameras*).

- **Fit**: the focus model explains 0.911–0.959 of the blur variance (a
  free 10-parameter quadratic 0.924–0.962, a curvature term +0.01–0.04);
  held-out EV equals training EV; the PoF is 77.8–79.4° to the sensor on
  all six; fold jackknife of `π` 0.8–3× its stated σ. The residual's pattern
  (top rows positive, bottom corners negative) is a field curvature's.
- **Sign agrees** with the distortion route on all six (`π_y < 0` ⇔ `τx <
  0`), with no datum.
- **Azimuth agrees to 2–14°**, but the differences (+4.2, −2.6, +6.0, +3.6,
  −2.1, −14.4°, jackknife 0.2–0.6°) are 3.5–36 times their jackknife: the
  focus and routed τy differ by 0.2–1.3°.
- **The implied `pitch/m_p` is not one value**: 11 % sd across six units
  of one design, χ² 92 on 5 dof; at a common value the focus tilts are
  tighter across units (τx sd 0.0038 rad) than the routed ones (0.0060), and
  the two **anti-correlate** (−0.84) — two estimates of one tilt with
  independent errors would not. One of the routes carries a unit-dependent
  systematic of about 0.5°.
- **Accuracy** on this rig: focus τx jackknife 0.0003–0.0020 rad, routed
  0.0011–0.0018 rad, comparable.

### Signed defocus and the residual (measured)

Hypothesis tested: the defocus-coupled displacement of the residual
([scheimpflug.md](scheimpflug.md)) is an optical centroid shift
proportional to *signed* defocus, `g·(a + B·n)`, `g = κ·(1/z − π·(x, y,
1))` (`n` the normalized image position). Linearized held-out fits about
the route (the `field` harness); `g` from each camera's PoF (a covariate).
Held-out RMS px, Δ variance against the route (0.1426):

| term (per camera, camera free) | ring-grid | Δ | null (plain synthetic) |
|---|---:|---:|---:|
| geometric blur × deg 0–3 | 0.0986 | −52 % | +0.3 % |
| geometric blur × deg 0–3 + depth × deg 1–4 | 0.0833 | −66 % | +1.2 % |
| signed g × deg 0–1 / 0–2 / 0–3 | 0.1187 / 0.1042 / 0.0973 | −31 / −47 / −53 % | +0.1–0.3 % |
| \|g\| × deg 0–1 / 0–3 | 0.1129 / 0.0983 | −37 / −53 % | +0.1–0.3 % |
| g² × deg 0–1 / 0–3 | 0.1192 / 0.1088 | −30 / −42 % | +0.1–0.5 % |
| depth (z̄/z − 1) × deg 0–1 / 0–3 | 0.1366 / 0.1196 | −8 / −30 % | +0.1–0.3 % |
| signed g × deg 0–3 + \|g\| × deg 0–3 | **0.0746** | −73 % | +0.9 % |
| depth × deg 0–3 + \|g\| × deg 0–3 | 0.0818 | −67 % | +0.9 % |
| signed g × deg 0–3 + geometric blur + depth | 0.0750 | −72 % | +1.6 % |
| *next to the image field φ ≤ 6 (0.1041), Δ vs φ:* | | | |
| φ + signed g / depth / \|g\|, each × deg 0–1 | 0.0953 / 0.0948 / 0.0890 | −16 / −17 / −27 % | +0.1 % |
| φ + signed g / depth / \|g\|, each × deg 0–3 | 0.0868 / 0.0867 / 0.0821 | −31 / −31 / −38 % | +0.3 % |
| φ + signed g + \|g\| (deg 0–3) / φ + depth + \|g\| | 0.0723 / 0.0723 | −52 / −52 % | +0.9 % |
| signed g × deg 0–1, shared by the six / deg 0–3 shared | 0.1249 / 0.1104 | −23 / −40 % | +0.0 % |
| \|g\| × deg 0–3, shared | 0.1043 | −47 % | +0.0 % |

- **The sign is not separately testable from positions** (derived): at a
  fixed image position `g` is affine in `1/z`, so `g·f(n)` is a
  depth-coupled term plus an image-fixed field tied to the PoF; next to a
  free image field signed `g` and depth are identical to 0.0005 px. `a·κ/z`
  is exactly a pose translation (a gauge).
- **The unsigned blur is a separate term** (measured): `|g|` adds on top of
  depth and the image field (−31 % → −52 %), and `|g|` from the fitted PoF
  reproduces the empirical geometric blur (0.0983 against 0.0986).
- **Coefficients of `signed g × deg 0–1`**: `a_y` +0.57 … +1.72 (σ
  0.11–0.29; jackknife/σ 1.85), `Re z` sign not stable, `Re z̄` +0.06 …
  +0.24 on all six (σ 0.003–0.008; shared +0.109 ± 0.007). Read literally,
  `|a|/2 = 0.61` is a pupil-centroid offset of 61 % of the pupil radius on
  axis — implausible for vignetting, which also predicts `a ≈ 0` and a
  radial `Re z`, not the stable `Re z̄`: **the radial-vignetting reading is
  not supported**. The stable `Re z̄·g` is a depth-dependent anamorphic
  magnification; one optical reading (hypothesis) is sagittal and
  tangential entrance pupils at different axial positions (an astigmatic
  pupil of the tilted lens). A capture that changes focus or aperture at
  fixed poses separates a defocus-coupled shift from a pupil term; views
  through focus at one image position cannot.

## Two patterns, six cameras

Data: `tilted_coded_cam0…5` (coded rings, 20 views each) and
`tilted_plain_cam0…5` (plain rings, 11–19 views), the same cameras as the
first rig at identical poses, targets on whole display pixels; blur from
ringgrid 0.19 photometric centres; the library's `fit_focus` with the view
jackknife at each entry's seeded calibration (`tilt_focus_study`, measured).

**The fit.** All 12 entries `Fitted`, every view crossing the plane.
Explained variance 0.91–0.95 (coded), 0.78–0.93 (plain); noise scale
3.5–8.3; jackknife/stated σ of `π_y` 0.5–1.6. The residual has structure:
+0.5–0.7 px mean at blur σ > 4 px, +0.1–0.3 at 2–4 px, +0.3–0.5 on the
bottom rows, +0.2 before focus against ≈ 0 beyond. The plain pattern loses
its blur above ≈ 3.3 px (the detector rejects σ > R/4 in photometric mode).
Refitting with only σ < 2 px or < 3 px moves `π` by ≤ 1 jackknife σ and the
implied `m_p` mean by 0.1 % (2.303 → 2.305, 2.306): the large-blur misfit,
and any non-linearity of the detector's width at large blur, does not move
the tilt.

**Patterns agree on the direction, not quite on the depth.** `π_⊥` agrees
within 0.4–2.5σ per camera; `π_z` differs by up to 5.5σ (0.6 %); χ²(3) of
the difference 2.9–69.

**Lens constant.** Matching the focus tilt's size to the distortion tilt's
gives `m_p` 2.10–2.49 per entry: weighted mean 2.303 ± 0.009, unit spread
sd 0.14 (6 %), χ² 232 on 11 dof (a real spread); coded and plain agree per
camera within 1–2σ. The mean is a fit (circular); the per-unit spread is
the test. At `m_p` 2.30 the focus `τx` is −5.0 … −5.5° against the
distortion −5.05 … −5.51°, within ±1.6σ with the `m_p` σ.

**Direction.** Focus minus distortion azimuth per camera (coded/plain):
+4.4/+4.6, −2.0/−2.3, +5.9/+6.6, +3.4/+3.3, −2.6/−3.6, −13.1/−14.1°, σ
0.3–0.5°; the first rig gave +4.2, −2.6, +6.0, +3.6, −2.1, −14.4°. In
`tilt_y` up to 1.2° (5–39σ). A stable per-unit property, not noise and not
the pattern (measured). Rotating the calibrated frame against the lens
moves the camera's tilt by the rotation and the focus tilt by 2 % of it
(measured, thick-lens synthetic), so either the calibrated frame's axis is
not the lens's by up to ≈ 1.2° per unit, or the distortion route's
direction is biased (hypothesis; the lens rotated 180° in its mount
decides it).

**Conflicts on `m_p`, unresolved.**
- The tilt's aspect law `fy/fx = cos τ_s cos τ_d + m_p sin τ_s sin τ_d`
  (derived, scale-free) gives `m_p` 1.67–1.90 from the measured `fy/fx`
  1.0079–1.0102; `m_p` 2.30 predicts 1.017–1.020. The blur-gradient centre
  bias is a near-gauge of `fy` (hypothesis: it biases the aspect;
  [ringgrid-bias.md](ringgrid-bias.md)).
- The first rig's capture: its declared target scale is wrong. The robot
  measures it: the camera's motion between views with the same robot
  rotation, against the robot's, gives `s` = 0.571 (per camera
  0.570–0.573, pair sd 0.011–0.016), and a rigid eye-in-hand fit with a free
  scale 0.569 (jackknife σ 0.002); the same tests on the new captures give
  0.99–1.00 (pure translations) and 0.98 (hand-eye). So the board's pitch
  is ≈ 4.57 mm, not the declared 8 mm. Rescaled, its plane
  matches this capture's per camera (`π_z` within 0.7 %, mean ratio 0.572)
  and `m_p` becomes 2.35 ± 0.016 with the same per-unit pattern (cam0 and
  cam3 low, 2.15; the others 2.43–2.52).
- The nominal 8 mm cannot fix `m_p` through `π_z`: the implied `F` is
  7.6–7.7 mm.

**The tilt in a calibration** (held-out RMS on sharp markers, σ < 1.5 px, 5
folds by image with the pose re-solved from scratch, and the cross-target
score, each pattern's fit on the other's views). Policies: (a) distortion
tilt, as now; (b) the training folds' focus tilt fixed (the camera moved
to it through the exact gauge `K·H(τ) = K₂·H(τ₂)·R`, then `p1, p2` and the
rest free); (c) tilt zero, `p1, p2` free. Per-unit log ratio of mean squared
error against (a), mean ± sem over the 12 entries, as an RMS ratio:

| policy | held-out | cross-target | units better (held-out) |
|---|---|---|---|
| (c) untilted | 1.025 ± 0.016 | 1.019 ± 0.016 | 3/12 (cam5 +16 %, cam1 −6 %) |
| (b) `m_p` 1.30 | 1.052 ± 0.010 | 1.046 ± 0.012 | 0/12 |
| (b) `m_p` 1.55 | 1.006 ± 0.008 | 1.005 ± 0.007 | 5/12 |
| (b) `m_p` 1.78 | 0.994 ± 0.007 | 0.993 ± 0.007 | 6/12 |
| (b) `m_p` 2.00 | 0.993 ± 0.005 | 0.992 ± 0.005 | 8/12 |
| (b) `m_p` 2.30 | 0.999 ± 0.002 | 0.998 ± 0.003 | 6/12 |
| (b) `m_p` 2.60 | 1.007 ± 0.003 | 1.008 ± 0.004 | 3/12 |

The tilt is worth keeping (c is 2.5 % worse, up to 16 % on one unit); the
fixed focus tilt is no better than the distortion tilt within 1σ at any
`m_p` in 1.8–2.3, and `m_p` 1.3 is rejected (+5 %, no unit better). So a
focus prior cannot gain more than ≈ 1 % RMS here (the fixed tilt is the
strongest prior). Fold scatter of the tilt: 0.03–0.07° for (a),
0.002–0.02° for (b).

## In the library

`analysis::fit_focus` is the 5-parameter model as a diagnostic, with three
changes from the harness fit: one blur offset per image, summing to zero
(the detector's covariance holds only within an image; a free common level
trades with `σ0²`, measured: σ(σ0²) 10× and σ(κ) 2.7× larger); the pixel
term `1/12` in the prediction; and the spot's local scale `s` in the
defocus term (the calibrated camera's scale times `(n·X)/(e_z·X)` over the
distortion-free sensor scale: the pupil's obliquity, *Short answers* 1).
Weighted least squares by the stated blur covariance; every point weighted
or none. It reports `π`, `κ`, `σ0²` with covariance, the image line where
the focus reaches infinity and the depth-of-field wedge
([scheimpflug-literature.md](scheimpflug-literature.md), *Depth of field*),
and, given the pixel pitch and `m_p` with its σ (`FocusOptions::lens`), the
tilt (`FocusFit::sensor_tilt`; `NotCrossed` when no view crosses the
plane). Pinned by the pipeline's `analysis::focus` tests (measured):
- the exact thick lens (`m_p` 1 and 0.8 at 5.2°/6.4°, and 11.5° × 5.7°,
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
- **Pose-only captures** (the device's aperture and focus are fixed, so
  the two-aperture and two-focus captures are not available; the display
  and the poses are free): (1) two patterns at every pose with no motion
  between them — an optical displacement is common to both, a detector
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
  corners, at least 24 views per camera.
- **Two views** (CAL-TILT-FOCUS). Two-view fits come back `Undetermined`.
  *Hypothesis*: the seed's free quadratic is rank-deficient for two planar
  views; the rank of its normal matrix decides it. Not met on real data
  (≥ 11 views).
- **Corner blur as a calibration signal** (CAL-BLUR-STUDY, a study on the
  private PuzzleBoard captures with `measure_blur`, then on captures with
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

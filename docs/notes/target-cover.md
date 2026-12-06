# Target cover: refraction through a transparent layer over the pattern

Design: [ADR 0036](../adrs/0036-target-cover-refraction.md). Code:
`core::types::target_cover` (the exit point), `optim::factors::
reprojection_model::reproj_covered_residual` (the factor),
`optim::params::cover` (the thickness block), the rig stages and the hand-eye
stage in `pipeline::rig_family`. Tests: `optim/tests/target_cover.rs`,
`pipeline/tests/target_cover.rs`, the core unit tests. Real-data numbers:
the study harness `target_cover_study` (archived at the git tag
`archive/studies-2026-12`,
`crates/vision-calibration-bench/examples/target_cover_study.rs`).

Every claim below is marked **measured** (with the test or run) or
**hypothesis** (with what would decide it).

## Model

Target frame, pattern on `z = 0`, cover of thickness `t` and index `n` on the
camera's side. For a pattern point `P` and camera centre `C`, with
`d = C − P`, `h = |d_z|`, `D² = d_x² + d_y²`, the exit point is
`Q = P + (tμd_x, tμd_y, ±t)` where `μ` solves

```text
G(μ) = n·μ·√((h − t)² + D²(1 − tμ)²) − (1 − tμ)·√(1 + D²μ²) = 0,
```

started at the zero-thickness root `μ₀ = 1/√(n²h² + (n² − 1)D²)` and
refined by four Newton steps. Only `D²` enters, so the map is smooth at
normal incidence; a negative `t` continues it analytically, so an estimate
crosses zero smoothly. `C` comes from the current pose chain (four chain
evaluations recover the affine map, `C = −Rᵀo`), never from the observed
pixel.

- **Measured** (core unit tests): agrees with an independent bisection to
  < 1e-15 m over `t` 1–5 mm, `n` 1.33–2.0, `h` 0.05–1 m, incidence 0–80°,
  both sides; `t = 0` and `n = 1` are the identity and the line of sight;
  the paraxial rise is `t(1 − 1/n)`; the dual-number derivative matches
  finite differences.

## What is observable

- **Plane offset along the normal: exact gauge.** **Measured**
  (`plane_offset_and_global_scale_are_gauges`): moving the pattern 3 mm
  along its normal leaves the solved cost unchanged (relative 1e-6) and `t`
  unchanged (1e-8 m).
- **Global scale: exact gauge.** **Measured** (same test): scaling the board
  and every translation by 1.25 leaves the cost unchanged and scales `t` by
  1.25.
- **Index: not identifiable in practice.** **Measured**
  (`refractive_index_is_not_identifiable`, 4-camera ring, 0.1 px): fits at
  `n` = 1.33 and 2.0 of data made at 1.5 reach a per-axis RMS within
  0.00013 px of the true index's; the fitted `t` moves by +1.3 % and
  +15.6 %. So `n` is given (default 1.5).
- **One camera: `t` not observable.** Each view's own pose absorbs the
  normal rise exactly and the angle-dependent rest nearly. **Measured**
  elsewhere by the study harness `rig_consistency` (archived at the git
  tag `archive/studies-2026-12`,
  `crates/vision-calibration-bench/examples/rig_consistency/`):
  single-camera held-out change ≤ 0.0015 px. Estimation with one camera per
  view is refused
  (`single_camera_estimation_is_rejected`, and the pipeline's
  `validate_target_input` at the first step).

## Synthetic evidence

Scene: four cameras in a ring, 35° off the board normal at 0.2 m,
f = 1150 px, a 21 × 16 board of 6 mm pitch, 12 views, 0.1 px per axis.

| Test | Result (**measured**) |
|---|---|
| Recovery, `t` = 1.5 mm, both backends | 1.4959 ± 0.0093 mm; backends agree to 1e-8 m |
| Extrinsics, rotation error | 0.46 mrad with the term, 2.40 mrad without |
| No-gain, plain data | `t̂` = −0.0099 ± 0.0095 mm; extrinsics move < 1e-4; held-out RMS 0.1006 px with and without the term (noise 0.1) |
| Given cover, noiseless | mean error < 1e-6 px; the thickness is listed fixed |
| Hand-eye (eye-in-hand, exact robot) | 1.5001 ± 0.0072 mm |
| Monte-Carlo σ(t), 200 trials | scatter 0.0097 mm vs stated 0.0093 mm, ratio 1.04; mean 1.4991 mm |
| Pipeline from scratch (3 cameras) | rig extrinsics 1.4906 ± 0.0073 mm, rig hand-eye 1.4909 ± 0.0066 mm |

## Real data (device-optimized targets)

Run by the archived harness `target_cover_study` with the regenerated bench
registry (display pixel 0.169 mm). The rig stages only (per-camera
intrinsics, rig init, rig bundle adjustment), each entry's own camera
config. Held-out: 5 folds by view index; each held-out view with two or more
cameras gets one rig pose, cameras, extrinsics and cover held; RMS is of the
per-point error `|e|`. The rig stage is reported first: the hand-eye stage
is limited by the robot. All numbers **measured**.

| Capture | Cover | Fitted RMS (px) | Held-out RMS (px) | `t` (mm) |
|---|---|---|---|---|
| `tilted_coded_he_eih` (6 cams, 20 views) | none | 0.2387 | 0.2490 | |
| | given 1.5 mm | 0.1826 | 0.1858 | |
| | estimated | 0.1826 | 0.1858 | 1.505 ± 0.027 (folds 1.495–1.524) |
| `tilted_plain_he_eih` (6 cams, 19 views) | none | 0.1854 | 0.1980 | |
| | given 1.5 mm | 0.1517 | 0.1544 | |
| | estimated | 0.1516 | 0.1544 | 1.601 ± 0.039 (folds 1.567–1.645) |
| `rtv3s_rg_small` (3 cams, 8 views) | none | 0.1008 | 0.1109 | |
| | given 1.5 mm | 0.0967 | 0.1048 | |
| | estimated | 0.0967 | 0.1052 | 1.50 ± 0.30 (folds 1.22–1.66) |
| `rtv3s_rg_large` (3 cams, 8 views) | none | 0.0977 | 0.1067 | |
| | given 1.5 mm | 0.0930 | 0.0998 | |
| | estimated | 0.0930 | 0.0999 | 1.60 ± 0.27 (folds 1.46–1.71) |
| `rtv3s_pb_a` (3 cams, 8 views) | none | 0.1253 | 0.1331 | |
| | given 1.5 mm | 0.1225 | 0.1292 | |
| | estimated | 0.1224 | 0.1295 | 1.34 ± 0.31 (folds 1.05–1.45) |

Extrinsics change when the cover is modelled (estimated against none):
rotation max 2.03 / median 1.38 mrad, translation max 0.131 / median 0.073
mm (coded); rotation max 2.69 / median 1.84 mrad, translation max 0.106 /
median 0.058 mm (plain). The focal lengths move by up to 1.7–1.8 px. On the
three-camera captures the rotations move by 0.7–0.8 mrad (median; up to
1.4), the translations by 0.07–0.11 mm (median), the focal lengths by up to
0.6 px.

Every display capture gains held-out: −25 % and −22 % RMS on the six-camera
captures, −3 % to −6 % on the three-camera ones; the estimates lie between
1.34 and 1.60 mm, all within their σ of 1.5 mm except the plain capture's
(2.6σ) (**measured**). The three-camera captures have eight views
each, so they confirm the sign and size of `t` but do not pin it (σ ≈ 0.3
mm).

**Agreement between captures.** The two six-camera estimates differ by 0.096 mm, 2.0
combined stated σ (**measured**). The five training-fold estimates, read as
a delete-a-group jackknife (`σ² = (g − 1)/g · Σ(tᵢ − t̄)²`, g = 5), give
σ = 0.020 mm (coded, stated 0.027) and 0.060 mm (plain, stated 0.039)
(**measured**, but five groups pin a σ only to about ±35 %); against those
the difference is 1.5 σ. So the captures are consistent with one cover of
about 1.5–1.6 mm, and the stated σ of the plain capture is probably short
by about 1.5× (**hypothesis**; a delete-one-view jackknife on each capture,
or a third capture of the same display, decides it). Whether the display's
front glass is in fact 1.5 mm is not known here; the given 1.5 mm and the
estimate fit equally well on both captures (**measured**: fitted and held-out
RMS equal to 0.0001 px), so the data do not separate 1.5 from 1.6 mm at the
residual level.

## Negative control: a machined plate, no cover

`ipgs_rig` (two cameras, 28 views, a machined ring-grid plate with nothing
over it) with photometric centres, and `ipgs_ell_rig`, the same images with
ellipse centres. All numbers **measured**.

| Capture | Cover | Fitted RMS (px) | Held-out RMS (px) | `t` (mm) |
|---|---|---|---|---|
| `ipgs_rig` | none | 0.0770 | 0.0862 | |
| | given 1.5 mm | 1.2421 | 1.5074 | |
| | estimated | 0.0715 | 0.0784 | −0.036 ± 0.003 (folds −0.037 to −0.033) |
| `ipgs_ell_rig` | none | 0.4495 | 0.4533 | |
| | given 1.5 mm | 1.2678 | 1.5082 | |
| | estimated | 0.4488 | 0.4522 | −0.034 ± 0.010 (folds −0.040 to −0.026) |

- A 1.5 mm cover that is not there is refused by the data: held-out RMS 3–17×
  worse, the extrinsic rotation pulled by 15–52 mrad. The term is observable
  on a real two-camera rig, and a wrong given thickness is visible in the
  residual (**measured**).
- **The estimate on an uncovered plate is not zero.** It is −0.035 mm, 11σ
  (photometric) and 3σ (ellipse) from zero, the same with both centre
  methods, stable over the folds; with photometric centres it takes the
  held-out RMS down by 9 % (0.0862 → 0.0784 px) and moves `fx` by 4.4 px
  (**measured**). The synthetic no-gain test passes and this does not: the
  real plate has an error that changes with the viewing angle and that the
  thickness takes up. Since it does not change with the centre method, it is
  not the ellipse-centre perspective bias (**measured**, as far as the two
  methods differ in that bias). **Hypothesis:** the plate's flatness (a
  board-shape error) or another angle-dependent detector effect; decided by
  fitting a board-shape term with the cover estimate free and seeing `t̂`
  move to zero, or by a capture of the plate turned over.
- Consequences: an estimated thickness carries a model error the stated σ
  does not include, here about 0.035 mm, small against the 1.5 mm of the
  display covers and about the size of their stated σ on the six-camera
  captures (0.027–0.039 mm); an estimate is
  not a test for whether a cover exists; a cover is declared only for a
  target that has one (the book says so).

## Laser

Not implemented (backlog CAL-TARGET-COVER-FOLLOWUPS). The line scatters at
the cover's top surface, so laser points belong on the plane `t` above the
pattern, reached by the camera ray without refraction; the archived
rig-consistency harness (`rig_consistency`, above) reported a laser
plane-fit RMS of 32 µm with that shift against 50 µm without (not
re-measured here). The laser workflows refuse a cover.

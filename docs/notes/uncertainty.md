# Parameter uncertainty — proof pack

Family: the covariance every calibration result carries (ADR 0026).
Implementation: `vision-calibration-optim::backend` (covariance at the LM
optimum, shared by both backends); labels and the export type in core;
wiring per problem in `problems/` and the pipeline exports.

## Model

The LM minimizes `½ Σᵢ ρᵢ(‖rᵢ(θ)‖²)` over the free tangent coordinates `θ`.
Each residual block `rᵢ` belongs to one family `f` (reprojection, laser
point-to-plane, laser line distance) or is a prior. Within a family the
scalar residuals are modelled as i.i.d. with an unknown distribution, which
may be heavy-tailed: outliers are part of the noise. A prior's residual is
`N(0, σᵢ² I)` after its `sqrt_info`, with `σᵢ = 1` unless the prior is
weighed in another family's unit (the robot-pose priors, in pixels).

## Estimator

At `θ̂`, with `Jᵢ = ∂rᵢ/∂θ` and `rᵢ` raw (loss-free) and `sᵢ = ‖rᵢ‖²`:

```
Σ = H⁻¹ G H⁻¹,   H = Σ_f κ_f A_f + A_p,   G = Σ_f s_f A_f + B_p
A_f = Σ_{i∈f} JᵢᵀJᵢ,   A_p = Σ_priors JᵢᵀJᵢ,   B_p = Σ_priors σᵢ² JᵢᵀJᵢ
κ_f = Σ_{i∈f} (dᵢ ρ′ᵢ + 2ρ″ᵢ sᵢ) / m_f,   s_f = Σ_{i∈f} ρ′ᵢ² sᵢ / m_f · m / (m − n)
```

`dᵢ` is the block's residual dimension. With one family and no priors this
is Huber's asymptotic covariance of an M-estimator, `E[ψ²]/E[ψ′]² · (JᵀJ)⁻¹`,
for i.i.d. residuals within a family. With priors or several families the
moments stay pooled per family, inside the sandwich for the weights the
solve used, which need not be optimal (laser and corner families are each
weighed in their own unit). The robot-pose priors are weighed in pixels at
the reprojection `σ̂` (ADR 0026, "Robot-pose priors"), which makes the
hand-eye objective the maximum-likelihood one: there the sandwich equals the
inverse information `(A_f/σ_f² + A_p⁰)⁻¹`, `A_p⁰` the priors' information in
their own units. When the pixels were weighed at 1 px instead, the inverse
information put σ at 0.64× the scatter for some coordinates while the
sandwich held 0.93–1.05. `ψ = ρ′ r` is the influence of a residual and `ψ′` its
derivative, `ρ′ I + 2ρ″ r rᵀ` (trace per scalar). The factor `m/(m − n)`
accounts for the degrees of freedom the fit absorbs. Without a loss it
reduces to the classical `σ̂² (JᵀJ)⁻¹`.

Two alternatives were measured and rejected:
- **IRLS covariance** `σ̂² (JᵀWJ)⁻¹`, with `σ̂² = Σρ′s/(m − n)` and Förstner
  variance components. Under Huber with outliers it overstated σ about
  twofold: the outlier terms `ρ′s = k|r|` inflate `σ̂`, while an outlier only
  pushes the estimate with a bounded force `k`.
- **Per-residual sandwich** `Ĥ⁻¹ (Σ ρ′² Jᵀ r rᵀ J) Ĥ⁻¹`, with the exact robust
  Hessian as bread. It was calibrated in σ but noisy per run (NEES 9.0
  against 8).

The second-order term `Σ ρ′ r · ∇²r` is dropped; it vanishes for exact data
and is small at sub-pixel residuals. Open: its size on the real-data suite
entries (compare `H` with a finite-difference Hessian of the objective).

## Noise level

The result also reports `σ̂_f = 1.4826 · median |rᵢⱼ|`, the
Gaussian-equivalent noise of one scalar residual, robust to outliers. It is
a diagnostic only; the covariance uses `σ_f` above.

## View scatter

`Σ` takes every residual as independent. Errors a view's corners share
(lens model, target, detector bias) make the estimate vary between view
sets more than that, so the covariance is scaled by a measured factor
(`backend/covariance.rs`, `view_scatter`).

- **Jackknife.** A view is the per-view parameter block its residuals read
  (`pose/`, `target/`, `rig_pose/`, `robot_delta/`). With each view's own
  coordinates profiled out, view `v` contributes information `H̃_v` and
  score `g̃_v = Σ ρ′ Jᵢᵀ rᵢ` on the `s` shared coordinates, whose total
  information is `H̃ = L Lᵀ = ([H⁻¹]_shared)⁻¹`. Leaving `v` out moves them
  by one Gauss–Newton step `δ_v = (H̃ − H̃_v)⁻¹ g̃_v = L⁻ᵀ F_v L⁻¹ g̃_v`,
  `F_v = (I − W_v)⁻¹`, with the whitened leverage `W_v = L⁻¹ H̃_v L⁻ᵀ`
  (eigenvalues in [0, 1]; at 1 the step keeps its first-order term).
  `Σ_J = (V−1)/V · Σ_v δ_v δ_vᵀ`.
- **Null expectation.** Under the noise model the scores have
  `Cov(L⁻¹g̃_u, L⁻¹g̃_v) ∝ δ_uv W_v − W_u W_v` (they sum to zero at the
  solution), so the whitened steps have covariances `F_v (W_v − W_v²) F_v`
  (eigenvalues `cᵢ = fᵢ² λᵢ (1 − λᵢ)`) and, between views, `−A_u A_v` with
  `A_v = F_v W_v`. `E[Σ_J]` exceeds `Σ` where a few views carry most of the
  information (Efron–Stein), by the known `Σ cᵢ`.
- **Factor.** `k = 1 + (V−1)/V · (tr(Σ⁻¹ Σ_J) − Σ cᵢ) / s`: mean 1 under the
  noise model, the excess otherwise. The steps' joint covariance is
  `C = B − a aᵀ` (`B` block-diagonal in `F_v² W_v`, `a` the `A_v` stacked),
  and the sum of their squared norms has the cumulants `tr C = Σ cᵢ`,
  `2 tr C²` and `8 tr C³`, each from `s × s` products per view. Taken as a
  shifted, scaled χ² with those three (Pearson; Wilson–Hilferty quantile),
  the covariance is scaled by `k` only above its 97.5 % point. With few views
  the sum is skewed, and a two-moment (Satterthwaite) fit underestimated
  its tail.
- **Null check** (8 views, 300 clean runs): `k` mean 0.98, standard
  deviation 0.61 against 0.59 predicted; scaled in 3.7 % of runs with the
  two-moment fit. Two-camera rigs with exactly modelled noise (the
  rig-extrinsics solve, and the hand-eye with corrected robot poses), 6–24
  views, 2400 runs: scaled in 3.0 % with two moments, 2.3 % with three
  (eight views or fewer: 3.75 % and 2.75 %).
- **Honesty.** Split-half `r` (mean `z²/2` of the projection difference
  between calibrations from disjoint halves, 21 splits; 1 when honest):

| | sandwich (no leverage) | CR2 (leverage^½) | raw jackknife | `k` as above |
|---|---|---|---|---|
| public real cameras (6), range | 1.44–3.42 | 1.05–2.42 | 0.64–1.48 | 0.66–1.53 |
| public real cameras, geometric mean | 2.13 | 1.55 | 0.96 | 1.03 |
| synthetic, independent noise, 15 views, 24 scenes | 0.87 | 0.82 | 0.73 | 0.88 |
| synthetic, per-view warp, 24 views, 12 scenes | — | — | 0.75 | 0.93 |
| Monte-Carlo gates passed | 7/7 | — | 2/7 | 7/7 |

  One scene's `r` spans 0.50–1.50 (5–95 %, 96 synthetic scenes of 24 views
  with an exact σ), so a single camera's `r` is a weak check; the gate is
  the pooled value. Without any view scatter the real cameras' `r` is
  4.9–26. The synthetic rows of the last column are the truth gates of
  `bench/tests/split_half_honesty.rs`.

## Second-order error

`Σ` is the first-order error. Where the views pin a combination of
parameters down only through larger errors of others that cancel in it, the
error's second-order term exceeds the first along that combination while
each parameter's σ still holds (see "Calibration priors in bundle
adjustment" below). Every covariance carries a prediction of that term
(`backend/covariance.rs`, `second_order`; exported as `second_order` of the
covariance, checked by the quality report's `covariance_linearity`).

- **Model.** `δ = δ₁ + δ₂ + …`, `δ₁ = H⁻¹ Jᵀ ψ(ε) ~ N(0, Σ)`. The
  residuals' curvature along `δ₁`, `r(θ̂ ⊕ δ₁) ≈ r̂ + J δ₁ + ½ a(δ₁, δ₁)`,
  is absorbed as `δ₂ = −H⁻¹ Jᵀ K ½ a(δ₁, δ₁)` (`K` the families' `κ`). `δ₂`
  is even in the noise, `δ₁` odd, so they are uncorrelated and the error's
  covariance in the whitened shared coordinates (`w = L⁻¹ δ`,
  `L Lᵀ = Σ_shared`) is `I + M`, `M = E[w₂ w₂ᵀ]`; the NEES has mean
  `s + tr M`. Reported: `max_scatter_ratio = √(1 + λ_max(M))`,
  `nees_ratio = 1 + tr M / s`, and the top eigenvector as a linear function
  `φ = (L⁻ᵀ e)ᵀ δ`, its coefficients times each parameter's σ (largest +1).
  This is Bates and Watts' parameter-effects curvature at the result's noise
  level. The intrinsic part (`A[δ₁]ᵀ ε_N`, the curvature out of the
  model's tangent space met by the noise out of it) is left out; the
  measurements below do not need it.
- **Subspace.** Only the part of `δ₁` the shared error explains,
  `E[δ₁ | δ₁,shared]`, drives `w₂`: a view's own error moves its block
  rigidly and its curvature stays in that block. Measured with sampled
  `δ₁` (256 and 1024 draws, 10 calibrations per scene, weak, tilted-centred
  and spread rigs): the projected `δ₁` gives the same `M` to the fourth
  digit.
- **Exact sum.** So `δ₁ = U z`, `U = Σ_{·,shared} L⁻ᵀ`, `z ~ N(0, I_s)`,
  `w₂ = ½ Σᵢⱼ zᵢ zⱼ Cᵢⱼ` with `Cᵢⱼ = P a(uᵢ, uⱼ)`,
  `P = −L⁻¹ [H⁻¹ Jᵀ K]_shared`, and by Isserlis
  `M = ¼ (b bᵀ + 2 Σᵢⱼ Cᵢⱼ Cᵢⱼᵀ)`, `b = Σᵢ Cᵢᵢ`. `a(v, v)` is the central
  second difference `r(θ̂ ⊕ v) + r(θ̂ ⊖ v) − 2 r̂` at one σ (the odd orders
  cancel), `a(uᵢ, uⱼ)` follows by polarization from `v = uᵢ + uⱼ`:
  `s (s + 1)` residual evaluations, each reduced by `P` as it is made. The
  residual blocks are evaluated in fixed chunks of 256 over threads and the
  chunks summed in order, so the result does not depend on the thread
  count.
- **Sampling rejected.** Drawing `δ₁` (two residual evaluations a draw)
  estimates a fourth moment of the noise; for one dominant quadratic form
  the relative standard deviation per draw is `√96 / 3 ≈ 3.3`. On the weak
  rig the worst ratio came out 1.59, 4.08, 3.20 and 2.82 with 16, 32, 64
  and 256 draws (one fixed seed), against 2.83 exact.
- **Cost.** Release build, 12 threads: a two-camera rig with 48 views
  (22 shared parameters, 9216 residuals, 507 evaluations) 45 ms, against
  0.16 s for the whole calibration (the per-camera planar stages add 5 ms
  each); a single camera with 32 views of 12 × 9 corners (8 shared) 5 ms of
  0.055 s. It grows as `s²` times the residuals: a four-camera rig with 50
  shared parameters needs 2550 evaluations. Above 64 shared coordinates it
  is skipped (`None`): a bundle adjustment's points count as shared, and
  with 40 points (154 coordinates) the 23 870 evaluations per adjustment
  kept the bundle-adjustment Monte-Carlo test (500 adjustments, release)
  running for over ten minutes. Noise-free
  data is skipped too: when no shared σ exceeds `1e-9` of its value, steps
  of one σ are lost in the residuals' rounding. A hand-eye solve that
  re-weighs its robot-pose priors (up to eleven re-solves) predicts it once,
  for the solve it reports, from a fresh linearization there.

Validation (`vision-calibration/tests/second_order_error.rs`, `--ignored`):
300 noise realizations per scene, each calibrated by the public workflow;
measured NEES per parameter (mean ± standard error) and the worst scatter
ratio (the top eigenvalue of the whitened errors' second moment, whose
sampling edge with these counts is about 1.27 for 22 parameters and 1.16
for 8) against the prediction (mean NEES; median worst ratio and its 5–95 %
range over the realizations). Stereo: the rig of the facade's tests, eight
views, Gaussian noise; tilts of up to `0.2 · tilt` rad, the board moved off
the centre by 12 cm and 9 cm times `offset`. Planar: the `capture_planning`
camera, 16 views of a 12 × 9 board, ±0.35 px uniform noise.

| Scene | NEES/k measured | predicted | worst ratio measured | predicted |
|---|---|---|---|---|
| stereo, tilt ×1, centred, 0.3 px | 1.638 ± 0.085 | 1.599 | 3.00 | 2.83 (2.70–2.99) |
| stereo, tilt ×1, centred, 0.1 px | 1.059 ± 0.024 | 1.069 | 1.40 | 1.35 (1.33–1.37) |
| stereo, tilt ×1, centred, 0.03 px | 1.001 ± 0.019 | 1.006 | 1.24 (edge) | 1.04 (1.03–1.04) |
| stereo, tilt ×1.5, centred, 0.3 px | 1.270 ± 0.047 | 1.227 | 2.05 | 1.87 (1.79–1.94) |
| stereo, tilt ×2.5, centred, 0.3 px | 1.150 ± 0.035 | 1.109 | 1.66 | 1.45 (1.40–1.48) |
| stereo, tilt ×1, off centre, 0.3 px | 1.096 ± 0.026 | 1.106 | 1.56 | 1.55 (1.51–1.59) |
| stereo, tilt ×2.5, off centre, 0.3 px (spread) | 1.016 ± 0.020 | 1.014 | 1.27 (edge) | 1.06 (1.06–1.06) |
| planar, quadrants, tilt 0.05 rad | 36 ± 35 (median 0.92) | median 1.14 | 16.8 | 1.45 (1.30–1.65) |
| planar, quadrants, tilt 0.1 rad | 0.991 ± 0.029 | 1.001 | 1.10 (edge) | 1.00 |
| planar, quadrants, tilt 0.2 rad | 1.003 ± 0.029 | 1.000 | 1.10 (edge) | 1.00 |
| planar, quadrants, tilt 0.35 rad | 1.011 ± 0.029 | 1.000 | 1.11 (edge) | 1.00 |
| planar, centre, tilt 0.35 rad | 0.940 ± 0.027 | 1.000 | 1.17 (edge) | 1.00 |
| planar, centre, tilt 0.1 rad | 0.943 ± 0.029 | 1.000 | 1.17 (edge) | 1.00 |

- The prediction tracks the NEES within 1.2 standard errors in every
  stereo scene, and its excess scales with the noise variance as the
  second order must (`λ_max` 7.0, 0.82, 0.08 at 0.3, 0.1, 0.03 px).
- The combination named on the weak rig is `+1.00 cam1.cam_se3_rig.ry
  +0.78 cam1.cx −0.64 cam0.cx`: camera 1's yaw against the difference of
  the principal points, the one the earlier diagnosis found by hand. Tilt
  alone (×2.5, centred) leaves it at 1.45; moving the board off the centre
  alone leaves `cx₁ − cx₀` at 1.55; both together bring it to 1.06.
- Planar at 0.05 rad (3°): σ(fx) is tens of pixels and a few realizations
  land far off (mean NEES 36, median 0.92); the prediction warns there
  (1.30–1.65), naming `fy − fx` with `k1`, `k2`. The centred planar
  scenes' NEES of 0.94 is two standard errors below 1; a second-order term
  only adds, so it does not account for that.
- **Threshold.** The quality check warns above 1.2: the scenes the
  covariance describes predict at most 1.06 (95th percentile), every scene
  measured beyond it predicts 1.30 or more (5th percentile); the threshold
  sits 0.14 above the one and 0.10 below the other.

## Per-point covariance (whitening)

When the observations state `Σᵢ` per point, the reprojection residual is
`rᵢ = Lᵢ eᵢ`, `LᵢᵀLᵢ = Σᵢ⁻¹` (upper Cholesky factor of the inverse, computed
in closed form: `l₀₀ = √(yy/det)`, `l₀₁ = −xy/√(yy·det)`, `l₁₁ = 1/√yy`). If
the stated covariances are right up to a common factor, `Σᵢ_true = σ₀² Σᵢ`,
the whitened residuals are i.i.d. with variance `σ₀²`, which is exactly the
model above with one family: the sandwich, the dof factor and the
median-based diagnostic apply unchanged, and the diagnostic becomes `σ̂₀`
(reported as `NoiseLevel::Sigma0`). An input is all whitened or all pixel
(see ADR 0026): a pooled family needs one unit.

`σ̂₀` reads below 1 even with exact covariances: the residuals at the
optimum have variance `(m − n)/m` (the covariance's `m/(m − n)` corrects
for it; the diagnostic does not). With `m = 1620`, `n = 68`, that is 0.979,
against 0.976 measured.

Study (`optim/tests/feature_covariance.rs`, `--ignored`): per-point
covariances fixed across seeds, major-axis σ uniform in 0.1–1 px, minor axis
1–4× smaller, orientation uniform; noise `R diag(σ₁, σ₂) z`, `z ~ N(0, I)`,
SplitMix64-keyed Box–Muller per (seed, camera, view, point). Each seed
solves the same pixels twice, whitened and with no covariances (uniform).
1000 seeds per scene:

| Scene | σ̂₀ (mean ± sd) | predicted σ / MC σ | normalized-error RMS | within 2σ | RMSE whitened / uniform |
|---|---|---|---|---|---|
| Planar, Brown-Conrady, 10 views of a 9×9 board (8 parameters) | 0.976 ± 0.029 | 0.964–1.041 | 0.961–1.038 | 95.4 % | 0.326–0.411 |
| Rig extrinsics, 2 cameras, intrinsics free, cam0 fixed (22 parameters) | 0.986 ± 0.020 | 0.962–1.038 | 0.963–1.041 | 95.2 % | 0.313–0.398 |

At 200 seeds the planar ratios spread 0.82–1.09 (`cy`, `p1` low): the
Monte-Carlo σ alone has a 5 % standard error there, so the ±10 % gate runs
at 500 seeds by default. The efficiency gain is large because the stated σ
span a factor of 10 (variance 100): the uniform solve gives the 1 px points
the weight of the 0.1 px ones. The always-on test is a 12-seed planar run
with loose bounds.

## Coordinates

- SE(3): right perturbation, `[δθ, δt]` in the source frame of `a_se3_b`.
  Converting to the left perturbation (a change of frame) is the adjoint,
  `Σ_left = Ad_T Σ Ad_Tᵀ`.
- Laser plane: ambient `[n, d]` with `∂(n, d)/∂(δ, δd) = diag([b₁ b₂], 1)`.
  The 4×4 block has rank 3, with its null direction along `n`.
- Fixed coordinates have no rows or columns in `H`. Inverting `H` over the
  free coordinates gives their covariance conditional on the fixed values,
  which is never larger than the marginal would be.

## Identifiability and rank deficiency

What each family leaves unobservable, and how the result reports it. The
gauge analysis is in the family's own note.

- **Planar and Scheimpflug intrinsics**: no gauge. Views of one board
  orientation, or all fronto-parallel views, leave `fx`, `fy` and `cx`, `cy`
  nearly unobservable. A tilt and the principal point trade off when the board
  covers a small part of the image. Expect large `σ` and strong correlations,
  not `RankDeficient`.
- **Rig extrinsics**: the reference camera is fixed (the rig-frame gauge), so
  extrinsic covariances are relative to it.
- **Hand-eye**: all motions about one axis leave the hand-eye translation
  along that axis and the spin about it unobservable (`hand-eye.md`). This is
  the expected `RankDeficient` case.
- **Robot-pose corrections**: every view's correction is free. With the
  camera pose of each view fixed by its corners, a change of the hand-eye
  and target poses can be absorbed view by view by the corrections, so those
  12 directions (6 + 6) are determined by the priors alone: the hand-eye and
  target σ scale with the priors' σ, not with the corner noise. The target
  in the base frame inherits the robot's absolute rotation error, a common
  rotation of all corrections about the base origin: its translation σ is
  about `σ_rot / √views` times the target's distance from the base.
  Fixing view 0's correction (the earlier gauge choice) took that view's
  robot pose as exact and dropped its error from the covariance.
- **Laser**: a plane seen from a single board pose is underdetermined. The
  S² sign is a discrete gauge and does not affect the covariance.

## Evidence

Each gate is a seeded Monte-Carlo test: `N ≥ 200` noise realizations of a
synthetic scene, solved by the standard pipeline. It compares the predicted
`σ` (the mean of the per-run predictions) with the empirical standard
deviation of the estimates, per labelled coordinate, and checks the
normalized estimation error squared against `χ²_k`, `k` the covariance's
rank (a plane normal's three components have rank 2). The NEES is computed
on the correlation matrix, so the rank does not depend on units. The plug-in
covariance, evaluated at each run's estimate, puts the mean NEES a few
percent above `k`, an offset that more runs do not shrink, so the
`optim/tests/uncertainty.rs` gates accept the wider of three standard errors
and the σ tolerance.

| Family | Scene | Gate | Result |
|--------|-------|------|--------|
| Planar intrinsics | 8 views of an 8×6 board, ±0.5 px uniform noise, 300 runs | σ within ±10 %; NEES mean within 3 standard errors of χ²(8) | σ 0.94–1.04, NEES 8.07 |
| Planar intrinsics, outliers | 5 % displaced 10–30 px, Huber / Cauchy (1 px), 200 runs | σ within ±20 %; NEES as above | Huber σ 0.91–1.00, NEES 8.55; Cauchy σ 0.95–1.05, NEES 7.98 |
| Scheimpflug intrinsics | 10 views of a 9×9 board, tilt (0.05, −0.02) rad, ±0.5 px uniform noise, 200 runs (`optim/tests/uncertainty.rs`) | σ within ±10 %; NEES as above | σ 0.90–1.04 (fx…tilt_y), NEES 8.75 |
| Rig extrinsics | 2 cameras (intrinsics free), 10 views of a 9×9 board, ±0.5 px, 200 runs; `cam1.cam_se3_rig` through the inverse-pose adjoint | σ within ±10 %; NEES as above | σ 0.95–1.08 (22 parameters), NEES 22.37 |
| Hand-eye, exact robot poses | eye-in-hand, intrinsics free, 10 poses, ±0.5 px, 200 runs | σ within ±10 %; NEES as above | σ 0.93–1.07 (20 parameters), NEES 19.93 |
| Hand-eye, robot-pose priors | as above, robot poses perturbed with the priors' σ (0.5°, 1 mm; view 0 exact) and refined, 400 runs | σ within ±10 %; NEES as above | sandwich σ 0.93–1.05, NEES 20.91; inverse-information form 0.64–1.07 (rejected) |
| Laserline device | 10 views of a 9×9 board, laser sheet crossing the axis at 0.5 m, ±0.5 px uniform noise on corners and laser pixels, laser loss Huber 1 px (the default), 400 runs | σ within ±10 %, two families; NEES as above | σ 0.99–1.07 (12 parameters, rank 11), NEES 11.84; with Huber 0.01 px, nearly L1, `plane.d` 1.11 and the plane less precise (σ(d) 1.58e-4 against 1.45e-4) |
| Projection σ | the Scheimpflug scene above, 744 × 516 image; rays fixed by the true camera at the centre, two opposite corners (outside the boards' coverage) and an interior node, 200 runs | major-axis σ within ±10 % of the scatter of the projected pixel | ratio 0.94–0.97; σ ≈ 10.5–11.3 px everywhere, set by σ(cx) 9.3, σ(cy) 10.0 (ρ(cx, tilt_y) = −0.99) |
| Synthetic suite entries | six frozen scenes of the solver benchmark (0.5 px), one realization each, default configs | every parameter within 5σ of the truth (`suite check`) | planar 1.2σ (its view scatter, 2.5, passes the significance test by chance), Scheimpflug 1.5σ, hand-eye 1.2σ, rig 2.1σ, laserline 2.2σ, joint rig hand-eye laserline 3.0σ (`cam0.plane.nx`) |
| Quality verdict | 20 views of a 9×7 board on a 1280 × 960 camera, 0.1 px Gaussian noise, spread over the image or bunched in its top-left quadrant (`analysis/quality/tests.rs`) | spread passes every check; bunched fails coverage | spread: coverage 100 %, projection σ ≤ 0.70 px, verdict pass; bunched: coverage 25 % (fail), projection σ 3.88 px (warn) |
| Next-view prediction | 6 tilted views of a 9 × 7 board over the central part of a 1280 × 960 image, 0.1–0.3 px Gaussian noise, 5 seeds; Brown-Conrady, division, Scheimpflug; best-, median-, worst-ranked candidate and best three (`analysis/next_view/tests.rs`) | predicted σ per parameter and max projection σ against the re-solve at the current σ_eff, within 10 % on average; best candidate's real reduction above the worst one's | σ 0.5 %, 0.1 %, 2.1 % (worst case 13.5 %); max projection σ 0.5 %, 0.0 %, 1.2 %; best above worst in all 15 scenes |
| Robot pose prediction | two-camera rig (Brown-Conrady), 9 × 7 board, 6 base robot poses, 0.2 px Gaussian noise, robot error 2e-4 rad / 0.2 mm where corrected; eye-in-hand and eye-to-hand, robot poses exact or corrected, 3 seeds; best-, median-, worst-ranked of 12 candidates and best three (`analysis/next_view/rig/tests.rs`) | predicted σ per parameter against the re-solve at the current σ_eff, within 10 % on average; best candidate's real `ln det` reduction above the worst one's | σ 0.1–1.2 % on average (worst parameter 9.6 %); best above worst in 12/12 scenes; the rebuilt information reproduces the solver's covariance to 1e-6 with exact robot poses, 0.05 in correlation with corrected ones |
| Whitened reprojection | planar and 2-camera rig, per-point covariances 0.1–1 px, anisotropy up to 4:1, 1000 runs (see "Per-point covariance") | σ̂₀ within 5 % of 1; σ within ±10 %; normalized RMS within ±10 %; within-2σ 95.4 ± 2 %; RMSE below the uniform solve | σ̂₀ 0.976, 0.986; σ 0.96–1.04; RMSE 0.31–0.41 of uniform |
| Bundle adjustment, calibration as prior | stereo rig calibrated per run from 8 views of an 8×6 board that fill the image (tilts ≤ 0.5 rad), 0.3 px Gaussian; 3 captures of 40 points at 0.3 px; `Use::Prior`, 500 runs (`vision-calibration/tests/bundle_adjust_uncertainty.rs`) | refined `fx` scatter/stated within ±10 % (3 standard errors); refined-rig NEES/22 within ±10 % | `fx` 0.95, 0.95 (second seed set 0.94, 0.96); NEES/22 1.004 (0.995); calibration NEES/22 0.993 |
| Second-order error | stereo rig over tilt, placement and noise; planar camera over tilt and placement; 300 runs each (`vision-calibration/tests/second_order_error.rs`, see "Second-order error") | predicted NEES/k against the measured mean; a weak and a spread calibration through the quality report (always-on) | within 1.2 standard errors (stereo NEES/22 1.01–1.60 predicted, 1.00–1.64 measured); weak warns at 2.8 naming camera 1's yaw and the principal points, spread passes at 1.06 |
| Backend parity | planar, with and without Huber | tiny-solver vs factrs `Σ` within 1e-6 relative | pass |
| Backend parity, whitened factor | every camera model × chain, `L` upper triangular with an off-diagonal term (`backend/parity_tests.rs`) | residual, Jacobian and cost equal in both backends | pass |
| Rank deficiency | one camera through two free SE(3) blocks (a 6-DOF gauge) | `RankDeficient` naming the gauge blocks | pass |
| Rank deficiency | joint rig hand-eye laserline, eye-to-hand, robot rotating about z only | `RankDeficient` naming the hand-eye and target translations along z | pass (`rig_se3_base.tz`, `gripper_se3_target.tz`) |

## Design measurements

The numbers behind design choices that ADR 0026 states without them.

### View scatter per parameter group

One `k` scales every parameter. Do the groups scatter alike, and would a
factor per group state honest covariances? Groups: the cameras (pooled: one
camera has 8–10 directions, and its ratio is as noisy as a whole set's), the
rig extrinsics, and the hand-eye with the target pose (a robot pose sees
only their product). All numbers below are measured; the harness is
`crates/vision-calibration-bench/examples/view_scatter_study.rs` at commit
`600e996e` (`-- ratios <ids>`, `-- split ds8 60`, `-- split kuka_1 200`,
`-- mc single|rig robot|warp|field <views> <trials>`). `C D² Cᵀ` as a
method, with its tests, is at `7ff703b7`.

- **Ratios.** `total` is `k` with the steps projected on the group's own
  marginal, `R = Σ_gg^{-1/2} P_g`. `added` is `k` over the group's rows of
  `C⁻¹`, `Σ = C Cᵀ` with the groups ordered camera, rig, hand-eye, laser: the
  part of the group's error that does not regress on the groups before it.
  The size-weighted mean of the unthresholded `added` is `k` exactly. Each
  is tested against its own null, whose three moments are those above with
  `R B_v Rᵀ` and `R A_v` for `B_v` and `A_v`.

| total / added (97.5 % threshold of total) | cameras | rig | hand-eye | `k` |
|---|---|---|---|---|
| `ds8`, 33 views | 48.0 / 48.0 (1.69) | 90.7 / 115 (1.48) | 7.48 / 0.76, not significant (1.35) | 53.0 |
| `kuka_1`, 30 views | 5.36 / 5.36 (1.45) | – | 2.20 / 1.73 (1.37) | 3.18 |
| `stereo_rig`, 20 | 8.68 / 8.68 (1.36) | 2.71 / 5.03 (1.47) | – | 7.68 |
| `opencv_stereo`, 13 | 5.45 / 5.45 (1.66) | 4.40 / 7.50 (1.72) | – | 6.01 |
| `opencv_fisheye_stereo`, 34 | 15.5 / 15.5 (1.58) | 14.4 / 27.0 (1.50) | – | 18.7 |

  So they do not scatter alike. On `ds8` the excess is in the cameras and,
  more, in the rig extrinsics; the hand-eye's follows from theirs. On
  `kuka_1` the hand-eye adds scatter of its own.
- **Three covariances**: the single `k`; `D Σ D`, each group's rows and
  columns scaled by its `√total`; and `C D² Cᵀ`, the `added` ratios on the
  factor (which keeps the regressions between groups). Mean `z²` per
  dimension, 1 when honest:

| | single | `D Σ D` | `C D² Cᵀ` |
|---|---|---|---|
| `ds8`, 60 split halves: cameras | 0.59 | 0.64 | 0.64 |
| rig | 1.10 | 0.64 | 0.82 |
| hand-eye | 0.11 | 0.83 | 0.38 |
| all jointly | 0.64 | **7.89** | 0.62 |
| pixel transfer between cameras | 1.07 | **0.05** | 0.83 |
| target predicted in a camera, px | **0.02** | **0.04** | 0.48 |
| seen point in the gripper frame | 0.10 | 0.57 | 0.33 |
| `kuka_1`, 200 split halves: camera | 1.36 | 0.77 | 0.77 |
| hand-eye | 0.57 | 0.87 | 1.08 |
| hand-eye, mean of its parameters' `z²` | 0.68 | 1.05 | **1.49** |
| all jointly | 0.80 | 0.75 | 0.93 |
| target predicted in a camera, px | 0.33 | 0.44 | 0.81 |
| seen point in the gripper frame | 0.81 | 1.21 | **1.71** |
| synthetic, one camera, 400 runs, smooth error field per view: camera | 2.41 | 1.01 | 1.01 |
| hand-eye | 0.31 | 1.05 | 0.52 |
| all jointly | 1.01 | 1.30 | 1.01 |
| synthetic, two cameras, 200 runs, the same field: cameras | 0.98 | 0.89 | 0.89 |
| rig | 1.38 | 0.91 | 0.93 |
| hand-eye | 0.11 | 0.93 | 0.37 |
| all jointly | 0.89 | **7.99** | 0.96 |
| synthetic, two cameras, 200 runs, modelled errors only: all jointly | ≤ 1.13 | **1.85** | ≤ 1.14 |

  Split halves of one set measure the same variation between views as the
  jackknife, so the agreement of a group's own row with `D Σ D` is close to
  a tautology there; the synthetic truth confirms it independently, and the
  rows across groups are a real test.
- **`total` is right about its own group only.** `D Σ D` states each
  group's marginal honestly and breaks the cancellation between groups (a
  principal point against a camera's rotation in the rig). It fails even on
  data that fit the noise model, where 3–4 % of the groups are scaled by
  chance.
- **`C D² Cᵀ` was not adopted.** It is the best of the three on `ds8` and
  the synthetic fields. On `kuka_1`, the only real set with one camera and a
  robot, it turns conservative hand-eye variances into optimistic ones
  (1.49 and 1.71 above; over 21 other splits one target translation reaches
  `z²` 8.4 where the single `k` gives 3.3). It also depends on the order of
  the groups, a convention. Two real sets that disagree do not carry a
  second covariance. The halves' noisy ratios (the hand-eye's `added` is
  significant in 51 % of them) explain part of it: with the full set's
  ratios the two figures are 1.39 and 1.56. *Hypothesis*: it is honest on
  independent captures; several of one hand-eye rig, 30 views or more each,
  decide it.
- **Modelled errors** (robot 0.03° and 0.2 mm per axis, 20 views, 400
  runs): a `total` is significant in 4.0 % (camera) and 1.2 % (hand-eye) of
  the runs, two cameras 3.0–4.0 %; the single `k`'s σ stays honest
  (0.95–1.13). Robot stations with five times the error (1 in 5) are
  absorbed by the estimated prior: no group scatters.

- **Re-derived independently** from the released Python package, with a
  real refit per left-out view in place of the jackknife's one step, and
  `E[Σ_J]` not subtracted (so a little higher): `ds8` 49 / 92 / 7.8
  (cameras / rig / hand-eye), `kuka_1` 5.6 / 2.9. Other split halves, scaled
  by the full set's ratios: `D Σ D` jointly 29 on `ds8` (40 splits), where
  the single `k` gives 0.69; `C D² Cᵀ` for the hand-eye on `kuka_1` 1.65
  over its parameters (200 splits), the single `k` 0.82.

Pinned by `bench/tests/view_scatter_groups.rs`.

### Robot-pose priors

- Weighing pixels at 1 px against the priors makes the priors relatively too
  strong with sub-pixel corners: robot error leaks into the camera
  parameters, and with view 0 fixed the hand-eye σ came out 2–2.6× too small
  on synthetic scenes. Weighing at the data's σ̂ fixes both.
- Exact robot poses put the robot's error into every corner of a view as a
  shared error, which the covariance counts as independent noise: σ is too
  small by about `√(corners per view)`.
- `σ_px` is taken from one re-solve at the first solve's σ̂ (floored at
  0.01 px so noise-free data keeps its priors); a second re-solve moved
  nothing measurable.

### Quality-report calibration

- The variance-factor test gives each family its share of the residual
  degrees of freedom, scaled by 0.3675, the Gaussian efficiency of the
  median-based σ̂, so the χ² range matches the scatter of the estimator it
  tests.
- Computing the covariance costs one extra linearization, assembly and
  factorization: about 1.2–1.6× the solve time.

### Next-view prediction

- **Current information.** Using `Σ⁻¹` instead of rebuilding the existing
  views' information `S_A` from the export: the two agree to
  `‖Σ S_A / σ² − I‖` of 4e-7–3e-6 over ten seeds, the precision of the
  solve's own inversion.
- **Scale.** `σ² = tr(Σ S_A) / n` recovers the sandwich's effective noise
  `σ_eff` from the export alone. The reported median-based σ̂ was
  0.93–1.01× `σ_eff` over ten seeds at 0.2 px, which would mis-weight a
  candidate by up to 7 %.
- **Ranking.** The best candidate's real reduction of the maximum projection
  σ exceeds the worst one's in every scene (Brown-Conrady at 0.2 px: 1.85
  against 0.35 px of 4.9 px).
- **Limit.** With six views bunched around the centre (corners extrapolated
  to 60 px σ at 0.3 px noise) the predicted σ deviated 20–33 % from the
  re-solve, and one re-solve's distortion moved far enough that its
  projection map folded over. The prediction is first order: for refining a
  calibration that already determines the camera roughly.

### Calibration priors in bundle adjustment

A refined camera under `Use::Prior` scattered 8–10 % more than its stated σ,
and more than the calibration's own `fx` (8.2 against 7.7 px), with the
stereo calibration's views centred and tilted by at most 0.2 rad. The
measurements that located the cause, 300 runs each unless stated:

- **The calibration's joint error.** Every one of its 22 parameters
  scattered as stated (0.98–1.09), but NEES/22 was 1.64: along two
  combinations, camera 1's yaw against `cx₀ − cx₁` (and its pitch against
  `cy₀ − cy₁`), the whitened error variance was 9.0 and 6.1 (2.5–3× in σ),
  with no bias. These views barely separate the principal point from the
  camera's rotation (σ(cx) 5.1 px, σ(ry) 9.2 mrad).
- **Not the covariance.** A finite-difference Jacobian of the same problem
  gives the reported covariance up to the σ̂ factor (generalized eigenvalues
  0.96–1.02, equal across all 22), and an independent rig adjustment built
  with the public problem builder, started from the truth, lands on the
  workflow's estimate (whitened distance 0.01–0.04) with the same NEES.
- **Second order.** The same problem at 0.3× and 0.1× the pixel noise has
  NEES/22 1.05 and 1.00, top eigenvalue 1.8 and 1.5 (the sampling edge for
  22 dimensions over 300 runs is 1.62): the excess is the second-order
  terms of large, cancelling errors (`δfx·δry`), whose variance grows as σ⁴
  against the first order's σ².
- **The prior is exact in the linear regime.** With the prior drawn exactly
  from `N(truth, Σ)` (1000 runs), the refined `fx` still scattered 1.11×
  its σ with this `Σ`; with `Σ` scaled by 0.01 the ratio was 1.00 and the
  posterior NEES over all 64 parameters (points, captures, rig) 1.005, at
  the scene's noise and at a tenth of it. Prior weighting, the whitening
  `L⁻¹(c − c₀)`, the SE3 tangent and the scale gauge are right; the size of
  the calibration's errors is what breaks the Gaussian.
- **The indicator.** The covariance's `second_order` prediction (above)
  reproduces this from the result alone: 2.83 against the measured 3.0 on
  these views, 1.06 on the spread ones, and the quality report warns.
- **The fix is the calibration.** Views that fill the image with tilts up to
  0.5 rad give σ(cx) 3.9 px, σ(ry) 3.2 mrad and NEES/22 1.016, top
  eigenvalue at the sampling edge; the refined `fx` then scatters 0.94–0.96×
  its σ and the refined rig's NEES/22 is 1.00. The test uses those views;
  its scene went from ten points to forty so that the adjustment sharpens
  the rig measurably (σ of `k2` and of camera 1's `ty`, `tz` down 23–36 %),
  which ten points did not.
- **View-scatter false alarms.** On these exact-noise synthetic runs the
  view-scatter test fired in 9 of 500 calibrations, each inflating the
  covariance about 4.8×. That overstates the calibrations' `fx` σ by about
  3 % on average, which the refined `fx` ratios (0.94–0.96) inherit.

## Limitations

- **Conditional covariance**: staged problems whose final stage holds earlier
  outputs fixed under-report `σ` for what depends on them.
- **Target geometry is exact**: board manufacturing and flatness errors are
  not modelled, and neither is robot-pose noise beyond the correction priors.
- **First order only**: strongly non-linear directions (wide-angle
  distortion at the image edge) are approximated by their linearization.
  So are the combinations a weak calibration pins down from large,
  cancelling errors: centred, mildly tilted views put a stereo calibration's
  error at 2.5–3× its σ along two of them, which a consumer that takes the
  whole covariance as a Gaussian (a bundle-adjustment prior) inherits. The
  covariance is not corrected for it; `second_order` predicts it and the
  quality report warns (see "Second-order error").
- **Projection σ is camera-frame**: it includes the principal-point error a
  re-estimated camera pose would absorb. On `stereo_rig` with the intrinsics
  refined in the rig solve it is 0.74 px at the centre (σ(cx) 0.75) and
  2.4 px at the corners the boards did not reach.

## Open questions

Moved from the backlog, which keeps the tasks; each names its entry.

- **A composed laser covariance without a second-order term** (derived;
  UQ-SECOND-ORDER-COMPOSED). A rig laserline device covariance that joins
  its planes to the upstream calibration's (`laserline_rig_bundle.rs`)
  has `second_order: None`, so its quality report says
  `covariance_linearity` is not applicable even when the upstream warned.
  The cameras' block is the upstream's marginal, so the upstream's
  `max_scatter_ratio` is a lower bound of the joint's.

- **A non-positive mean `ψ′`** (derived; UQ-ROBUST-KAPPA). Under a
  redescending loss (Cauchy, Arctan) with heavy outliers, a
  one-dimensional residual family can have a mean `ψ′` at or below zero:
  `(1 − u)/(1 + u)²` per Cauchy residual at `u = s/c² > 1`.
  `family_moments` (`backend/covariance.rs`) clamps it to
  `f64::MIN_POSITIVE`, so the sandwich comes back scaled by about `1/κ²`
  instead of unavailable.
- **Discounting the view scatter in the robot prior** (measured;
  UQ-ROBOT-SIGMA-SCATTER-DEFAULT). `discount_view_scatter`
  (`robot_poses.rs`, `estimated_priors`) is measured only on the
  single-camera eye-in-hand synthetic scene of
  `view_correlated_noise_study` (`optim/tests/robot_pose_priors.rs`), at
  view scatters of 3–9 (tiles) and 40–80 (radial). On `kuka_1` (view
  scatter about 4) it is barely resolved (c = 46.8 against 2·se = 42.3)
  and moves `base_se3_target.tz` by 3.6σ, with no ground truth.
- **Hand-eye z-scores under robot error** (measured; UQ-HANDEYE-ROBOT-Z).
  On the synthetic rig hand-eye scene (`bench/tests/rig_handeye_sigma.rs`)
  with robot error 0.2° and 1 mm, the hand-eye and `base_se3_target`
  z-scores read about 1.07–1.18, camera extrinsics freed or held alike,
  against 0.93–1.05 without robot error. *Hypothesis*: the estimated
  robot-prior σ of the variance-component loop
  (`robot_poses::solve_weighted`); an oracle column with the true robot σ
  as fixed priors decides it.
- **The joint laser weight's unit** (study numbers, not re-run;
  UQ-LASER-WEIGHT-UNITS). `laser_weight` (default 1e4,
  `rig_handeye_laserline/problem.rs`, `JointOptimizeConfig`) is sized for
  the point-to-plane residual in metres; with `line_dist_normalized`
  (pixels) it over-weights the laser residuals by orders of magnitude. A
  Monte-Carlo study (n = 180, `synth_rig_handeye_laserline`'s scene with
  the line residual) reported a NEES of about 4.9 at the default weight and
  about 1 at weight 1.
- **The MAD scale under uniform noise** (derived; UQ-MAD-SIGMA-UNIFORM).
  `noise.sigma` is `1.4826 · MAD` (`family_noise`), Gaussian-consistent.
  Under uniform pixel noise (the synthetic scenes') it reads about 28 %
  high: the MAD of a uniform of σ 1 is `√3/2`, and `1.4826 · √3/2 ≈ 1.28`.
  The covariance uses the variance factor and is unaffected, but the
  robot-prior weighting's `pixel_sigma` (`problems/robot_poses.rs`) takes
  the MAD figure, so on such data the robot poses are weighed against a
  pixel noise 28 % too large.
- **The residual map's shift over refits** (measured;
  RESID-MAP-SIGNIFICANCE; the refit numbers are also in ADR 0034). A
  parameter-noise term was the candidate fix for a noisy map lying more
  than 3 SE from a noise-free refit's map at 12 % of nodes. The refit
  Monte-Carlo (`residual_map_standard_error_over_refits`, thin prism
  fitted with Brown-Conrady, 40 draws, `RobustLoss::None`) shows the
  opposite of what that term would correct: the map scatters 0.12–0.59×
  its stated SE (the camera parameters absorb each draw's image-fixed
  noise), while the draws' mean sits a median 1.7 and up to 5.8 SE from
  the noise-free refit's map at a 352 px kernel (0.3 / 2.5 at 160 px).
  *Hypothesis*: a second-order noise bias of the misspecified fit. A
  parameter-noise term in `V̂` would make the already conservative error
  more so.
- **Comparing runs** (the measurements are in ADR 0035).
  - Exclusions chosen from the residuals (the worst 1–5 % of features, the
    worst views): a nested test of such a pair rejects 25–43 % under a
    correct model (measured in review; COMPARE-SCREENING).
  - The camera-parameter joint test still over-rejects for whole-view
    drops after the common-point fix. *Hypothesis*: the generalized
    inverse keeps weakly growing directions of `A_s⁻¹ − A_l⁻¹` whose small
    variance the linearization does not hold to, and they inflate `χ²`
    beyond the per-parameter margins. Decided by the joint `χ²` and its
    eigen-directions' z at the common point, with a cut on each
    direction's relative growth (COMPARE-NESTED-JOINT).

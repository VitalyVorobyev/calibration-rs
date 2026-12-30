# Math notes — the proof-pack standard

Each algorithm family has a **proof pack**: the minimum evidence that the
family is *sound* — not merely "tests pass", but "we can state what the
algorithm assumes, what it cannot observe, and how it degrades":

1. **Math note** (`docs/notes/<family>.md`, 1–3 pages): the model
   equations, the optimized cost, identifiability / degeneracy analysis
   (what is unobservable and why), gauge freedoms, and noise sensitivity.
   Written against the code — cite the modules that implement each
   equation.
2. **Synthetic-GT matrix test**: a ground-truth parameter grid × noise
   levels, every cell built with `vision_calibration::synthetic`
   (deterministic noise via `UniformPixelNoise`,
   `planar::project_views_noisy`) and pushed through the *standard*
   pipeline on both solver backends. Assert parameter recovery within
   stated tolerances and a residual consistent with the injected noise
   floor. Template: `crates/vision-calibration/tests/planar_intrinsics_matrix.rs`.
3. **Property tests** where a real invariant exists (round-trips, gauge
   invariance, rectification `|Δv|` bounds) — not where they would only
   restate the implementation.
4. **Regression gates**: a `calib-bench accept` entry (per-camera
   reprojection gate plus a committed Fit baseline) and/or a public
   regression-suite entry (`regression/suite.toml`, `calib-bench suite
   check`).

Initialization routines additionally get a **convergence-basin study**
(perturb the seed over a radius grid, measure gate-pass rate); the
Scheimpflug seeded init has one (`calib-bench basin`), the empirical
evidence behind ADR 0011.

## Regression baselines

- **Fit baselines** — `crates/vision-calibration-bench/baselines/`
  (committed; reprojection statistics only). `calib-bench accept` fails on
  drift beyond `--regression-tol` (default 5 %); a changed fit is accepted
  only by refreezing (`accept --freeze-baselines`) in a reviewed PR.
- **Performance baselines** — criterion's own mechanism, not committed
  (machine-specific): `cargo bench -p vision-calibration-linear --bench
  linear_init -- --save-baseline main` (likewise `-p
  vision-calibration-optim --bench ba_iter`), then `-- --baseline main` on
  the branch.
- **Solver benchmark** — `calib-bench solver run` / `compare` (see
  `calib-bench solver --help` and the `vision_calibration_bench::solver`
  module docs): every problem type on deterministic synthetic scenes,
  recording timing, a solver-independent objective and ground-truth
  errors. Compare timings only between runs on one machine. The reference
  backend comparison is
  `crates/vision-calibration-bench/results/solver-backends/compare.md`.

## Notes

- [Planar intrinsics](planar-intrinsics.md) — Zhang init + Brown–Conrady
  refinement (the template pack).
- [Scheimpflug intrinsics](scheimpflug.md) — the tilted camera: the tilt
  as a gauge without distortion (`K·H(τ) = K'·R(τ)`) and a decentred
  distortion with it, the map of σ(tilt), the ADR 0011 seeded solve and its
  basins (`calib-bench basin`), the rig cameras, when the data determine
  the tilt (ADR 0031: statistic, cost of fixing, priors, frames, the
  systematics safeguard), the tilt bias from an unmodelled
  defocus-coupled displacement, and the residual model and the origin of
  its field (ADR 0030 on hold).
- [Display and ring-grid targets](display-targets.md) — what a displayed
  target adds to the error: per-point offsets, the cover (ADR 0036), the
  blur shift (ADR 0037), and what private captures say about them.
- [Ring-grid centres](ringgrid-bias.md) — the detector's pack: the
  projective ellipse-centre bias removed inside `ringgrid`, the
  blur-gradient bias as a near gauge, the edge-centre floor, and the
  opt-in centre-covariance weighting.
- [Tilt from focus](tilt-from-focus.md) — per-marker blur fits the plane
  of sharp focus; the tilt it implies (direction with no datum, size with
  the pixel pitch and the pupil magnification) against the distortion
  route on exact thick-lens synthetic data and private captures; signed
  defocus against depth in the residual.
- [Scheimpflug literature](scheimpflug-literature.md) — the published
  statements of the tilt gauge and Steger's degeneracies, Steger's `d` as
  the pupil magnification, the ring-centre blur-gradient bias as a near
  gauge of `cy`, `fy` and the poses, blur as a calibration signal, and the
  depth-of-field wedge from the focus model.
- [Hand-eye](hand-eye.md) — closed-form init (Tsai–Lenz, Park–Martin,
  Daniilidis, Shah AX=ZB) + joint BA; motion-diversity identifiability,
  the methods' rotation-poor comparison, base-frame gauge, 180°-safe
  robot-pose ingestion.
- [Rig extrinsics](rig-extrinsics.md) — per-camera Zhang + linear rig init
  + joint BA; reference-camera gauge, co-visibility requirements,
  narrow-vs-wide baseline noise trade.
- [Laserline bundle](laserline-bundle.md) — S² plane block + 1D stripe
  residuals; stripe non-collinearity identifiability, the soft distance
  DOF, rig-axis reuse, how the laser term fixes metric rig scale.
- [Two-view / triangulation](two-view-triangulation.md) — 8/7/5-point
  solvers, pose recovery + cheirality, DLT+GN triangulation; parallax
  degeneracy made quantitative.
- [Rectification](rectification.md) — short pack: Scheimpflug tilt as a
  normalized-plane homography; row-alignment evidence.
- [MVG measurements](mvg-measurements.md) — object pose, laser points,
  metrology and the dense cloud: the implicit-function σ of each, the
  calibration's covariance as consider parameters, what each holds exact,
  the Monte-Carlo gates, and the drift-gated board measurement of the
  regression suite.
- [LM stopping rules](lm-stopping.md) — the shared Levenberg–Marquardt
  loop's stopping rules: the default stop on the step's length in σ units
  (`SigmaStep`), and the relative-step scale that stopped solves under held
  blocks before their first step (the rig laser plane stall).
- [Parameter uncertainty](uncertainty.md) — the covariance every
  calibration result carries, across all families.
- [Detector feature covariance on real data](feature-covariance-study.md) —
  pre-registered study: does weighting by the detector's corner covariance
  improve held-out geometry or the honesty of the stated σ? No; it advises
  against it, and finds the stated projection σ on public data 2–5 times
  short of the real split-half scatter for every arm without the
  view-scatter scaling; with it the pooled split-half `r` is 1.03
  ([uncertainty](uncertainty.md)).
- [Corner-localizer default](corner-localizer-study.md) — which corner
  localizer a chess-corner target should use on real images, without a
  truth: noise measures (refit, a rig's epipolar and board-length RMS),
  bias-sensitive ones (signed means, pixel locking, split halves) and a
  robot's prediction of held-out views, on the public chessboard datasets.
  The saddle point at radius 2 is less noisy and unlocked, not shown more
  accurate; what private captures say of ChArUco and PuzzleBoard; the
  owner's decision to change the chessboard and PuzzleBoard default in
  1.4.0, with the re-frozen baselines; what a default change costs users.

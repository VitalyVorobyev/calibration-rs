# Backlog

Open (`[ ]`) and parked (`[~]`) tasks only. Finishing a task deletes its entry
(AGENTS.md §11); the CHANGELOG and git history record what landed. Each
heading is a track of the [ROADMAP](ROADMAP.md), which gives its goal, gate
and phase; the last heading is the release. A parked entry says what reopens
it. Dependencies are named as `Needs: <ID>`.

## Parameter uncertainty (Phase 2)

Design: ADR 0026; evidence: `notes/uncertainty.md`.

- [~] UQ-RINGGRID-COV - The ring-grid detector reports the ellipse-centre
  covariance (cross-repo, ringgrid). Parked: the real-data study advises
  against weighting a calibration by the chessboard and ChArUco
  covariance, so a ring-grid one would only be a report. Reopen if a
  ring-grid weighting study is wanted, or if the view scatter on ring-grid
  data needs the detector's term.
- [ ] UQ-SECOND-ORDER-COMPOSED - A rig laserline device covariance that
  joins its planes to the upstream calibration's
  (`laserline_rig_bundle.rs`, `with_planes`, and
  `handeye_upstream_uncertainty`) has `second_order: None`, so its quality
  report says `covariance_linearity` is not applicable even when the
  upstream warned. The cameras' block is the upstream's marginal, so the
  upstream's `max_scatter_ratio` is a lower bound of the joint's: carry it
  (with the combination's labels mapped through the hand-eye to per-view
  poses) and the planes' own, marked as a bound, or compute the joint
  term from the upstream's residuals where the dataset runner has them.
  Gate: a Monte-Carlo NEES on a rig laser scene.
- [ ] UQ-ROBUST-KAPPA - Under a redescending loss (Cauchy, Arctan) with
  heavy outliers, a one-dimensional residual family can have a mean `ψ′` at
  or below zero (`(1 − u)/(1 + u)²` per Cauchy residual at `u = s/c² > 1`).
  `family_moments` (`backend/covariance.rs`) clamps it to
  `f64::MIN_POSITIVE`, so the sandwich covariance comes back scaled by about
  `1/κ²` instead of unavailable. Return a typed `UncertaintyUnavailable`
  reason there. Gate: a laser scene with a Cauchy loss and 30 % outliers
  reports the reason; no result with `κ` well above zero moves.
- [ ] UQ-ROBOT-SIGMA-SCATTER-DEFAULT - Decide whether the robot prior's
  `discount_view_scatter` (`robot_poses.rs`, `estimated_priors`) becomes the
  default. Today it is measured only on the single-camera eye-in-hand
  synthetic scene of `view_correlated_noise_study`
  (`optim/tests/robot_pose_priors.rs`), at view scatters of 3–9 (tiles) and
  40–80 (radial); on `kuka_1` (view scatter about 4) it is barely resolved
  (c = 46.8 against 2·se = 42.3) and moves `base_se3_target.tz` by 3.6σ with
  no ground truth. Turn it on only after (1) a sweep at `kuka_1`-like view
  scatter (about 4), (2) the same sweep over rig, eye-to-hand and rig laser
  hand-eye scenes, each with (3) an oracle column (the hand-eye solved with
  the true robot error as fixed priors), shows the hand-eye no further from
  the truth than the plain estimate's in any cell and the estimate never
  below the robot's error. Moving the default changes `kuka_1`'s reference.
- [ ] UQ-HANDEYE-ROBOT-Z - With nonzero robot error (0.2°, 1 mm) on the
  synthetic rig hand-eye scene (`bench/tests/rig_handeye_sigma.rs`), the
  hand-eye and `base_se3_target` z-scores read about 1.07–1.18, with the
  camera extrinsics freed or held alike, against 0.93–1.05 without robot
  error. The suspect is the estimated robot-prior σ (the variance-component
  loop of `robot_poses::solve_weighted`, see CAL-HANDEYE-REWEIGHT-STOP).
  Measure the z-scores with the true robot σ fixed as priors (an oracle
  column) before changing anything. Gate: hand-eye and target z within the
  ±0.12 band under robot error, at 200 draws.
- [ ] UQ-LASER-WEIGHT-UNITS - The joint rig laser stage's `laser_weight`
  default (1e4, `rig_handeye_laserline/problem.rs`, `JointOptimizeConfig`)
  is sized for the point-to-plane residual in metres; with
  `laser_residual_type = line_dist_normalized` (pixels) the same weight
  over-weights the laser residuals by orders of magnitude. A Monte-Carlo
  study (n = 180, `synth_rig_handeye_laserline`'s scene with the line
  residual) reported a NEES of about 4.9 at the default weight and about 1
  at weight 1 (study numbers, not yet re-run). Options: a per-residual
  default (a weight that follows the residual type, or `Option` with a
  documented default per type), or a typed error for the combination.
  Moving it changes a default, so it needs the measurement on both
  residuals and both camera kinds first. Gate: the stated σ of every
  parameter group within ±12 % of its Monte-Carlo scatter with the line
  residual at the new default (the `rig_handeye_laserline_sigma` harness).
- [ ] UQ-MAD-SIGMA-UNIFORM - The reported `noise.sigma` of a residual
  family is `1.4826 · MAD` (`family_noise`, `backend/covariance.rs`), the
  Gaussian-consistent scale. Under uniform pixel noise (the synthetic
  scenes') it reads about 28 % high (the MAD of a uniform of σ 1 is
  `√3/2`, so `1.4826 · √3/2 ≈ 1.28`); the covariance itself uses the
  variance factor and is unaffected, but the robot-prior weighting
  (`problems/robot_poses.rs`, the `pixel_sigma` that steers
  `estimated_priors`) consumes the MAD figure, so on such data the robot
  poses are weighed against a pixel noise 28 % too large. Decide whether
  the weighting should use the RMS-based `σ̂` (the variance factor's
  root), and whether the report should say which estimator it is. Gate:
  a robot-prior hand-eye Monte-Carlo under uniform and Gaussian noise whose
  hand-eye σ ratio is within ±12 % in both, with no result moving on
  Gaussian data.
- [ ] UQ-CROSS-FRAME - Projection uncertainty across the reference-frame
  shift (the mrcal method). Needs the intrinsics–pose cross-covariance,
  which results do not carry. Done when: results carry that
  cross-covariance and the projection σ across the frame shift agrees with
  Monte-Carlo.

## Datasets and the regression suite (alongside)

A versioned public suite for regression and for comparison with other
libraries. Image-free observations live in the repository and gate every PR.
Real-image entries are fetched from their publishers, not archived by us:
`kuka_1` (RWHE-Calib), `stereo` (Kaggle) and the OpenCV fisheye set
(`opencv_extra`) state no licence; DS8 is U.S. public domain. Synthetic
entries need no images. Comparison tools must run on Linux, macOS and
Windows. `stereo_charuco` stays local-only, as do the private sets.

- [~] DATA-LICENCE-KUKA - The `kuka_1` images (RWHE-Calib, published
  without a licence) are committed through LFS. Parked on the maintainer
  asking the RWHE-Calib authors for a licence. Reopens when they answer: on
  one that does not allow redistribution, drop the images from the
  repository and LFS (they are fetchable with `suite fetch --only kuka_1`;
  the `planar_real`/`handeye_session` examples and the LFS-image unit tests
  then name the fetch command).
- [ ] DATA-MORE - More public entries, each after a licence check: the other
  RWHE-Calib sets (`kuka_2`, `kuka_3`) and Tabb's DS1–DS7 (U.S. public
  domain, same record as DS8). Done when: every listed set is a suite entry
  fetched from its publisher with checksums, or is named here as failing
  the licence check.

- [ ] DETECT-PB-UPSCALE - The PuzzleBoard detector runs the corner pass
  with chess-corners' 2× upscale stage (`DETECT_UPSCALE` in
  `vision-calibration-detect/src/puzzleboard.rs`, its reason stated but not
  measured). Measure whether
  calib-targets 0.17 still needs it: on one render, native detection found
  49 saddles where the upscale path returned 36. Compare the two on the
  render test (`saddles_land_at_the_rendered_corners`, cell sizes down to
  12 px) and on the private PuzzleBoard entries: saddle counts, RMS and the
  render error. Done when the upscale is dropped (a result change: it moves
  the saddle set) or kept with the measured reason in its rustdoc.
- [~] DETECT-RINGGRID-018 - ringgrid 0.18 (the ring-grid blur as
  `Feature::blur`, more markers in defocused rows). Parked: on the tilted
  ring-grid rigs the features roughly double, the new markers sit 0.03–0.12
  px off along the tilt axis and the accept baselines fail; which marker
  population is unbiased is undetermined. Reopen with truth in the
  defocused rows: a synthetic tilted-focus render through the detector, or
  a capture with corners and rings at identical poses (corner blur by
  `measure_blur` as the reference). It moves ring-grid results, so it lands
  after 1.0.0.
- [ ] DATA-SUITE-STEREO-DRIFT - Re-freezing the suite images with the
  pinned detector differs from the committed
  `regression/observations/opencv_stereo.json`: view 10 has no
  left-camera detection in the committed file and 54 corners when
  re-frozen (macOS; the same with calib-targets 0.16.3 and 0.17.0). Find
  whether it is a platform difference or a stale observation file before
  re-freezing.

## Bindings and internals (alongside)

- [ ] PY-MODELS-GEN - `models.py` and the problem modules hand-write the
  config, seed and export dataclasses (87 classes with `to_payload` /
  `from_payload`) beside the TypedDicts `cargo xtask emit-schemas` generates
  from the same Rust types (`_generated_types.py`); 68 names exist twice.
  `tests/test_config_defaults.py` pins the defaults to
  `schemas/*.default.json`, but fields and converters are still kept in
  step by hand. Generate the dataclasses and their converters in
  `xtask/src/py_types.rs`, keeping the class names and the Python-only
  conveniences (`Pose`, the distortion classes) as a thin hand-written
  layer. Gate: no hand-written class for a type the schemas describe; the
  Python suite and the binding parity check pass unchanged.
- [ ] PY-MVG-SCHEMA - The MVG results have no schema:
  `vision-calibration-py/src/mvg.rs` serializes binding-side payload structs
  without `JsonSchema`, and `mvg.py` parses them back into hand-written
  dataclasses. Derive `JsonSchema` on those payloads (or on the `vision-mvg`
  result types), publish their schemas and generate the Python types.
  Needs: PY-MODELS-GEN. Done when: the MVG result schemas are under
  `cargo xtask emit-schemas --check` and the Python MVG types are generated
  from them.
- [ ] OPTIM-FIXED-ON-BUILDER - The fixed problems of `optim::problems`
  build their IR by hand, beside the public `optim::problem` builder that
  produces the same IR for reprojection (`add_reprojection`, `lower`); only
  `vision-mvg` uses the builder. Give the builder the hand-eye chain and
  the laser residuals, then build the fixed problems through it. Results
  bit-identical on both backends.
- [ ] MATH-ONE-SO3-LOG - Two SO(3) logarithms (`linear/src/handeye.rs`
  `log_so3`: nalgebra angle-axis, zero below 1e-12;
  `optim/src/problem/calibration.rs` `so3_log`: sign-fixed `atan2` with a
  small-angle series) and two pose-from-homography functions
  (`linear/src/planar_pose.rs`, guarded against singular columns and signed
  on `t.z`; `geometry/src/pnp/planar.rs`, unguarded and signed on `h₃.z`)
  differ in arithmetic. Keep one of each in the lowest crate (the guarded
  ones), and measure what moves: the hand-eye initializers and planar PnP.
  Done when: one of each remains and the change in the hand-eye
  initializers and planar PnP is measured on both backends.
- [ ] SPLIT-LARGE-MODULES - Modules past about 1500 lines with an obvious
  seam, none with an API effect: `bench/src/run.rs` (workflows, diagnostics,
  profiling, laser stage, artifacts), `cli/src/lib.rs` (`project`, `seed`
  beside the existing `compare`), `dataset_runner/mod.rs` (`RunError`,
  detector lowering, image listing), `analysis/quality.rs` (the quantile
  functions), `analysis/compare.rs` (types and logic),
  `optim/backend/covariance.rs` (`estimate` is one 260-line function; the
  second-order and view-scatter parts), `device_seed.rs` (from spec, from
  run, to config). Done when: each is split with no public path changed
  (`cargo xtask check-api`, the semver check and the facade doctests pass
  unchanged).
- [ ] PARITY-METHODS - `scripts/check_binding_parity.py` counts a
  re-exported module (`mvg::rectification`, `mvg::dense`, `optim::problem`)
  as one item and never compares methods (Rust `Project::view_poses` and
  `view_laser_frames` against Python's `Project.views()`). Extend it to the
  public items of those modules and to inherent methods of bound types.
  Gate: a method removed from a bound Python class fails the check.
- [ ] CI-PRIVATE-EXAMPLES - `vision-calibration-examples-private` is built
  by no CI job, because it path-depends on the sibling `vision-metrology`
  checkout; an example there stopped compiling unnoticed. Check it in CI
  with that repository checked out beside this one, or move the laser
  extraction it needs behind a feature so the rest checks alone. Done when:
  a CI job on every PR builds the crate (all of it, or all but the
  feature-gated laser extraction). Three of its examples
  (`scheimpflug_rig_calibrate`, `scheimpflug_rig_ref_rectify`,
  `scheimpflug_rig_ref_rig`) still read robot rotations with
  `UnitQuaternion::from_matrix`, which mis-converges at 180°; the crate's
  `lib.rs` has the fixed conversion.

## Camera models (Phase 2)

Each model follows AGENTS.md §10 (a camera model).

- [ ] CAM-EUCM-DS - Enhanced unified (EUCM) and double-sphere projections,
  with their closed-form unprojection and validity regions. Done when: both
  are `ProjectionKind` variants with everything §10 lists, the synthetic
  matrix test passing in every problem type.
- [ ] CAM-TELECENTRIC - Telecentric (affine/orthographic) projection for
  metrology lenses: affine-factorization init, and the gauge of ADR 0005
  (held axial depth, the per-view reflection ambiguity). Done when: it is a
  `ProjectionKind` variant with everything §10 lists, and the matrix test
  covers the held depth and the reflection ambiguity. With a Scheimpflug
  sensor the default fix list also holds the pixel scale `sx` (with `sy`):
  for an image-side telecentric tilt the scale, the tilt and its azimuth
  are not unique even with distortion, the untilted-to-tilted map being
  affine (Steger 2017, Prop. 6; `notes/scheimpflug-literature.md`).
- [ ] CAM-SELECT - Model selection. Held-out comparison exists for planar
  intrinsics (`analysis::compare_camera_models`, ADR 0032), and the
  distortion-model-selection tutorial uses it. Remaining: sibling functions
  for the rig and hand-eye problems (folds over rig views and robot poses);
  an information criterion, after comparing its ranking with the held-out
  one on the regression suite; a residual-structure measure; a `vcal`
  command. Done when: the library ranks candidate camera models of every
  intrinsics-estimating problem by held-out error, with the criterion and
  the residual measure decided on the suite evidence.
- [~] CAM-RESIDUAL-FIELD - An optional camera-fixed displacement field on
  top of any camera model, designed in ADR 0030. Parked: on the captures
  that motivated it most of the field is coupled to defocus and depth, so a
  slot fitted on one capture would bake a capture-dependent average into
  the camera (ADR 0030, Consequences; `notes/parametric-residual-term.md`).
  A held-fixed implementation exists under the tag `archive/cam-field-core`,
  unmerged. Reopens with CAM-FIELD-ORIGIN: a field that stays put with the
  aperture and through focus.
- [ ] CAM-FIELD-ORIGIN - Decide whether the defocus-coupled part of the
  Scheimpflug residual is optical or the detector's. What decides it, with
  and without a new capture, is `notes/parametric-residual-term.md`, *What
  is undetermined*; views through focus at one image position do not
  (`notes/tilt-from-focus.md`). The harness is the bench example's `--parts
  field` and `--parts centroid`. The same aperture capture also fixes the
  coupling's image-fixed part, which decides how far it biases the
  distortion-derived tilt (`notes/tilt-bias.md`: 13–51 % of the
  focus–distortion gap, by the assumed law). An optical candidate for the
  depth-coupled part, testable on the existing capture: a moving entrance
  pupil (Kumar & Ahuja, ICCV 2015), equivalent to radial distortion only
  at one depth, leaves `r_px·(δ(θ) − δ₀)·(1/z − 1/z̄)`, about 0.5 px at the
  edge for 1 mm of pupil motion at these depths
  (`notes/scheimpflug-literature.md`, *A moving entrance pupil*).
  Parameterize it as Tezaur, Kumar & Nestares (CVPRW 2022) do: the axial
  shift as `g(ρ) = g₂ρ² + g₄ρ⁴` of the ideal-image radius, with no
  constant term (that is the pose translation). Unprojection then stays
  closed form and projection needs one scalar root. Compare it with the
  empirical depth terms on held-out views in the `field` harness, never on
  the calibration residual: their real-data gain showed in held-out
  points (2.13 → 0.93 px), hardly in the residual (0.39 → 0.30 px). It
  predicts a radial term where the stable one measured is anamorphic, so
  it may be rejected.

## Calibration problems (Phase 2)

- [ ] CAL-HANDEYE-REWEIGHT-STOP - The robot-prior variance-component
  iteration (`robot_poses::solve_weighted`) stops when no weight changes by
  more than 1 % between solves, but it converges linearly: on `kuka_1` the
  weight changes run 0.89, 0.56, 0.27, 0.13, 0.072, 0.044, 0.028, 0.019,
  0.012, 0.0080 (ratio about 0.65), so it stops one pass before its cap of
  ten reweights, about 0.072σ (in `base_se3_target`) from its fixed point
  (`notes/lm-stopping.md`). Stop on the extrapolated remainder
  (`change·q/(1 − q)` with the observed ratio `q`) below a stated fraction
  of the estimate's own spread instead of on the last change, and measure
  the cost in solves on `kuka_1`, `ds8` and `synth_handeye` on both
  backends; results move, so measured first. Where the robot error is not
  resolvable, the loop's stopping point also depends on where it starts: in
  the joint rig laser stage, starting it from the warm start's estimate made
  the solve about 33 % faster but moved the estimated robot σ by up to
  46 %. A stopping rule should be checked for that dependence as well.

- [ ] CAL-TARGET-OFFSETS - A non-ideal target: per-point in-plane offsets of
  the board geometry, opt-in. Evidence (`notes/display-target-residual.md`):
  on a displayed PuzzleBoard, offsets of 34 µm RMS shared by six cameras
  take the held-out residual from 0.315 to 0.269 px; a board shape and a
  cover layer gain nothing and are left out. Design: a target geometry
  value in core (nominal points plus an offset per point id, board frame,
  metres) that every planar workflow reads instead of the bare points,
  so the offsets reach all problem types without solver changes; two
  sources, (a) a table measured once per target and display setting,
  applied as fixed, its σ entering the covariance as consider parameters
  (flatness itself is not worth a term: a shared shape of 0.2 mm
  peak-to-valley changes held-out views by 0.002 px), and
  (b) an estimate: free target points in a joint multi-view, multi-camera
  solve, gauge a planar similarity (hold two points, or four linear
  constraints), a point free only with enough observations, exported with
  its covariance block in the shape (a) reads. Not on by default: it needs
  orientation diversity (several cameras or a board turned in the image),
  else offsets trade with distortion. The separable form (`dx` per column,
  `dy` per row) recovers two thirds of the gain with about 60 parameters
  instead of 1250 and is a possible cheaper mode. Gate: synthetic ground truth
  with known offsets recovered on both backends, intrinsics σ against
  Monte-Carlo with the offsets free, and the held-out gain on
  `scheimpflug_rig_ref_cam0..5`.
- [ ] CAL-TILT-DETERMINE - A Scheimpflug tilt is estimated only when the
  data determine it, the result says why, and a small σ alone does not
  count as determined. Two parts, one design:
  - **The procedure** (ADR 0031, proposed; evidence
    `notes/tilt-determination.md`): `TiltPolicy::{Estimate, Determine {
    max_sigma }}` on `CameraConfig` (Scheimpflug only), the procedure in
    `planar_family::optimize_camera`, the `tilt_determination` record
    (source, frame, statistic) in the export with a schema bump, the
    `TiltDetermination` quality check; opt-in (`Estimate` stays the
    default) until the real-data gate. Needs CAM-PARAM-PRIOR for its prior
    branch. Gate: the study's tables reproduced through the library on both
    backends; on the private Scheimpflug rigs the branch per camera,
    held-out error within 5 % of `Estimate`, the decentring seed reaching
    the seeded route's minimum; `calib-bench accept` unchanged under
    `Estimate`.
  - **The systematics safeguard** (evidence `notes/tilt-bias.md`: a smooth
    unmodelled displacement of 0.10 px biases the tilt by 3.5–15 noise σ,
    more views raising the bias in σ). Design: (1) a sensitivity term, the
    tilt's shift when the camera is refitted with a nuisance displacement
    law (depth `z̄/z − 1` × image monomials of degree 1–4 for any detector;
    unsigned blur `|g|` × degree 0–3 when the detector reports a blur), as
    `σ_sys`, and "determined" read from `√(σ² + σ_sys²)`; a signed-defocus
    law cannot be the nuisance (it leaves the tilt unidentified); (2) the
    nuisance law's held-out gain as a residual-systematics statistic; (3)
    with blur, the focus-direction check of CAL-TILT-FOCUS (no metric
    datum); (4) the export carries the tilt's σ, `σ_sys` with its law, the
    statistic, the view-jackknife scale and a determination status with
    "determined, systematics dominate" beside "determined" and "not
    determined". Gates: the synthetic map of the bench example (`--parts
    tiltsweep`) on both backends, null (no displacement: `σ_sys` within its
    noise), a known displacement (`σ_sys` covers the bias), and the six
    ring-grid cameras.
- [ ] CAM-PARAM-PRIOR - Gaussian priors on camera parameters, designed in
  ADR 0031 (*Priors on camera parameters*); the tilt is the first user. The
  solve must reach the posterior, which the raw coordinates do not
  (`notes/tilt-determination.md`, C0): run it in the gauge-aligned
  coordinates or under the default σ-unit stopping rule
  (`notes/lm-stopping.md`). Gate: posterior σ against the
  analytic `√(1/(σ⁻² + σₚ⁻²))` within 5 %, the C1 table through the
  library, JSON round-trips, typed errors for a prior on a fixed parameter
  or a non-positive σ.
- [ ] CAL-TILT-FOCUS - Tie the Scheimpflug tilt to the plane of sharp
  focus (`notes/tilt-from-focus.md`). The blur observation (`PointBlur`,
  chessboard and PuzzleBoard corners with `measure_blur`) and the
  diagnostic `analysis::fit_focus` are built. Open:
  (1) **Producers.** Ring-grid markers carry no blur until ringgrid 0.18
  (DETECT-RINGGRID-018; map its `(σ, a, b)` to `Σ` by
  `σ²[1 + a, b, 1 − a]`, `J C Jᵀ`; its `cov` holds within one image, which
  the fit's per-image offset already takes). ChArUco corners wait for
  calib-targets to measure blur on a marker board.
  (2) **What the detector's width is.** `κ = D·f/4` and the quadrature law
  are for PSF second moments; the corner estimator (and ringgrid's) reports
  the Gaussian whose blurred edges best match the image. A synthetic that
  renders disc PSFs through the detector would show how that width maps to
  the second moment, hence whether `κ` reads as `D` and whether the mapping
  bends the law (hypothesis: a constant factor, which leaves `π` alone).
  (3) **Camera frame = lens frame.** The pupil is placed in the calibrated
  camera frame's `z = 0` plane; without distortion the two frames differ by
  a gauge, and the ±0.5° between the two tilt routes (below) may be this
  assumption. Decide it with the thick-lens synthetic with the lens frame
  rotated against the calibrated one.
  (4) **Two views.** Two-view fits come back `Undetermined` (hypothesis:
  the seed's free quadratic in the regressors is rank-deficient for two
  planar views; check the rank of its normal matrix).
  (5) **The tilt from the focus**, blocked on the pupil magnification `m_p`
  (CAL-TILT-PUPIL) or the datasheet: the independent check (the tilt
  implied by `π` for a stated pitch and `m_p`, `a ∝ π + e_z/v0`,
  `v0 = f'·pitch`, with its σ from the view jackknife, against the fitted
  tilt), then, only once the ±0.5° is explained, an opt-in focus residual
  (`FactorKind` arm, both backends, the covariance family map) linking `π`
  to the tilt through `v0` and `m_p` given as priors with σ. Not a
  replacement for the distortion route. Gates: the exact thick-lens
  synthetic (the pipeline's `analysis::focus` tests carry it) on both
  backends, Monte-Carlo σ, null tilt, field curvature detected; the
  six-camera comparison. Reopen with the datasheet values (pitch, focal
  length, f-number, pupil magnification) or a capture at two focus
  settings. Published precedents for the factor's form (a thin-lens blur
  term in the reprojection cost, Kumar & Ahuja 2014; a `(u, v, ρ)` feature,
  Labussière et al. 2020) are in `notes/scheimpflug-literature.md`.
  Evidence, from ring-grid blur measured with ringgrid 0.18 outside the
  pinned detector: on six ring-grid cameras the 5-parameter focus model
  explains 91–96 % of the blur variance and the PoF's sign agrees with the
  distortion tilt on all six, but the two routes disagree by ±0.5° per
  unit, which neither model explains (a defocus/depth law in the distortion
  route closes 13–51 % of the `τx` gap and none of the direction gap,
  `notes/tilt-bias.md`); the noise scale was 4–6 there (the per-image blur
  residual is view-correlated) and the fold jackknife 0.8–3× the stated σ
  of `π_y`. The blur-gradient centre bias stays in the points (ringgrid
  rejected a detector-side correction, its ALGO-018/019, and the bias is a
  near-gauge of `fy` and the poses); a caller that needs the aspect ratio
  subtracts `0.62·∇(σ²)` with the fitted model's gradient
  (`notes/scheimpflug-literature.md`, *The blur field of a planar target*).
- [ ] CAL-BLUR-STUDY - Does the measured corner blur improve a
  calibration? A study on the private PuzzleBoard entries with
  `measure_blur`, then on captures with corners and rings at identical
  poses. (1) Residual variance against blur: if it grows, a two-parameter
  noise model `σ_px² = a + b·σ_blur²` as weights, judged by held-out error
  (`analysis::compare_camera_models`); the detector's own stated σ was
  rejected as a weight, blur is a different regressor. (2) Signed residual
  against the blur gradient `∇(σ²)`: a law here is the nuisance regressor
  of CAL-TILT-DETERMINE's systematics safeguard for corner targets; a
  saddle is point-symmetric, so the expectation is a much smaller
  coefficient than the rings' 0.62. (3) View checks for the quality report:
  a blur anisotropic along one direction across a view (motion), a view
  mostly beyond a blur limit (out of focus). Known limits: the estimator
  declines beyond a blur of 0.3 cell, so the most defocused corners are
  missing; a print with softened edges (an anti-aliased target) adds a blur
  fixed in board units, which in pixels scales with the magnification and
  needs its own term before a focus model reads it. Nothing changes a
  default without the held-out evidence. Ends with the harness deleted.
- [ ] CAL-TILT-PUPIL - Study whether the geometry alone measures the pupil
  magnification `m_p`, the datum CAL-TILT-FOCUS lacks. Steger's tilt model
  has an image-side distance `d`; holding `d = c`, as our sensor slot does,
  fits `tan τ_d = tan τ_s·c/d`, the same law as our `tan τ_s / m_p`
  (`notes/scheimpflug-literature.md`, *Steger's `d`*). With the pixel
  aspect held, a free `d` is determined; for a tilt about a pixel axis
  (Steger Prop. 5, the studied rig) only through `cos τ`: 10 % in `m_p` is
  8.5e-4 in aspect at 5°. Study only, in the bench example's exact
  thick-lens synthetic (`focus::Lens`): add `q = c/d = 1/m_p` as
  `q = exp(η)` to the study model, aspect held, freed only after the
  `q = 1` tilt fit, with explicit small-tilt cells where `q` and `τ`
  correlate; compare with Kumar & Ahuja's pupil-centric tilt model
  (CVPR 2014); cells `m_p` 0.7 / 0.85 / 1.2 / 1.4, tilt azimuth `ρ` 0° and 45°,
  tilt 2–15°; report the recovered `m_p`, its σ against the Monte-Carlo
  scatter, and its sensitivity to an aspect bias of 1e-4–1e-3. Then, if it
  is recovered to about 20 %, the six ring-grid cameras (one `m_p` for six
  units of one design is the check). A library parameter only after the
  study, as an additive sensor-slot term with Steger's holds (`d` held near
  zero tilt; an error for a free `d` with a free aspect ratio). The
  ring-grid blur-gradient bias moves `fy/fx` by +3.1 … +4.6e-4 on that rig
  (measured, `notes/ringgrid-bias.md`), about 5 % in `m_p` at 5°. The
  detector does not remove it (ringgrid rejected ALGO-018), so on real
  data subtract the law `0.62·∇(σ²)` with the fitted focus model's
  gradient (about 70 % removed with a true gradient, ringgrid's
  measurement) and carry the rest as a systematic. Its effect is checked
  through `fy/fx` and the poses, since the residual does not move. Also
  measure, in the synthetic, the held-out misfit of the `d = c` model at
  an oblique tilt with `m_p ≠ 1`: that decides whether `q` is ever needed
  for accuracy and not only for the tilt's meaning. On real data the
  display's x/y scale trades with the aspect ratio; views with the rig
  rolled about 90° separate them. First
  check, before any solve: the raw `fy/fx` there is 1.0074–1.0095 on all
  six cameras. The display's x/y scale carries at most 0.06–0.16 % of
  it (untilted cameras on the same kind of display, measured,
  `notes/ringgrid-bias.md`). If the pixels are square, the remaining
  0.6–0.85 % is the `d = c` model absorbing Steger's aspect family,
  `m_p ≈ 1.66`. The sensor's pitch decides: tilt-from-focus's
  `pitch/m_p` = 5.29 µm needs 8.8 µm for that `m_p`.
- [ ] CAL-TILT-SEED-INIT - A tilt seed without an intrinsics seed fits the
  intrinsics at the seeded tilt (`planar_family::bootstrap_camera`, every
  workflow), but only from the candidates the linear Scheimpflug init builds
  around that tilt: the seed with the untilted Zhang `K` as reference, and
  the homography-decomposition fits started there, whose tilt drifts before
  the seed replaces it. When those fit badly the start is degenerate (one
  Monte-Carlo draw in 20 at `k1 = -0.30` and 0.087 rad tilt; one of the 12
  private Scheimpflug cameras ends on the tilt bound) where the full sweep
  found the basin. Evaluate every candidate reference `K` of the
  full sweep (grid, decomposition, refinement) at the seeded tilt and keep
  the best, a fixed-tilt mode of `estimate_scheimpflug_intrinsics_iterative`.
  Gate: those draws and that camera reach the full-seed result, no other
  result moves; measured on both backends.
- [ ] CAL-TILT-BOUNDS - The seeded Scheimpflug route's basin is set by its
  joint-solve bounds, not by the problem (`notes/tilt-identifiability.md`,
  table B: from bad seeds the bounded route reaches the minimum in 4–5 of
  16 starts per cell, the unbounded joint solve from the same linear init
  in 16 of 16). The bounds (`fx` within [0.75, 1.5]× the seed, principal
  point ±0.15·f, tilt ±0.35 rad) were set as a runaway guard.
  Design: solve the joint stage unbounded and fall back to the bounded
  solve only on a runaway (focal length outside [0.3, 3]× the seed, tilt
  beyond 45°, principal point outside the image), or widen the window to
  that guard; opt-in until measured. Gate: table B's bad-seed rows on both
  backends, the real-data `calib-bench basin` (its ×0.5 and ×2 focal
  cells, which fail today) and `calib-bench accept` unchanged; the
  strong-distortion `k1` trap (`scheimpflug-intrinsics.md`) still avoided.
- [ ] CAL-MULTI-TARGET - Several targets with unknown relative poses in one
  scene, estimated jointly. Done when: a synthetic scene with two or more
  targets recovers their relative poses and the cameras on both backends.
- [ ] REPORT-SECTIONS - The HTML report (`analysis::html_report`, shared by
  `vcal` and the app) renders the quality checks and one section per
  camera. A hand-eye export shows no hand-eye (the pose, its σ, the robot
  refinement), and a laser export shows no planes. Add those sections
  (additive). Gate: `vision-calibration-bench/tests/html_report.rs` checks
  them for every problem type.
- [ ] RESID-FREE-POSE - A public accessor for intrinsic-level residuals (a
  free board pose per view, the doc-hidden `intrinsic_floor_*` today) of
  hand-eye and rig exports, so `analysis::residual_map` can diagnose the
  camera model without the robot or rig chain's error (ADR 0034). Gate: on
  a synthetic hand-eye run with robot-pose noise and a correct camera
  model, the free-pose residual map has no significant field where the
  chain-level map has one.
- [ ] QUALITY-SYSTEMATIC-RESIDUAL - A quality check from the residual map:
  warn when a camera's residuals carry a significant systematic field. It
  moves verdicts, so it is opt-in until measured: the false-alarm rate on
  the suite's correct-model runs and the detection rate on synthetic
  missing-term runs, both backends. Needs: RESID-MAP-SIGNIFICANCE.
- [ ] RESID-MAP-SIGNIFICANCE - The residual map's standard error and
  significance are conditional on the fitted camera and poses. A
  parameter-noise term was the candidate fix for a noisy map lying more
  than 3 SE from a noise-free refit's map at 12 % of nodes, but the refit
  Monte-Carlo (`residual_map_standard_error_over_refits`, thin prism fitted
  with Brown-Conrady, 40 draws) shows the opposite of what that term
  would correct: over refits the map scatters only 0.12–0.59× its stated
  SE (the camera parameters absorb each draw's image-fixed noise), while
  the draws' *mean* sits a median 1.7 and up to 5.8 SE from the noise-free
  refit's map at a 352 px kernel (0.3 / 2.5 at 160 px), with the default
  `RobustLoss::None`. Open: root-cause that shift (a second-order noise
  bias of the misspecified fit is the first hypothesis) and decide whether
  the map should state it; a parameter-noise term in `V̂` would make the
  already conservative error more so. Gate: the cause pinned by a test,
  and the no-field gates unchanged.

## Multiple-view geometry (Phase 2)

Design: ADR 0028; what each σ promises: `notes/mvg-measurements.md`.

- [~] MVG-METROLOGY-XREPO - `../vision-metrology` adopts `mvg::metrology`
  (a cross-repo change). Parked by the maintainer (2026-11-06): it would give
  that image-processing library, which has its own f32 camera model and a
  pixel → ray → plane path without σ, a dependency on the calibration facade.
  That is an architecture decision for `vision-metrology`, not part of the
  1.0 path. Reopen when `vision-metrology` needs measurements with σ.
- [~] MVG-HANDEYE-STAGED - A staged laser export (`rig_laserline_device`)
  lists the hand-eye with its cross terms to the planes, so its rig measures
  in the gripper or base frame with the hand-eye's σ: its upstream maps the
  hand-eye into per-view board poses it does not report, and a rig built
  from it with `with_handeye` counts the hand-eye exact. Parked: the joint
  `rig_handeye_laserline` export carries it; reopen when a staged laser
  user needs robot-frame points with the hand-eye's share.
- [ ] MVG-TWO-VIEW - Two-view robustness and uncertainty:
  - optimal two-view triangulation (Lindstrom);
  - covariance of F and H (E and the relative pose have theirs from the
    robust variants' builder refinement, gauge |t| = 1); the all-inlier
    `recover_relative_pose` still returns its linear 5-point pose without a
    refinement or covariance; the calibration's share in the two-view
    covariance (a residual through the camera blocks of
    `add_calibrated_rig`, which needs the unprojection at dual numbers);
  - H-versus-F model selection (GRIC);
  - LO-RANSAC/MSAC with an adaptive iteration count;
  - P3P/EPnP inside RANSAC.

  Done when: each item is in `vision-mvg` with a synthetic ground-truth
  test, and every new covariance agrees with Monte-Carlo.

## Book (alongside)

- [ ] BOOK-WASM - A `vision-calibration-wasm` crate (wasm-bindgen over the
  facade, `publish = false` at first), built by `publish-docs.yml` with a
  bun bundle loaded through mdBook `additional-js`. The app can use the
  same build for per-frame math. Done when: the published book loads the
  wasm build and a page calls into it.
- [ ] BOOK-DEMOS - Interactive pages running the library in the browser,
  first:
  - triangulation σ against baseline, from a calibration's covariance;
  - planar calibration on synthetic views, with a noise slider,
    covariance ellipses and the projection-σ map;
  - a distortion and camera-model explorer.

  Then: how view placement changes σ, DLT with and without normalization,
  epipolar geometry, Scheimpflug tilt, hand-eye rotation diversity, robust
  losses. Needs: BOOK-WASM. Done when: the first three pages run in the
  published book.
- [ ] BOOK-RESULTS - A results page generated from the regression suite:
  the OpenCV comparison and solver timings. Done when: the book has the
  page and it is regenerated from the suite's results by a command, not
  edited by hand. A first version is on the branch `docs/performance-page`:
  a `calib-bench` command writes `.github/pages/performance/` from the
  public suite (`regression/suite.toml` only). It still needs its numbers
  regenerated after the two σ fixes (the joint laser stage and the rig
  hand-eye extrinsics) on an otherwise idle machine, its card on the landing
  page, and its step in the Pages deploy.

## App and projects (alongside)

Design: ADR 0014 (the app), ADR 0033 (projects), ADR 0035 (comparison);
developer guide: `apps/studio/DEVELOPING.md`.

- [ ] APP-WIRE-TYPES - `apps/studio/src/types.ts` hand-writes `FrameRef`,
  `ImageManifest`, `PerFeatureResiduals` and `ExportDiagnostics` stricter
  than the generated wire types (`src/api/generated/types.ts`): the wire
  allows a null `roi` and `image_manifest` and an absent `target` and
  `per_feature_residuals`, the hand-written types do not. `AnyExport`
  (`store/types.ts`) mirrors the export types the generated client already
  carries. Use the generated types and handle the absent cases where the
  components read them. Gate: no hand-written mirror of a Rust type in
  `apps/studio/src`.
- [ ] COMPARE-VIEWS - Per-view RMS of the views two runs both used, matched
  by image content (`CalibratedRun::images`), as a `RunDifference` field;
  per-view poses stay uncompared (they describe a capture).
- [ ] COMPARE-SMALL-EXCLUSIONS - The nested test when the left-out data
  are a small share of the information (1 of 25 views, 6 of ~2000
  features): some `z` have heavy tails (std 1.15–1.34, pinned by
  `nested_small_exclusions_have_heavier_tails`) because each run's
  information is evaluated at its own estimate. At one common point the
  excess goes (measured: 1 of 25 views, `k2` z std 1.090 → 1.012; 6
  features 1.245 → 0.992) and so does `NestedVarianceNotPositive` for truly
  nested data. A relative-growth cut was measured and rejected.
  **The fix:** `V_Δ = c_s · k_s · [(M_l − M_d)⁻¹ − M_l⁻¹]`, with
  `M_l = (Σ_l / (k_l c_l))⁻¹` from the larger run's export and `M_d` the
  information of the left-out observations at `θ̂_l`, each view's pose
  profiled out (`vision_calibration_optim::view_information`). It needs the
  observations (available to `Project::compare_runs` through the records
  and the detection cache, not to `analysis::compare_runs` from exports
  alone), the same whitening for runs with stated per-feature covariances,
  and a rig analogue (the rig poses profiled per view). Gate: the
  1-of-25-views and 6-features cells under the strict `gate_null`, which
  then replace the characterization test.
- [ ] COMPARE-NESTED-JOINT - A joint test of a camera's parameters between
  nested runs. Through a generalized inverse it rejects 7.7 % (1 of 8 views
  left out) to 15.7 % (6 features) at 5 %, so it is not offered
  (`NoTest::NestedJoint`); each parameter's nested test and the poses'
  nested `χ²` remain. The common evaluation point of
  COMPARE-SMALL-EXCLUSIONS does not rescue it for whole-view drops
  (measured in the independent check: 1 of 25 views 8.7 %, mean χ²/dof
  1.46; 1 of 8 views 16.9 %), so `NestedJoint` stays after that fix; the
  cause is open (hypothesis: the generalized inverse keeps weakly growing
  directions of `A_s⁻¹ − A_l⁻¹` whose small variance the linearization does
  not hold to, which inflate `χ²` beyond the per-parameter margins; decided
  by the joint `χ²` and its eigen-directions' z at the common point, with
  a cut on each direction's relative growth).
- [ ] COMPARE-MIXED-RESIDUALS - The nested test for covariances of several
  residual families or with priors (hand-eye with robot-pose priors, laser
  and reprojection, the per-camera rig laser covariances whose view scatter
  is merged as a maximum over cameras): the sandwich `H⁻¹ G H⁻¹` is not a
  multiple of one information matrix, so the Hausman premise fails. Today
  `NoTest::MixedResiduals`. Needs each family's variance factor (or the
  information per family) in the export and its own Monte-Carlo gate.
- [ ] COMPARE-SCREENING - Exclusions chosen from the residuals (the worst
  1–5 % of features, the worst views). A nested test of such a pair rejects
  25–43 % under a correct model (measured in review), so `compare_runs`
  states that the nested test does not apply to them. A screening step that
  chooses outliers with a test of its own (a studentized-residual rule with
  a family-wise level) is the tool for that question.
- [ ] COMPARE-GAUGE - A pose test between rig runs that held different
  cameras fixed: propagate the other run's covariance through its rig
  camera's mount (the cross-covariance is in its export). Today
  `NoTest::GaugeDiffers`. Gate: the rig χ² Monte-Carlo with the second run's
  reference camera switched.
- [ ] COMPARE-PROJECTION-SIGMA - The σ of a rotation-compensated projection
  difference, `(I − P_R) J Σ Jᵀ (I − P_R)ᵀ` per node, with its own
  Monte-Carlo gate (independent captures). A run's projection σ is not its
  scale (ADR 0034).
- [ ] INTAKE-PROJECT-SET - `vcal project set`: change a project's
  `[config]` (camera model, hand-eye mode, fixed terms), device and seed
  from the command line (`--set`, `--unset`, `--config`, device and seed
  flags, `--dry-run`), on the library's `ConfigPatch` and the seed
  pre-flight the app uses (moved from studio-core into the library so both
  share it). Today every non-default project is hand-edited or made in the
  app. Gate: a project made by `project init` + `project set` equals the
  hand-written one, and the app's `set_project_seed` goes through the same
  function.
- [ ] INTAKE-SEED-SUBSET - A seed or device spec covering more cameras than
  the project seeds the matching cameras by id; the others are recorded as
  ignored. A dataset camera missing from the seed, a size or model mismatch
  and no overlap stay errors; an exact-match seed keeps its digest. Today a
  six-camera spec cannot seed a one-camera project of one of its cameras.
- [ ] INTAKE-REPRESENTATIVE - A device's representative run: latest
  starred, else latest pass, else latest warn (never a failed or imported
  run), returned with the rule that chose it. Today a device whose runs all
  warn cannot seed without a star.
- [ ] INTAKE-SHARED-CACHE - The detection cache in the data folder
  (`<data root>/.detections`), read by every project over those images,
  with the project folder as fallback for a read-only data root. The key is
  already independent of the location. Today each project re-detects
  (minutes for ring grids).
- [ ] INTAKE-DEVICE-STATS - Device statistics per camera id (lens) and per
  camera set and workflow (mount, hand-eye), so per-camera projects and the
  rig project of one device do not make the statistics unavailable.
- [ ] INTAKE-SNIFFER-ROBUST - Folder-sniffer fixes in
  `vision-calibration-dataset`, with no wire change. Each fix needs a sniff
  test and a family in `dataset_runner/sniff_sweep.rs` that the current code
  fails:
  - Pose files are found by content: every non-image file a pose format
    reads is a candidate, and `pose` in a name only orders them. The
    pose-count veto and the alternatives settle ties.
  - Numeric tokens compare equal by value, so `by_index` is emitted when
    the per-camera orders agree.
  - Signed or decimal numbers are one skeleton field (`[+-]?\d+(\.\d+)?`).
  - A CSV whose first line parses as numbers has no header.
  - JSON `matrix_field` is inferred: an array of objects with exactly one
    field holding 16 numbers, flat or 4×4.

  The docs say that tiles are set by hand (`roi_xywh` per camera) and
  list every topology, the laser rigs included. Gate: `sniff_folder_report`
  on every dataset of `data/` and the private registry, compared before and
  after, with the private ones reported by registry id.
- [ ] INTAKE-PATH-TOKEN - A pairing token in a folder name
  (`PosePairing::PathToken`), for per-capture folders whose cameras miss
  different views; today the sniffer leaves that pairing unresolved.
- [ ] INTAKE-DATA-STATE - A project whose images are absent (a sample not
  fetched) shown as such in the Library (`ProjectEntry.data`), and a
  `[device]` on the sample projects.
- [ ] APP-CAMERA-ID - The detection, map, residual, `undistorted_image` and
  viewer commands take a camera index, the comparison commands a camera id.
  Accept both (an untagged number or string) and move the front end to ids.
- [ ] APP-LAYOUT-TILES - The Layout step can split each camera's image into
  N equal tiles, horizontal or vertical, and writes each tile's
  `roi_xywh`, which stays editable. It is built from `@vitavision/forms`
  controls. Today a tiled camera's ROIs are typed by hand in the manifest.
- [ ] APP-OPEN-PENDING - While `open_project` is pending, the app still
  acts on clicks in the project that is being replaced, so the result
  depends on which one finishes first. Found as a race in the end-to-end
  tests. Gate: a Playwright test that clicks during a slow open and sees
  either nothing happen or the new project.
- [ ] APP-VERIFY-DESKTOP - The automated tests cover the server and the
  browser, not the Tauri shell. By hand in `bun run tauri dev`: open a
  library, detect, calibrate a laser project (single-camera and rig),
  Inspect its maps and laser frames, Compare two runs, seed from Device;
  images load through the `studio:` scheme and a cancel stops a run.
- [ ] VIEW-FEEDBACK - Notes attached to a camera, a view or a feature in
  Inspect, saved as `feedback.json` in the run folder (a typed, versioned
  shape with a JSON Schema) for an agent to read, written by a studio-core
  command that may write only that file. Gate: a round-trip test of the
  file and a Playwright test that adds and reloads a note.

## Solver backends and performance (Phase 2)

- [ ] TS-UPSTREAM - Propose the remaining tiny-solver fork branches upstream
  (0.19.0 carries the rest): a sphere manifold; the nalgebra 0.35 / faer
  0.24 bump; the sort-free symbolic structure (Jacobian pattern by counting
  sort, values scattered in place — `Problem::build_symbolic_structure`
  still argsorts the triplets); a true SE(3) exponential map; and a
  residual evaluation that borrows the block values. Its `SE3Manifold`
  retracts with a "fake exp" (rotation and translation stepped separately,
  `x·(Exp(ω), v)`, no `V(ω)`), while factrs 0.3 uses the true SE(3) exp, so
  the two backends agree only to first order; the true exp makes them agree
  to second order. `ResidualBlock::residual` clones the block values and
  `Problem::compute_residuals` looks every block up by name, so the
  second-order `ResidualProbe` keeps its own threaded evaluator (one
  `compute_residuals` call per step measured 5–6× slower on the regression
  suite's rigs, 2–2.5× with the steps spread over threads). On release:
  replace `UnitVector3Manifold` (`backend/tiny_solver_manifolds.rs`) with
  the upstream sphere manifold, rerun `calib-bench solver` for the symbolic
  structure, move the probe onto upstream evaluation if it is no slower,
  and see NALGEBRA-035; adopting the true SE(3) exp changes results
  slightly, so measure it on both backends (`calib-bench suite check`, the
  solver benchmark) first.
- [~] O-FACTRS-PARALLEL - Parallel linearization for factrs: rpl-cmu/fact-rs
  #56 is merged but unreleased (the release is breaking, so 0.4.0). Expected
  ~3.9× over serial factrs on 12 threads, bit-identical.
  **Trigger**: that release. Then, in one commit: require it with
  `features = ["rayon"]` (off, nothing runs in parallel); take its Jacobian
  as a faer-0.23 view (NALGEBRA-035); rerun `calib-bench solver` for both
  backends.
- [ ] PERF-ROBOT-REFINE - A single-camera hand-eye refinement with robot-pose
  refinement on takes about 350 ms for 10 views × 63 points, about 20× the
  same solve without it (two weighted solves plus covariance; measured in
  `vision-calibration/tests/handeye_init_comparison.rs`). Profile it and cut
  the repeated work; results stay bit-identical.
- [ ] PERF-ANALYTIC - Close the gap to Ceres. Planar intrinsics are an
  estimated 3–4× (12 threads) and ~7× (one thread) slower than Ceres 2.2 at
  matched tolerances (measured against tiny-solver 0.18, scaled by 0.19's
  speed-up in `calib-bench solver`, not re-measured). What remains is
  linearization: per-block library overhead, num-dual against
  Ceres' `Jet`, and differentiation through the SE(3) retraction. Next
  lever: an analytic `ReprojPoint` Jacobian, checked against autodiff in
  tests. Done when: the analytic Jacobian matches autodiff in tests, and
  the gap is re-measured against Ceres with the new `calib-bench solver`
  numbers committed.
- [ ] BENCH-COMPARE - Extend the external comparisons: the OpenCV harness to
  stereo rectification; `camera-intrinsic-calibration`
  (Rust, cross-platform) for the KB4 and EUCM models on the same
  observations; PoseLib and pycolmap for MVG; a Ceres timing harness where
  it builds on all three platforms. Done when: each comparison runs from
  the bench on Linux, macOS and Windows and its numbers are published
  (BOOK-RESULTS).
- [~] P2-BA-DENSITY - Corner budget for the joint rig + hand-eye BA
  (spatially distributed subsample, or per-stage decimation). Parked:
  reopen when the acceptance run of the six-camera `scheimpflug_rig`
  dataset exceeds about 5 min.
- [~] NALGEBRA-035 - Move to `nalgebra` 0.35 / `faer` 0.24 / `faer-ext`
  0.8, a major release (AGENTS.md §7). Parked: the bump waits for a
  tiny-solver release (the bump is a fork branch, TS-UPSTREAM) and a factrs
  release on them. factrs `main` is on faer 0.24 / faer-ext 0.8 but still
  nalgebra 0.34; the shared LM reads its Jacobian only as pattern and
  values (`backend/normal_equations.rs`), so that side needs a zero-copy
  faer view, not a redesign. Batch it with other breaks. Reopen when both
  backends release on nalgebra 0.35.

## v1.0 release

- [ ] API-LINEAR-EXTRINSICS-NAME - The closed-form rig initializer
  `init::estimate_extrinsics_from_cam_target_poses` returns
  `ExtrinsicPoses { rig_se3_cam, rig_se3_target }`
  (`linear/src/extrinsics.rs`), the last public result that states a
  camera's extrinsics as `rig_se3_cam` where every session output, export
  and seed says `cam_se3_rig` (ADR 0024, "Poses in results"). Rename it to
  `cam_se3_rig` (the pipeline's rig init and tilted recovery invert it
  today), or record why the initializer keeps the solver's direction. A
  rename is a break: decide before 1.0. Done when: the field says
  `cam_se3_rig`, or ADR 0024 names the exception with its reason.
- [ ] D4-RELEASE - Release 1.0.0 after the `1.0.0-rc` series. `v1.0.0-rc.1`
  is out, every crate of the runbook's §2 included. The `semver-rc` CI job
  checks every PR against the commit it merges into, as a minor release.
  An accepted break carries the `semver-break-accepted` label: three are on
  main since rc.1, detection settings in `[detector]`, the `DatasetRun`
  builder and the session outputs' pose vocabulary (`cam_se3_rig`,
  `HandeyeSolution`). `v1.0.0-rc.2` is next, the first release with the Studio
  installers, after INTAKE-SNIFFER-ROBUST and APP-LAYOUT-TILES. 1.0.0 follows an rc that needed no break (runbook §1.1
  for the snippets and classifier). Done when: `v1.0.0` is tagged and on
  crates.io and PyPI.

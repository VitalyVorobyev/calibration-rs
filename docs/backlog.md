# Backlog

Open (`[ ]`) and parked (`[~]`) tasks only. Finishing a task deletes its entry
(AGENTS.md §11); the CHANGELOG and git history record what landed. Each
heading is a track of the [ROADMAP](ROADMAP.md), which gives its goal, gate
and phase. A parked entry says what reopens it. Dependencies are named as `Needs: <ID>`.

An entry says what to do or decide, **Done when:** (open) or **Reopen
when:** (parked), and where its evidence is. Measurements, hypotheses and
references live in the notes (`notes/`), not here.

## Adoption (phase 1)

- [ ] BOOK-PERF-REFRESH - The Performance page's data
  (`.github/pages/performance/data.json`) is from 1.0.0-rc.2. **Done when:**
  regenerated from the current release on a quiet machine, the version
  stated on the page.
- [ ] WASM-OWN-RESIDUALS - On WebAssembly a user's `Residual`, `Use::Prior`,
  `Scale::Distance`, `refine_homography` and the relative-pose estimates are
  errors, because only the `tiny_solver` backend runs them and it is compiled
  out there. Nothing blocks it any more: with the cfgs of ADR 0040 removed it
  builds, and every test of `bench/tests/wasm.rs` passes on it but the two
  that expect the refusal; the module grows from 7.38 to 7.53 MB, 2.09 to
  2.13 MB gzipped (measured 2026-12-27). First step: compile it and accept an
  explicit `tiny_solver`, factrs staying the default, which is additive.
  **Done when:** the wasm test solves with both backends and the target cfgs
  are gone. A new wasm default moves results (AGENTS.md §8) and is a separate
  decision.
- [ ] BOOK-DEMOS - Interactive pages: triangulation σ against baseline,
  planar calibration with a noise slider and covariance ellipses, a
  distortion and camera-model explorer; then view placement, DLT
  normalization, epipolar geometry, Scheimpflug tilt, hand-eye rotation
  diversity, robust losses. `book/src/browser.md` calls the module
  (`crates/vision-calibration-wasm`); a demo adds the functions it needs
  there. **Done when:** the first three run in the published book.
- [ ] DETECT-APRILGRID - AprilGrid, the target of Kalibr, as a manifest
  target. calib-targets has no detector for it, so it starts there
  (cross-repo). **Done when:** an AprilGrid image set calibrates from `vcal`
  and Python, and the book's target chapter lists it.
- [ ] APP-INTERCHANGE-EXPORT - An export button in Calibration Studio beside
  the run's JSON: format, folder, and what was left out
  (`interchange::export_run`). **Done when:** a run is written in each format
  from both shells, and a refusal shows its message.
- [ ] APP-UNKNOWN-UNIT - A target declared with squares of 1 because its
  size is unknown (OpenCV's stereo sample, the demo) has its distances shown
  as millimetres and metres. A manifest cannot say that the unit is unknown.
  **Done when:** the app, and the demo with it, show such lengths in board
  squares, or the sample states a measured size.

## Interoperability (phase 2)

Design: ADR 0039; a camera model follows AGENTS.md §10.

- [ ] INTERCHANGE-ROS-STEREO - A ROS stereo pair (ADR 0039, *ROS stereo
  waits for rectification*): `InterchangeExportOptions` gains each camera's
  R and P, which the caller takes from `mvg::rectify`; `vcal export --format
  ros` rectifies a two-camera rig, and the pair's `cam_se3_rig` leaves
  `omitted`. **Done when:** the baseline of an exported pair, read from its P,
  is the rig's, and R, P agree with `cv2.stereoRectify` for the same
  geometry.
- [ ] INTERCHANGE-CONTAINERS - Run a Kalibr tool on our `camchain.yaml`
  (`tests/fixtures/interchange/ours` of the pipeline crate): its reader
  accepts the file, but no tool built from it was run. **Done when:** the run
  is recorded in ADR 0039's Evidence.
- [ ] CAM-EUCM-DS - EUCM and double-sphere projections, closed-form
  unprojection and validity regions. **Done when:** both are
  `ProjectionKind` variants with all §10 lists, the matrix test passing in
  every problem type.

## Parameter uncertainty (phase 3)

Design: ADR 0026; evidence: `notes/uncertainty.md`.

- [ ] UQ-SECOND-ORDER-COMPOSED - A rig laserline device covariance joined to
  its upstream's (`with_planes`, `handeye_upstream_uncertainty`) has
  `second_order: None`: carry the upstream's `max_scatter_ratio` as a lower
  bound (labels mapped through the hand-eye to per-view poses) with the
  planes' own, or compute the joint term where the runner has the residuals.
  **Done when:** a Monte-Carlo NEES on a rig laser scene agrees. Evidence:
  `notes/uncertainty.md` § Open questions.
- [ ] UQ-LASER-ROBOT-SHARE - The rig laserline planes' σ is overstated when
  the upstream refined the robot poses: `handeye_upstream_uncertainty` takes
  the per-view corrections as exact and the hand-eye and target marginals
  whole, because the export states no correlation between them. On a
  synthetic rig a robot error of 0.2° and 1 mm raises the planes' σ from 5 to
  90 µm, all of it this share, while their error stays under 15 µm; with
  scrambled poses it is 1.8 mm. Real captures state 0.2 to 0.5 mm and agree to
  0.09 mm. Export each view's `rig_se3_target` covariance with the shared
  parameters (UQ-CROSS-FRAME needs the same cross blocks). **Done when:** a
  Monte-Carlo with robot error has the planes' σ ratio within ±12 %.
- [ ] UQ-ROBUST-KAPPA - A typed `UncertaintyUnavailable` reason when a
  family's mean `ψ′` is not positive, instead of the clamp in
  `family_moments`. **Done when:** a laser scene with a Cauchy loss and 30 %
  outliers reports it and no result with `κ` well above zero moves.
  Evidence: `notes/uncertainty.md` § Open questions.
- [ ] UQ-ROBOT-SIGMA-SCATTER-DEFAULT - Decide whether the robot prior's
  `discount_view_scatter` becomes the default (it moves `kuka_1`'s
  reference). **Done when:** sweeps at `kuka_1`-like view scatter and on rig,
  eye-to-hand and rig laser hand-eye scenes, each with an oracle column,
  decide it: on only if the hand-eye is nowhere further from the truth than
  the plain estimate's and never below the robot's error. Evidence:
  `notes/uncertainty.md` § Open questions.
- [ ] UQ-HANDEYE-ROBOT-Z - Rig hand-eye z-scores run high under robot error:
  measure them with the true robot σ as fixed priors before changing the
  variance-component loop. **Done when:** hand-eye and target z are within
  ±0.12 under robot error, at 200 draws. Evidence: `notes/uncertainty.md` §
  Open questions.
- [ ] UQ-LASER-WEIGHT-UNITS - The joint rig laser `laser_weight` default
  suits the point-to-plane residual (m), not `line_dist_normalized` (px): a
  per-residual default or a typed error, measured on both residuals and
  camera kinds first. **Done when:** every group's stated σ is within ±12 %
  of its Monte-Carlo scatter with the line residual at the new default
  (`rig_handeye_laserline_sigma`). Evidence: `notes/uncertainty.md` § Open
  questions.
- [ ] UQ-MAD-SIGMA-UNIFORM - Decide whether the robot-prior weighting takes
  the RMS-based `σ̂` instead of `1.4826 · MAD`, and whether the report names
  its estimator. **Done when:** a robot-prior hand-eye Monte-Carlo has its σ
  ratio within ±12 % under uniform and Gaussian noise, nothing moving on
  Gaussian data. Evidence: `notes/uncertainty.md` § Open questions.
- [ ] UQ-CROSS-FRAME - Projection uncertainty across the reference-frame
  shift (the mrcal method). **Done when:** results carry the intrinsics–pose
  cross-covariance and that σ agrees with Monte-Carlo.

## Camera models (phase 3)

Each model follows AGENTS.md §10 (a camera model).

- [ ] CAM-TELECENTRIC - Telecentric projection: affine-factorization init,
  ADR 0005's gauge (held depth, per-view reflection); with a Scheimpflug
  sensor the fix list also holds `sx`. **Done when:** a `ProjectionKind`
  variant with all §10 lists, the matrix test covering the gauge. Evidence:
  `notes/scheimpflug-literature.md` § The gauge, as published.
- [ ] CAM-SELECT - Model selection beyond planar intrinsics: rig and hand-eye
  siblings of `compare_camera_models`, an information criterion and a
  residual-structure measure chosen on the suite, a `vcal` command. **Done
  when:** every intrinsics-estimating problem ranks models by held-out error.
- [~] CAM-RESIDUAL-FIELD - A camera-fixed displacement field on any model
  (ADR 0030; held-fixed version at tag `archive/cam-field-core`). Parked:
  most of the field seen is coupled to defocus and depth. **Reopen when:**
  CAM-FIELD-ORIGIN finds a field that stays put with aperture and focus.
  Evidence: `notes/scheimpflug.md` § Is the field a camera property?
- [ ] CAM-FIELD-ORIGIN - Decide whether the defocus-coupled Scheimpflug
  residual is optical or the detector's (the archived harness
  `scheimpflug_model_study`, `--parts field` and `--parts centroid`, tag
  `archive/studies-2026-12`); test a moving-entrance-pupil model on held-out views, never on
  the calibration residual. **Done when:** the origin is decided and the
  pupil model kept or rejected. Evidence: `notes/scheimpflug.md`
  § Open questions (the pupil: `notes/scheimpflug-literature.md`).

## Calibration problems (phase 3)

- [ ] DOC-HANDEYE-NOTE - `notes/hand-eye.md` ("Cost", "Gauge") describes a
  left-multiplied robot correction with the first view's fixed to zero; the
  solver applies `T_B_G · exp(δ)` and pins none (ADR 0026). **Done when:**
  both sections follow the code, and the effect of refinement on the
  base-frame gauge is measured again.
- [ ] CAL-HANDEYE-REWEIGHT-STOP - Stop the robot-prior variance loop
  (`robot_poses::solve_weighted`) on its extrapolated remainder
  (`change·q/(1 − q)`) instead of its last change, checked for its
  dependence on the start. **Done when:** results and solve counts are
  measured on `kuka_1`, `ds8`, `synth_handeye`, both backends. Evidence:
  `notes/lm-stopping.md` § Stopping on the distance to the minimum.
- [ ] CAL-LASER-SCATTER - Where the laser scatters on a covered display
  target (ADR 0036 § Laser stages). The exact `Pattern` model shipped in
  1.5.0. Open: decide on a real laser capture of a display target which
  surface it scatters on by an independent reference (a stripe on an object
  of known geometry, the laser on an uncovered target, or a strip of matte
  tape across the line), since the fitted thickness and the residual do not
  reveal a wrong surface and the present evidence is photometric; place the
  3–4 % top-face shoulder; then whether a default is warranted. **Done
  when:** measured and recorded in `notes/display-targets.md` § Laser on
  the pattern.
- [ ] CAL-LASER-COVER-BENCH - The covered laser workflows on real data
  through the bench: a joint rig hand-eye laser calibration of the tilted
  display captures with `pattern` and the apexes as a registry entry (the
  1.5.0 real-data numbers are a rig laserline device run outside the
  bench), and the private fit baselines re-run with the 1.55 mm cover the
  registry states since 2026-12-16 (fitted and held-out residuals do not
  tell 1.5 from 1.55, so `accept` is expected to hold; not re-measured).
  **Done when:** both are in the registry with baselines and
  `notes/display-targets.md` carries the numbers.
- [ ] CAL-ROBOT-DELTA-CHECK - Nothing judges the size of the robot-pose
  corrections: a wrong pose convention, mounting or row order leaves the
  reprojection error at the noise (0.011 px on a synthetic rig) and passes
  `assess`, with corrections of 25 to 36° and 40 to 115 mm; a real rig with
  the right convention needed 0.65° and 4 mm. A quality check on
  `robot_refinement.deltas` against `robot_refinement.sigma` (which stays at
  its start value in the wrong cases) and on absolute limits. Settings also
  exist where the corrections are large and right, so measure the limits.
  **Done when:** the wrong conventions, mountings and shifted poses warn or
  fail, and no suite entry does.
- [ ] CAL-LASER-APEX-CHECK - `laser_apexes_cam` is only checked for its count
  and finiteness: millimetres for metres, a flipped axis or a permuted camera
  move the planes by micrometres and pass. Report each apex's distance to its
  fitted plane in the export (optional field) and as a quality check. **Done
  when:** each of the three mistakes warns on a synthetic rig.
- [ ] CAL-LASER-BEND-JOINT - `rig_handeye_laserline` refuses
  `laserline.optimize.estimate_bend` (ADR 0041). Its factors take the bend
  only on a single-pose chain: add it to the hand-eye chains, with the bend's
  covariance beside the hand-eye, and the shape (`estimate_shape`, ADR 0043)
  with it. **Done when:** recovery and a no-gain test
  pass on both backends and a joint Monte-Carlo agrees with σ of the bend, the
  plane and a point in the base frame.
- [ ] CAL-LASER-BEND-BUILDER - `optim::problem` refuses a plane with a bend in
  `add_plane` (ADR 0041), with or without a shape (ADR 0043). **Done when:** a
  bent plane can be held fixed or
  estimated there, equal to the laser workflows' result.
- [ ] CAL-LASER-BEND-COMPARE - `compare_runs` compares the normals and
  distances of two bent planes as stated, each with its own fit's gradient
  `g`; for one sheet they differ by `κ Δg`, which its angle and distance test
  take for a change (ADR 0041). Restate the other plane with the reference's
  `g` first. **Done when:** two captures of one bent sheet with different
  coverage pass the test at its stated rate. The shapes are compared as an RMS
  angle without a test (ADR 0043): two fans, so no common coefficients.
- [ ] CAL-LASER-BEND-PER-CAMERA - `optimize.estimate_bend` covers every camera
  of a rig, so one narrow fan refuses the bends of all. An additive choice of
  cameras. **Done when:** a rig fits bends for the named cameras and planes
  for the others, asked for by a real rig. `optimize.estimate_shape` alike.
- [ ] CAL-LASER-UNSEEN-TARGET-VIEWS - A camera's line is left out of its plane
  in the views where that camera did not detect the target, although the rig
  knows the target's pose there from the others. On one private capture a camera
  gave 13 of its 19 lines to the fit. Use them. It moves results: measure on
  held-out views first, opt-in until a major release. **Done when:** the gain is
  measured on captures where a camera misses the target in several views.
- [ ] CAL-LASER-SHAPE-APP - Calibration Studio shows a laser's bend and not its
  shape (ADR 0043): no value in the inspector, and the 3-D view draws the bend
  alone (up to 0.1 mm off, invisible at its scale). **Done when:** the inspector
  states the shape's size over the fan with its σ.
- [ ] CAL-LASER-BEND-CAUSE - Whether the arc is the sheet's or a bias of the
  line extraction along the image columns: one device, on one display (ADR
  0041); and the same for the shape beyond it (ADR 0043). **Done when:** a flat matte plate at several depths, or the line on a
  wall, decides it, and a second device's held-out heights with and without
  the bend are recorded. Reopens the default for a major release.
- [~] CAL-LASER-WRONG-SURFACE - Leave out line sections that scattered on
  another surface by a rule: per line, the median offset over 15 points against
  0.3 of the distance between the two surfaces' lines, then refit. Built,
  reviewed and not merged (2026-12-27): with the bend an arctan `laser_loss` gives
  the same sheets (heights −1 µm, 95 % interval −4 to 6; the book and
  `an_arctan_loss_leaves_out_a_section_on_another_surface`), and the rule can accept
  sheets 0.2 mm off without an error when one end of the line is wrong in every
  view. **Reopen when:** a rig needs planes without a bend on lines with glare:
  there the rule helps and arctan does harm.
- [ ] CAL-COVER-SCATTER-EARLY - A rig hand-eye run accepts a cover without
  `laser_scatter`, and the rig laserline device run built on it then refuses:
  the user has to run stage 1 again. The setting is not needed by a rig
  without lasers, so not an error there: a warning, or let stage 2 state it.
  **Done when:** the second stage needs no re-run of the first.
- [ ] CAL-COVER-STORED - One cover per physical display is not a stored
  object: a thickness estimated at a rig stage reaches the laser fits only
  through the rig hand-eye export, a project or device file carries neither
  the cover nor `laser_scatter` nor the apexes (a later planar or laserline
  run restates them in its config or manifest), and Calibration Studio
  has no control of its own for them (its generated API types carry
  them). Design first (where the cover belongs: the target, the
  device, the project), additive. **Done when:** an ADR decides it and a
  project run takes the cover and the apexes without restating them.
- [ ] CAL-TARGET-COVER-FOLLOWUPS - The target cover (ADR 0036): (b) the
  single-camera hand-eye takes a stated cover since 1.5.0; a no-gain test
  under robot error remains; (c) the planner and floor reports, if a
  capture needs it; and (d) explain the nonzero estimate on the uncovered
  plate. **Done when:** (b), (d) are done and (c) decided. Evidence:
  `notes/display-targets.md` § Target cover.
- [ ] CAL-BLUR-SHIFT-FOLLOWUPS - The blur shift (ADR 0037): (a) a stated or
  transferred `c` (`BlurShiftConfig` grows a `stated` field), checked for its
  held-out gain on the tilted rigs; (b) the laser workflows and the
  single-camera hand-eye; (c) untilted captures pass `MIN_BLUR_SPREAD` and
  get a `c` that trades with the principal point: a higher bound, a quality
  warning or nothing; (d) σ(c) against a split-capture repeat; (e) whether
  the ring centre has a blur-proportional bias on any optics. **Done when:**
  each is built or decided. Evidence: `notes/display-targets.md` § Blur shift, Real
  data.
- [ ] CAL-TARGET-SHAPE - The target's shape as a per-target property in the
  `target` group: bow (3 quadratic coefficients), pitch anisotropy and shear,
  estimated where it is identifiable and stated elsewhere. Design first
  (where it composes with the cover and CAL-TARGET-OFFSETS; it moves `fx` by
  0.3 % on the accepted rig, so it changes the metric scale). **Done when:**
  an ADR decides it, a flat truth returns zero within its σ, a known shape is
  recovered, and the three-camera rig's held-out gain reproduces through the
  library. Evidence: `notes/display-targets.md` § Terms studied for tilted
  rigs.
- [ ] CAL-TARGET-OFFSETS - Opt-in per-point in-plane target offsets in the
  `target` group, from a table or estimated jointly. **Done when:**
  synthetic offsets are recovered on both backends, σ agrees with
  Monte-Carlo, and the held-out gain shows on `scheimpflug_rig_ref_cam0..5`.
  Evidence: `notes/display-targets.md` § Open questions.
- [ ] CAL-TILT-DETERMINE - Estimate a Scheimpflug tilt only when the data
  determine it, never on a small σ alone: ADR 0031's procedure (opt-in) with
  a systematics safeguard (`σ_sys`, a status). Needs: CAM-PARAM-PRIOR.
  **Done when:** the study tables reproduce through the library, ADR 0031's
  real-data gate passes with `accept` unchanged under `Estimate`, and the
  safeguard passes the archived `scheimpflug_model_study --parts tiltsweep`
  (tag `archive/studies-2026-12`) and the six ring-grid cameras, both
  backends. Evidence: `notes/scheimpflug.md` § Determination, F (the
  safeguard: § The systematics safeguard).
- [ ] CAM-PARAM-PRIOR - Gaussian priors on camera parameters (ADR 0031), the
  tilt first, solved to the posterior. **Done when:** posterior σ within 5 %
  of the analytic one, the C1 table reproduced, JSON round-trips, typed
  errors for a prior on a fixed parameter or σ ≤ 0. Evidence:
  `notes/scheimpflug.md` § Determination, C.
- [ ] CAL-TILT-FOCUS - What remains of the focus tilt: (1) ChArUco blur from
  calib-targets; (2) the `m_p` conflict, and the measured pitch in the first
  capture's entries; (3) the per-unit direction gap; (4) two-view fits; (5)
  the detector width against the PSF's second moment. **Done when:** each is
  resolved or recorded as a limit. Evidence: `notes/tilt-from-focus.md` §
  Two patterns, six cameras.
- [ ] CAL-BLUR-STUDY - Does corner blur improve a calibration? Residual
  variance against blur (a noise model as weights), signed residual against
  `∇(σ²)`, view checks (motion, out of focus). **Done when:** each is judged
  on held-out error, findings pinned by tests, harness deleted. Evidence:
  `notes/tilt-from-focus.md` § Open questions.
- [ ] CAL-TILT-PUPIL - Study whether the geometry measures the pupil
  magnification `m_p` (Steger's `d`): the sensor pitch, a synthetic study,
  then the six ring-grid cameras. **Done when:** `m_p` is recovered with σ
  against Monte-Carlo, or shown not to be. Evidence:
  `notes/scheimpflug-literature.md` § Open questions.
- [ ] CAL-TILT-SEED-INIT - With a tilt seed and no intrinsics seed, evaluate
  every reference `K` of the full sweep (grid, decomposition, refinement) at
  the seeded tilt and keep the best, a fixed-tilt mode of
  `estimate_scheimpflug_intrinsics_iterative`. **Done when:** the
  degenerate draws and camera reach the full-seed result, nothing else
  moving, both backends. Evidence: `notes/scheimpflug.md` § Open questions.
- [ ] CAL-TILT-BOUNDS - Solve the seeded route's joint stage unbounded, the
  bounds only a runaway fallback; opt-in until measured. **Done when:**
  table B's bad seeds and the real-data `basin` (×0.5, ×2 focal) pass,
  `accept` unchanged and the `k1` trap avoided, both backends. Evidence:
  `notes/scheimpflug.md` § The seeded solve and its basin.
- [ ] CAL-INIT-ALTERNATION-RATE - The iterative Zhang / distortion
  alternation (`estimate_intrinsics_iterative`) converges slowly from a
  start away from the truth: each homography, fitted to partly undistorted
  pixels, absorbs most of the remaining radial error, so `k1`'s error
  shrinks by under 1 % per round (about 400 rounds to 1 % on the unit
  test's views). Decide whether to change the scheme (e.g. a joint linear
  solve or a reprojection-space step) and correct the book's "1–2
  iterations suffice". **Done when:** a seed-error sweep (focal ±10 %,
  principal point, distortion strength) measures rounds-to-1 % before and
  after, workflow numbers unchanged or the change opt-in. Evidence:
  `linear/src/iterative_intrinsics.rs` test
  `seeded_refinement_honors_either_fixed_radial_coefficient`.
- [ ] CAL-SEEDED-ALTERNATION - An opt-in "seeded intrinsics, still run the
  alternating distortion fit" mode in the workflows (today a seeded
  intrinsics skips Zhang and the distortion fit), on the seed
  (`IntrinsicsManualInit` / `RigIntrinsicsManualInit`), not the config.
  Needs: CAL-INIT-ALTERNATION-RATE. **Done when:** the same seed-error sweep
  shows a wider basin or faster convergence than the 1.0 seeded path.
- [ ] CAL-TILTED-HANDEYE-CLOSE - The six-camera tilted captures'
  hand-eye stage does not close without robot-pose refinement. The
  captures are eye-in-hand (the rig rides on the robot, the display is
  static): the removed `tilted_*_he_eth` entries, which diverged (1e21 px)
  or failed with a singular matrix or a non-finite Jacobian in 7–10 of 15
  fold fits (`_rigid`), were that data in the wrong mode. What remains:
  (a) a hand-eye mode the data contradict ends in a 1e21 px result instead
  of a typed failure, and a divergence or a non-finite Jacobian is a typed
  failure, never a result; (b) in eye-in-hand, `tilted_*_he_eih_rigid` ends
  at 14–17 px fitted (17–19 px predicted from the robot) because the
  recorded robot poses and the images disagree systematically by about
  0.3° and 2 mm. The `tilted_*_he_eih` accept gate passes only because the
  refined robot poses absorb it. Decide whether (b) is the robot data's or
  the solver's.
  **Done when:** (a) is refused with a typed reason, and (b)'s cause is
  pinned and the rigid fits either close or are refused with a typed
  reason. Evidence: `notes/display-targets.md` § Target cover, Through the
  library route.
- [ ] CAL-RIG-SEEDED-TILT - The rig workflows' per-camera intrinsics stage
  runs the staged tilt sweep (bounded ±0.30 rad around 0) for a camera
  whose tilt `per_cam_sensors` seeded (`rig_family/stages.rs`, the
  `optimize_camera` call of `step_intrinsics_optimize_all`): the seed
  only replaces the linear stage's sweep. Single-camera hand-eye and planar
  intrinsics start from the seed through `planar_family::optimize_seeded_tilt`;
  the rig needs a per-camera seeded flag in its stage state to route there.
  It moves seeded rig results, so it is opt-in or measured first.
  **Done when:** a seeded rig tilt starts the tilted solve, pinned by a
  test failing before the fix, unseeded rigs unchanged.
- [~] CAL-HOLD-K1K2-DEFAULT - Make `intrinsics_init.hold_fixed_k1_k2` the
  default: without it, a `k1`/`k2` the camera holds is fitted linearly and
  then held at that fit (an unseeded synthetic run kept `k1 = 0.07`,
  `k2 = −2.06` against a truth of −0.2, 0.05). It moves results, so it is a
  break (AGENTS.md §8). **Reopen when:** the next major release is planned;
  batch it with the other breaks.
- [ ] CAL-MULTI-TARGET - Several targets with unknown relative poses,
  estimated jointly. **Done when:** a synthetic two-target scene recovers
  them and the cameras on both backends.
- [ ] QUALITY-TILT-TANGENTIAL-RIG - The quality report's conditioning check
  names free `p1`, `p2` beside a free Scheimpflug tilt only where the result
  carries the covariance of its last iterate; the rig and hand-eye exports do
  not. **Done when:** a rig and a hand-eye run with both free carry the
  warning, tested. Evidence: `notes/display-targets.md` § Terms studied for
  tilted rigs.
- [ ] REPORT-SECTIONS - Hand-eye (pose, σ, robot refinement) and laser-plane
  sections in the HTML report. **Done when:** `tests/html_report.rs` checks
  them for every problem type.
- [ ] RESID-FREE-POSE - A public accessor for the free-pose residuals of
  hand-eye and rig exports (`intrinsic_floor_*`, hidden today), so
  `analysis::residual_map` sees the camera model alone (ADR 0034). **Done
  when:** with robot noise and a correct model, the free-pose map shows no
  significant field where the chain-level map does.
- [ ] QUALITY-SYSTEMATIC-RESIDUAL - Warn on a significant systematic field
  in a camera's residual map, opt-in until measured. Needs:
  RESID-MAP-SIGNIFICANCE. **Done when:** false-alarm and detection rates are
  measured on the suite and on synthetic missing-term runs, both backends.
- [ ] RESID-MAP-SIGNIFICANCE - Root-cause the residual map's shift over
  refits and decide whether the map states it. **Done when:** the cause is
  pinned by a test and the no-field gates are unchanged. Evidence:
  `notes/uncertainty.md` § Open questions.

## Multiple-view geometry (phase 3)

Design: ADR 0028; what each σ promises: `notes/mvg-measurements.md`.

- [~] MVG-METROLOGY-XREPO - `../vision-metrology` adopts `mvg::metrology`, a
  cross-repo change parked by the maintainer: it would make that
  image-processing library, with its own f32 camera model, depend on the
  calibration facade. **Reopen when:** it needs measurements with σ.
- [~] MVG-HANDEYE-STAGED - The hand-eye and its cross terms to the planes in
  a staged laser export (`rig_laserline_device`); a rig built from it with
  `with_handeye` counts the hand-eye exact. Parked: the joint
  `rig_handeye_laserline` export carries them. **Reopen when:** a staged
  laser user needs robot-frame points with the hand-eye's share.
- [ ] MVG-TWO-VIEW - Optimal two-view triangulation (Lindstrom); covariance
  of F and H (E and the robust relative pose have theirs), of a refined
  all-inlier `recover_relative_pose`, and the calibration's share (through
  `add_calibrated_rig`'s camera blocks, which needs the unprojection at dual
  numbers); GRIC model selection; LO-RANSAC/MSAC with an adaptive iteration
  count; P3P/EPnP inside RANSAC. **Done when:** each is in `vision-mvg` with
  a synthetic ground-truth test and each new covariance agrees with
  Monte-Carlo.

## Detectors (phase 3)

- [ ] DETECT-PB-UPSCALE - Whether the PuzzleBoard corner pass still needs
  the 2× upscale (`DETECT_UPSCALE`) with calib-targets 0.17 (one render: 49
  saddles native, 36 upscaled): saddle counts, RMS and render error on
  `saddles_land_at_the_rendered_corners` and the private PuzzleBoard
  entries. **Done when:** dropped (a result change) or kept with
  the measured reason in its rustdoc.
- [ ] DETECT-CORNER-DEFAULT - Whether the saddle-point refiner is the right
  default corner localizer of chess-corner targets. Studied without ground
  truth on every bench dataset (`notes/corner-localizer-study.md`): at
  radius 2 under ChESS it removes the centre of mass's pixel locking and
  lowers the corner noise (refit −27 % chessboard, −12 % PuzzleBoard, −3 %
  ChArUco), at ChESS's corners and cost; it does not lower the parameters'
  split-half scatter on chessboards, and the robot-predicted views are
  neutral to slightly worse (`kuka_1` 4 % worse in every fold, the
  PuzzleBoards neutral). Nothing shows it more accurate. **Done when:** a
  real capture with a truth (a measured rig, or held-out views scored
  against a reference calibration) decides it, and the default is kept or
  changed with refrozen baselines, the reason in the book. The default was
  changed for chessboards and PuzzleBoards in 1.4.0 by the owner's decision
  before this was met; the item stays open.
- [ ] DETECT-PB-ORIGIN-HINT - A PuzzleBoard declared at the wrong origin
  decodes nothing (the fixed-board search admits only the declared
  board's origins) and says only that the decode failed. On a decode
  failure under the fixed-board search, run one full-pattern search on the
  same corners and, when it decodes, report the master rows and columns
  the visible corners decode to beside the declared board's, as a typed
  field of the not-found detail (a view shows part of a board, so it
  bounds the origin rather than naming it). Deferred from the refiner
  change: it adds a detail type to the v1 contract and a second decode on
  every failed view. **Done when:** a board rendered at one origin and
  declared at another reports where it decodes, tested, and a correct
  declaration costs nothing extra.
- [ ] DETECT-LOCATOR-SADDLE - The Radon locator places a corner by the
  fit to Radon's response peak. Since chess-corners 2.2 a Radon corner
  can also be placed by a saddle-point fit, which is closer to the truth
  on rendered boards: on 72 ChArUco views with squares of 33 and 60 px
  the RMS error is 0.12 instead of 0.25 px and 96 instead of 89 % of the
  corners are found. On `scheimpflug_rig` the saddle point under ChESS
  had the larger reprojection RMS (0.817 px against the locator's 0.522
  px, `notes/planar-intrinsics.md`). That comparison is not of this fit,
  and no other real capture has tested it: it needs real-image evidence
  first. **Done when:** the fit is measured on that rig and further real
  ChArUco captures, and an option of `radon_locator` asks for it, off by
  default; or dropped with the reason.
- [ ] DETECT-PUZZLE-WINDOW - Choose the PuzzleBoard's saddle-point window by
  the cell size. The default has radius 2 px of the image, fitted on the copy
  upscaled 2×. Measured against radius 4 on the image itself, RMS error in px
  on rendered views (blur 0.7 and 1.3 px; noise 0.3 to 5 grey levels; even
  light and light falling to 35 % across the image): cells of 9 px 0.25–0.29
  → 0.61–0.64 and of 14 px 0.07–0.19 → 0.44–0.48, as the wide window reaches
  the pattern beside the corner; of 25 px 0.027–0.033 → 0.035–0.042 with
  noise up to 1.5 and 0.11–0.16 → 0.10–0.14 with noise 5; of 40 px
  0.026–0.17 → 0.007–0.15, better throughout. On Blender renders with cells
  of 23 and 64 px it was better in even light without noise (0.011 → 0.008)
  and worse where the light falls off (0.012 → 0.018) or with noise 5 and
  little blur (0.034 → 0.038). On private real images the wide window doubles
  the error on one rig and lowers it on another. **Done when:** a rule for the window is
  measured over cell size, blur, noise and shading and on real PuzzleBoard
  rigs, and is an option, or dropped with the reason (as a default it moves
  results and waits for a major, AGENTS.md §8).
- [ ] DETECT-ZUNE-JPEG - Decide on zune-jpeg 0.5.16 or later. The
  lockfiles hold zune-jpeg 0.5.15 and zune-core 0.5.3, so a `cargo update`
  has to put both back: the newer decoder differs by up to 1 grey level
  (VitalyVorobyev/ringgrid#175), which moves the corners found in JPEG
  images. With 0.5.19 the redetected public suite changes in two entries,
  `ds8` (by up to 0.0147 px) and `opencv_stereo` (by up to 0.0051 px). The
  hold covers builds from our lockfiles only; a fresh downstream build
  resolves the newer decoder already. **Done when:** ringgrid#175 has
  settled which decoder is closer to libjpeg-turbo, and either the
  lockfiles take the new version with the suite's observations frozen
  again and its accuracy the same or better, or the hold stays with the
  reason.
- [ ] DETECT-CHARUCO-PROVENANCE - Per-corner provenance for ChArUco under
  the Radon locator: the corners the board is assembled from are placed
  by Radon, the corners the detector re-detects around decoded markers by
  ChESS, so one detection mixes two localizers' biases, and an `unlocated`
  rejection can come back as a ChESS-placed feature. Record each corner's
  localizer in `CornerDetail` (and so in the app's overlay), or re-locate
  the re-detected corners too. **Done when:** a ChArUco detail under the
  locator says which localizer placed each corner, tested on a synthetic
  board.
- [ ] DETECT-CACHE-BACKEND-PIN - Pre-existing: the detection-cache key
  carries a hard-coded `"calib-targets 0.18.2 / chess-corners 2.2.1"`
  (`backend::CALIB_TARGETS`), checked against this workspace's lockfile,
  while the published requirements are carets: a downstream build that
  resolves a later patch release reuses cached detections the new release
  would move. It happened with 1.4 to 1.6: chess-corners 2.2 moved the
  PuzzleBoard and Radon corners (1.6.1 undoes that), and neither updating
  to it nor going back to 2.1.1 changes those releases' cache key, so a
  cache can hold corners of both. 1.6.1 has a new key and computes all
  again. Either pin the detection crates exactly (`=0.18.2`,
  `=2.2.1`) or key on the resolved versions (a build script reading the
  lockfile, or hashing the lowered detector config with the crates'
  `CARGO_PKG_VERSION` exported by them). **Done when:** a caret-resolved
  patch release of a detection crate changes the cache key, tested.
- [ ] DETECT-BLUR-PATTERN-INDEPENDENT - `Feature::blur` is not yet a
  measurement of the PSF's second moment that holds across target kinds
  and blur levels. Downstream evidence (etendue gate G25.3: synthetic
  images whose blur is known exactly, sensor tilt 0–15°, both sides of
  focus): the ratio of the reported per-feature width `√(tr Σ / 2)` to
  the true PSF σ (pixel aperture removed) goes, as σ goes 0.5 → 4 px,
  from 1.046 to 1.121 on chessboards, 1.058 to 1.191 on PuzzleBoards,
  1.069 to 1.239 on plain ring grids (not monotonic, highest near
  σ = 2 px) and 1.066 to 1.366 on coded ring grids; a Gaussian part of
  0.6 px in the PSF lowers the small-σ ratio by about 0.02. It depends on
  the target kind and on the blur itself because each detector fits a
  Gaussian edge model, which matches a defocus PSF's second moment only
  for a Gaussian PSF. Used by: focus and pupil fits from a calibration
  run's per-feature blur (downstream), and `target.blur_shift`, whose
  regressor is the measured σ (a target-dependent scale changes the
  fitted coefficient; a blur-dependent ratio makes the shift nonlinear in
  the true blur). Goal: a blur estimate that reads the PSF's σ within a
  stated tolerance (to be set with the measurement, e.g. 2 %) for every
  target kind over σ 0.5–4 px, under defocus PSFs with and without a
  Gaussian part. **Done when:** synthetic images with known blur, per
  target kind (chessboard, PuzzleBoard, plain and coded ring grids; the
  downstream harness exists), show the ratio within the stated tolerance
  over that range, and the rustdoc and book state the tolerance in place
  of the current ratios. Evidence: the ratios above; the book's blur
  section.
- [ ] DETECT-MARKER-BOARD - A `marker_board` target: calib-targets'
  checkerboard with three circle markers (`MarkerBoardSpec`: `rows`,
  `cols` inner corners, `cell_size`, `circles: [MarkerCircleSpec; 3]` each a
  cell and a polarity, `circle_diameter_rel`, default 0.5), detected with
  `detect_marker_board_with_corners` over a `CornerPass`, so the
  `chess_corners` options (refiner included) apply as for the other
  chessboard-like targets. The circles fix the labels, so a partial view is
  labelled in the board frame (unlike a plain chessboard, no whole-board
  rule). Sketch: `TargetSpec::MarkerBoard { rows, cols, square_size_m,
  circles: [{ cell: [i, j], polarity: "white" | "black" }; 3],
  circle_diameter_rel }` (`deny_unknown_fields`), `MarkerBoardConfig` and a
  `DetectorConfig::MarkerBoard` variant behind a `marker` feature, a
  `MarkerBoardDetail` overlay (corners plus the three circles), schemas,
  bindings, app seed and form, a synthetic-board test and the manifest
  reference. **Done when:** a manifest with the target calibrates the
  pipeline's synthetic planar test and partial views keep their labels.
- [ ] DETECT-PUZZLEPOLE - A `puzzlepole` target (the PuzzleBoard pattern
  wrapped round a cylinder; `PuzzlePoleSpec`: `circumference_squares`,
  `start_row`, `axial_start_col`, `axial_squares`, `cell_size_mm`).
  Its object points are 3-D, so it needs a non-planar target first: every
  planar workflow initialises from a homography (`world_xyz.z == 0`).
  Sketch: the detector part is small (`PuzzlePoleConfig` → `PuzzlePoleParams`
  over a `CornerPass`, `Feature::world_xyz` from the detection's
  correspondences in metres); the calibration part is a DLT/PnP
  initialisation for non-coplanar points in the planar workflows, or a
  refusal of the target outside single-pose PnP. **Done when:** decided
  which, and the chosen part lands with a rendered-pole test.
- [ ] DETECT-TARGET-LAYOUT - One accessor for a target's printed layout,
  for an application that draws or checks a board without detecting it:
  `dataset_runner::target_layout(&TargetSpec) -> Result<TargetLayout,
  RunError>`, lowered exactly as detection is. `TargetLayout` is
  `#[non_exhaustive]` with `points: Vec<LayoutPoint { id: Option<u32>,
  world_xyz: [f64; 3] }>` (chessboard corners, ChArUco corners with their
  ids, PuzzleBoard corners with their master ids at the declared origin)
  and, for a ring grid, `rings: Vec<LayoutRing { id: Option<u32>,
  codeword: Option<u16>, centre_xyz, outer_radius_m, inner_radius_m }>`
  from ringgrid's `BoardLayout`. Ids and points equal what the detectors
  report for the same board, tested per kind. This replaces re-exporting
  calib-targets' print model (`calib_targets::printable`), which would put
  calib-targets' own semver inside the v1 contract. **Done when:** the
  accessor, its schema, its Python binding and a per-kind test against a
  detection land.
- [ ] DETECT-RING-MAPPED-PHOTOMETRIC - Upstream in `ringgrid`: a
  photometric centre fit that models the marker in the mapper's working
  frame (each sample through `working_to_image`), not through one
  projective local map. Through the true lens at `k1 = −0.38` the mapped
  photometric centres keep a −0.08 px radial pull against a 0.06 px RMS
  floor without distortion (ADR 0038). **Done when:** a `ringgrid` release
  fits photometric centres through the mapper and the synthetic test's
  mapped radial error is at the floor, or this is parked with the measured
  reason. Evidence: `notes/ringgrid-bias.md` § Strong lens distortion.
- [ ] DETECT-RING-LOCALMAP-DOC - Upstream in `ringgrid`: the rustdoc of
  `DetectedMarker` and `PixelMapper` says a mapped detection works in the
  working frame; say that photometric centres are fitted in image pixels
  through a projective local map. **Done when:** the `ringgrid` docs say
  it.
- [ ] DETECT-RING-DISTORTION-REAL - Whether
  `detector.ringgrid.distortion_aware` improves calibrations from real
  images. The rendered-image part is done: on the replay's Blender renders
  (real poses and lenses, rendered pixels with ground truth; a three-camera
  rig with two ring sizes and a six-camera tilted rig) it brings the
  detections, the intrinsics and the hand-eye translation closer to the
  truth, while the hand-eye rotation, limited by the reference camera's
  principal point, got worse on two of the three runs. On real captures an
  earlier revision moved features by 0.02–0.07 px radially, with the
  common-feature RMS changing by −9 % to +3 %. **Done when:** a real
  capture with a truth (a measured rig) shows it or not; the book says
  which. Evidence: `notes/ringgrid-bias.md` § Strong lens distortion,
  § Ground-truth validation.
- [ ] DETECT-RING-PROBE-CACHE - The distortion-aware pass's probe (the
  plain adaptive detection that measures the markers before the mapped
  detections) detects again an image whose plain detection the first pass
  cached, and a camera that falls back is detected twice in a run without
  a cache. **Done when:** the probe reads the first pass's cached (or
  in-memory) plain detection, and a fallback camera's images are detected
  once per run. Evidence: ADR 0038 § Consequences.
- [ ] DETECT-RING-DISTORTION-BINDING-TESTS - Python tests of
  `detection_detail(lens=…)` / `cached_detection(lens=…)` and studio-core
  tests of `run_lenses` (a fallback camera, a failed second pass, a run of
  another dataset). **Done when:** both test suites cover them.
- [ ] UQ-RINGGRID-WEIGHT-DEFAULT - Decide whether
  `detector.ringgrid.covariance` becomes the default; not while the stated
  centre σ is short on sharp markers. **Done when:** a covariance honest per
  blur bin, or a second tilted capture family (a printed target), decides
  it; a default change waits for a major after 1.0.0. Evidence:
  `notes/display-targets.md` § Tilted captures.
- [ ] DETECT-LASER-LINE - No built-in laser-line extractor, so `vcal` and a
  project cannot run a laser topology without user code, and a laser rig on a
  covered display needs a line finder that tells the pattern's line from the
  reflection off the cover's top (the book's recipe carries one in Python).
  And `LaserPixelExtractor::extract` gets the image and the `[laser]` table
  only: no camera or view identity, so an extractor cannot take the laser's
  side per camera, or mask the ink from the view's target frame. Design first:
  a provided method with the context (additive), and an extractor in
  `vision-calibration-detect` with its settings in `[laser]`. **Done when:**
  both ship and the recipe needs no extractor of its own.
- [ ] DETECT-RING-PITCH-NAME - `pitch_m` of a hexagonal ring grid is the
  lattice pitch, `1/√3` of the marker distance; stated as the distance it
  scales the calibration by √3. Documented; the name stays ambiguous. An
  additive way to state the unambiguous quantity (a `marker_spacing_m`
  alternative, exactly one of the two), or a detection-time warning when the
  markers found fit the board at `1/√3` of its size. **Done when:** the
  mistake is refused or reported, or the entry is closed with the reason.

## Datasets and the regression suite (phase 3)

A versioned public suite for regression and for comparison with other
libraries. Image-free observations live in the repository and gate every PR.
Real-image entries are fetched from their publishers, not archived by us:
`kuka_1` (RWHE-Calib), `stereo` (Kaggle) and the OpenCV fisheye set
(`opencv_extra`) state no licence; DS8 is U.S. public domain. Synthetic
entries need no images. Comparison tools must run on Linux, macOS and
Windows. `stereo_charuco` stays local-only, as do the private sets.

- [ ] DATA-DS8-RIGID - One fixed relative pose between `ds8`'s cameras does
  not fit its corners: requiring it raises the RMS of cameras 0-1 from 0.145
  to 0.279 px and of 0-2 from 0.119 to 0.197 px (OpenCV 4.12 pairs at their
  minimum; the synthetic pairs barely move). Captures that are not
  simultaneous, or a mount or board that moved, would explain it. The entry's
  description also says 42 poses, and its observations hold 33 views.
  **Done when:** the cause is found and the description states what a user of
  the entry should know.
- [~] DATA-LICENCE-KUKA - The `kuka_1` images (no licence) are in LFS,
  pending the maintainer's licence request to the RWHE-Calib authors.
  **Reopen when:** they answer; without redistribution rights, drop the
  images (`suite fetch --only kuka_1` fetches them; the `planar_real` and
  `handeye_session` examples and the LFS-image tests then name it).
- [ ] DATA-MORE - RWHE-Calib `kuka_2`, `kuka_3` and Tabb's DS1–DS7 (U.S.
  public domain, as DS8), each after a licence check. **Done when:** each
  is a suite entry fetched from its publisher with checksums, or is listed
  here as failing the check.

## Bindings and internals (phase 3)

- [ ] PY-MODELS-GEN - Generate the Python config, seed and export dataclasses
  and their payload converters in `xtask/src/py_types.rs` (hand-written
  today beside `_generated_types.py`, 68 names twice), keeping a thin
  hand-written layer (`Pose`, the distortion classes). **Done when:** no
  hand-written class remains for a schema type; the Python suite and the
  parity check pass unchanged.
- [ ] PY-MVG-SCHEMA - `JsonSchema` on the MVG result payloads, schemas
  published, Python MVG types generated. Needs: PY-MODELS-GEN. **Done
  when:** they are under `emit-schemas --check` and `mvg.py` uses them.
- [ ] OPTIM-BUILDER-GAPS - What a study of a new camera or target term
  cannot say through `optim::problem`: `add_reprojection` carries neither the
  cover nor the blur shift, a user residual cannot reference a camera added
  with `add_camera`, and custom residuals run on the default backend only.
  **Done when:** each is possible, additively, or recorded as a limit in the builder's
  rustdoc. Evidence: `notes/display-targets.md` § Terms studied for tilted
  rigs.
- [ ] OPTIM-FIXED-ON-BUILDER - Give the `optim::problem` builder the hand-eye
  chain and laser residuals; build the fixed problems through it. **Done
  when:** they are, bit-identical on both backends.
- [ ] MATH-ONE-SO3-LOG - One SO(3) logarithm and one pose-from-homography
  (two of each today, in linear, optim and geometry), the guarded ones, in
  the lowest crate. **Done when:** one of each remains and the change in the
  hand-eye initializers and planar PnP is measured on both backends.
- [ ] SPLIT-LARGE-MODULES - Split modules past ~1500 lines: `bench/src/run.rs`,
  `cli/src/lib.rs`, `dataset_runner/mod.rs`, `analysis/quality.rs`,
  `analysis/compare.rs`, `optim/backend/covariance.rs`, `device_seed.rs`.
  **Done when:** split with no public path changed (`check-api`, the semver
  check and the facade doctests unchanged).
- [ ] PY-LASER-EXPORT-PAYLOAD - `RigLaserlineDeviceExport` has no
  `to_payload()` (the raw mapping is its `export`), unlike the hand-eye
  exports, so writing the result needs a different call per workflow. **Done
  when:** every Python export class has it. PY-MODELS-GEN would give it.
- [ ] LASER-VIEW-ERRORS-INDEX - `per_view_laser_errors` lists only the views
  a camera was fitted on, so a position is not a view number and an outlier
  cannot be traced to its image. Additive: the view indices beside it. **Done
  when:** the export names each error's view in Rust and Python.
- [ ] PARITY-METHODS - Extend `scripts/check_binding_parity.py` to the items
  of re-exported modules (`mvg::rectification`, `mvg::dense`,
  `optim::problem`) and to methods of bound types. **Done when:** a method
  removed from a bound Python class fails the check.
- [~] LASER-VM-05 - The bench and the private examples pin
  `vision-metrology` at `=0.4.2`. From 0.4.4 on, a column without a stripe is
  searched over its whole length. On rendered laser images 0.5.0 finds more of
  a stripe on a lit target (86 % of the columns instead of 51 % on a
  chessboard, stripe contrast 60), but takes the target's own pattern for the
  laser in 24 % of the columns without a stripe, instead of 1 % (0.4.4: 9 %).
  `min_lead` does not change that, and a `min_score` that does loses the
  stripes of contrast 30. Reported as
  [vision-metrology#261](https://github.com/VitalyVorobyev/vision-metrology/issues/261).
  Reopened by a release that rejects those columns and keeps faint stripes,
  measured on real laser images too.
- [ ] LINE-FINDER-HOME - Move the app's line finder
  (`studio-core/src/line_finder`) to `vision-metrology`, so that `vcal`, the
  bench and Python users can have it. It takes an image and settings and knows
  nothing of calibration. **Done when:** the app calls the released crate, its
  points unchanged.
- [ ] CI-PRIVATE-EXAMPLES - Build `vision-calibration-examples-private` in CI
  and move its `scheimpflug_rig_*` examples off `UnitQuaternion::from_matrix`
  (wrong at 180°). **Done when:** a CI job on every PR builds the crate.

## App and projects (phase 3)

Design: ADR 0014 (the app), ADR 0033 (projects), ADR 0035 (comparison);
developer guide: `apps/studio/DEVELOPING.md`.

- [ ] APP-WIRE-TYPES - The generated wire types instead of the stricter
  hand-written mirrors in `types.ts` (`FrameRef`, `ImageManifest`,
  `PerFeatureResiduals`, `ExportDiagnostics`) and `AnyExport`, handling the
  null and absent fields. **Done when:** no hand-written mirror of a Rust
  type remains in `apps/studio/src`.
- [ ] INTAKE-PROJECT-SET - `vcal project set`: a project's `[config]`,
  device and seed from the command line (`--set`, `--unset`, `--config`,
  `--dry-run`), on the library's `ConfigPatch` and the seed pre-flight moved
  out of studio-core. **Done when:** `project init` + `project set`
  reproduce a hand-written project and the app's `set_project_seed` uses
  the same function.
- [ ] INTAKE-SEED-SUBSET - A seed or device spec with more cameras than the
  project seeds the matching ones by id, the rest recorded as ignored; a
  missing camera, a size or model mismatch and no overlap stay errors, an
  exact match keeps its digest. **Done when:** a six-camera spec seeds a
  one-camera project of one of its cameras.
- [ ] INTAKE-REPRESENTATIVE - A device's representative run: latest starred,
  else latest pass, else latest warn (never failed or imported), returned
  with the rule that chose it. **Done when:** a device whose runs all warn
  seeds without a star.
- [ ] INTAKE-SHARED-CACHE - The detection cache in `<data root>/.detections`
  (its key is already location-independent), shared by every project over
  those images, the project folder the fallback for a read-only root.
  **Done when:** a second project does not re-detect (minutes for ring
  grids today).
- [ ] INTAKE-DEVICE-STATS - Device statistics per camera id (lens) and per
  camera set and workflow (mount, hand-eye). **Done when:** per-camera
  projects and the rig project of one device keep them available.
- [ ] INTAKE-PATH-TOKEN - A pairing token in a folder name
  (`PosePairing::PathToken`) for per-capture folders whose cameras miss
  different views. **Done when:** the sniffer resolves that pairing.
- [ ] INTAKE-DATA-STATE - A project whose images are absent shown as such in
  the Library (`ProjectEntry.data`), and a `[device]` on the sample
  projects. **Done when:** both ship.
- [ ] APP-RUN-LENS-STALE - The app's detections of a distortion-aware ring
  grid go through the lenses of the latest calibrated run even after the
  manifest or the detector settings changed since that run: compare the
  run's recorded dataset digest with the current one and fall back to the
  plain detections (and say so) when they differ. **Done when:** a changed
  manifest shows plain detections until the next run.
- [ ] APP-CAMERA-ID - The detection, map, residual, `undistorted_image` and
  viewer commands accept a camera id (an untagged number or string), as the
  comparison commands do. **Done when:** the front end uses ids.
- [ ] APP-OPEN-PENDING - While `open_project` is pending, clicks still act on
  the project being replaced (a race seen in the end-to-end tests). **Done
  when:** a Playwright test clicking during a slow open sees nothing happen
  or the new project.
- [ ] APP-VERIFY-DESKTOP - The Tauri shell has no automated test. **Done
  when:** checked by hand in `bun run tauri dev`: open a library, detect,
  calibrate a laser project (single and rig), Inspect maps and laser frames,
  Compare two runs, seed from Device; images load through `studio:` and a
  cancel stops a run.
- [ ] VIEW-FEEDBACK - Notes on a camera, view or feature in Inspect, saved as
  `feedback.json` in the run folder (typed, versioned, with a JSON Schema)
  by a studio-core command that may write only that file. **Done when:** a
  round-trip test and a Playwright test that adds and reloads a note pass.

## Comparing calibrations (phase 3)

Design: ADR 0035.

- [ ] COMPARE-LASER-SHARED - `compare_runs` refuses `Independent` for two
  laser results of separate captures (`shared_features`): `features()` keys a
  laser feature by camera and pixel only, and laser centres on whole columns
  computed from 8-bit gray levels coincide by chance (36 of 32 000 on a
  synthetic pair whose target features share none). One coincidence is
  enough. Key it by view content too, or judge sharing by the target features
  when there are any. **Done when:** the synthetic pair is accepted as
  independent, a run against itself is refused, and the project's shared
  feature count agrees.
- [ ] COMPARE-VIEWS - Per-view RMS of the views two runs share, matched by
  image content (`CalibratedRun::images`), as a `RunDifference` field;
  per-view poses stay uncompared. **Done when:** it ships.
- [ ] COMPARE-SMALL-EXCLUSIONS - The nested test with both informations at
  one common point (ADR 0035's deferred fix; needs the observations, so
  `Project::compare_runs`, the same whitening for stated per-feature
  covariances, and a rig analogue). **Done when:** the
  small-exclusion cells pass the strict `gate_null` and replace the
  characterization test. Evidence: ADR 0035, *A limitation, pinned*.
- [ ] COMPARE-NESTED-JOINT - A nested joint test of a camera's parameters
  (`NoTest::NestedJoint`). **Done when:** offered under a Monte-Carlo gate,
  or kept off with the cause stated. Evidence: `notes/uncertainty.md` §
  Open questions.
- [ ] COMPARE-MIXED-RESIDUALS - The nested test for covariances of several
  residual families or with priors (robot-pose priors, laser with
  reprojection, per-camera rig laser covariances whose view scatter is a
  maximum over cameras); `NoTest::MixedResiduals` today. Needs each family's
  variance factor in the export. **Done when:** offered with its own
  Monte-Carlo gate.
- [ ] COMPARE-SCREENING - A screening step for exclusions chosen from the
  residuals, where the nested test does not apply: outliers chosen by a
  test of its own (a studentized-residual rule with a family-wise level).
  **Done when:** it holds its level under a correct model. Evidence:
  `notes/uncertainty.md` § Open questions.
- [ ] COMPARE-GAUGE - A pose test between rig runs that held different
  cameras fixed, propagating the other run's covariance through its rig
  camera's mount (`NoTest::GaugeDiffers` today). **Done when:** the rig χ²
  Monte-Carlo passes with the second run's reference camera switched.
- [ ] COMPARE-PROJECTION-SIGMA - The σ of a rotation-compensated projection
  difference, `(I − P_R) J Σ Jᵀ (I − P_R)ᵀ` per node (a run's projection σ
  is not its scale, ADR 0034). **Done when:** it passes its own Monte-Carlo
  gate on independent captures.

## Solver backends and performance (phase 3)

- [ ] DUAL-OPS-INLINE - Propose `#[inline]` on the operators of num-dual's
  `Derivative` upstream, so that rustc can inline them in any codegen unit.
  It should speed up factrs, which has no workaround (its solves take 1.2 to
  2.6 times as long as with one codegen unit), and makes `beside_dual_ops`
  (ADR 0008) unnecessary, which gathers optim's kernels in one unit (a release
  rebuild of the crate takes 105 s instead of 41 s at 5 jobs). **Done when:**
  a release has it, both of our num-dual versions use it and the workaround
  is gone, or it is declined.
- [ ] SE3-TRUE-EXP - The true SE(3) exponential map as the default backend's
  retraction (`backend/retraction.rs`), so that both backends agree to second
  order; it moves results and departs from the tests' reference. **Done
  when:** measured on both backends and adopted or dropped with the numbers.
  Evidence: `notes/lm-stopping.md` § Open questions: solver backends.
- [~] O-FACTRS-PARALLEL - Parallel linearization for factrs (rpl-cmu/fact-rs
  #56, merged, unreleased; a breaking 0.4.0). **Reopen when:** that release
  ships; then, in one commit, require it with `features = ["rayon"]`, take
  its Jacobian as a faer-0.23 view (NALGEBRA-035), rerun `calib-bench solver`.
  Evidence: `notes/lm-stopping.md` § Open questions: solver backends.
- [ ] PERF-ANALYTIC - Cheaper derivatives in the shared frames. Against
  Ceres a solve takes 0.65–1.56× the time (`calib-bench ceres`, 2026-12-27);
  the worst is one camera on a robot, 51 / 19.7 ms against 43 / 12.7 at 1 / 12
  threads, from 7 linearizations against 5 (we stop closer to the minimum)
  and less gain from the cores. Candidates: a plain array dual in place of
  `num-dual`'s, or an analytic `ReprojPoint` Jacobian; a profile of that solve
  at 12 threads. **Done when:** it matches autodiff in tests and is
  re-measured against Ceres, or dropped with the numbers. Evidence:
  `notes/lm-stopping.md` § Open questions: solver backends.
- [ ] BENCH-COMPARE - The OpenCV harness on stereo rectification;
  `camera-intrinsic-calibration` (Rust) for KB4 and EUCM; PoseLib and
  pycolmap for MVG; the timing against Ceres on the page (it is in the README).
  **Done when:** each runs from the bench on Linux, macOS and Windows and is
  published on the Performance page.
- [~] P2-BA-DENSITY - A corner budget for the joint rig + hand-eye BA (a
  spatial subsample or per-stage decimation). **Reopen when:** the
  six-camera `scheimpflug_rig` acceptance run exceeds about 5 min.
- [~] NALGEBRA-035 - Move to `nalgebra` 0.35 / `faer` 0.24 / `faer-ext` 0.8,
  a major release (AGENTS.md §7), batched with other breaks. **Reopen
  when:** factrs releases on nalgebra 0.35; the tests' reference
  (tiny-solver) then needs a release on it too, or its frozen outputs in its
  place. Evidence: `notes/lm-stopping.md` § Open questions: solver
  backends. The move clears only part of the advisory noise a downstream
  build sees (issue 543, checked 2026-12-22): `paste` also comes through
  `gemm` (0.19 still takes it) and directly through `factrs` 0.3.0.
- [~] UQ-GROUP-SCATTER-SCALING - Scale the covariance by the scatter of each
  parameter group. Measured and not adopted (`docs/notes/uncertainty.md`,
  "View scatter per parameter group"): scaling the ordered Cholesky factor
  is better than the single factor on `ds8` and synthetic truth, and
  optimistic for the hand-eye on `kuka_1`. The ratios are reported
  (`view_scatter_groups`). As a default it would move every hand-eye σ, so
  it belongs to a 2.0.
  **Reopen when:** independent captures of one hand-eye rig (30 views or
  more each) are at hand to test it.
- [~] API-2-BREAKS - The breaks a 2.0 would take, listed here as they are
  found, with what each buys and why it cannot land additively. So far:
  NALGEBRA-035; `SolverBackend::TinySolver` (`"tiny_solver"` in configs,
  schemas and exports) renamed to what it is, the library's own engine: a
  variant and a serde value cannot be renamed additively.
  **Reopen when:** NALGEBRA-035 reopens, or a wanted change
  cannot land additively (AGENTS.md §8).

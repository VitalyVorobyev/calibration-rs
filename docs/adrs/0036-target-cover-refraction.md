# ADR 0036: A Transparent Cover Over the Target Is a Refraction Term of the Target Observation

## Context

A pattern behind glass (a display's front glass, a protective plate) is seen
displaced by refraction: the ray from camera centre `C` to the pattern point
`P` leaves the cover's top surface at an exit point `Q` that depends on the
direction from `C`. For a plane-parallel layer of thickness `t` and index `n`
the displacement has two parts. The part that is the same for every view
direction, the apparent rise `t(1 − 1/n)` at normal incidence, equals moving
the target along its normal: a target pose takes it up exactly. The rest
grows with the incidence angle and differs between cameras that see one
target pose from different directions.

Measured on two six-camera tilted captures (registry ids
`tilted_coded_he_eih`, `tilted_plain_he_eih`; `docs/notes/display-targets.md`):
one camera with its own pose per view absorbs the cover; a rig with one
target pose per view does not. Modelling it takes the rig stage's held-out
RMS from 0.249 to 0.186 px and from 0.198 to 0.154 px, estimates
`t = 1.505 ± 0.027` and `1.601 ± 0.039 mm`, and moves the camera rotations
by 1.4–1.8 mrad (median; up to 2.7). An earlier study
(`display-targets.md`) found no gain from a cover because it gave
each camera its own pose per view.

Gauges and observability: with free pose translations the plane offset along
the normal and a global scale of the scene are exact gauges (the thickness
scales with the scene). The index is not identifiable in practice: fits at
1.33 and 2.0 differ by under 0.001 px, and the thickness found changes by up
to about 16 %. The thickness is observable only where one target pose is seen
from several directions: two or more cameras in a view, or a moving camera
with known motion (a hand-eye chain over one target pose).

## Decision

- **A value type `core::TargetCover { thickness_m, refractive_index }`** with
  the exit-point map. The cover is evaluated at the model's own geometry: the
  camera centre from the current pose chain, never the observed pixel.
- **The exit point is solved by four fixed Newton steps** on Snell's law in
  a parametrization that is smooth at normal incidence and continues to a
  negative thickness (so a fit can cross zero), generic over `RealField` so
  autodiff differentiates through it. Measured: agrees with bisection to
  < 1e-15 m over 1–5 mm, n 1.33–2.0, 0.05–1 m and 0–80°; the dual-number
  derivative matches finite differences.
- **In the IR the cover is an option of the reprojection factor**, not a new
  factor kind: `ReprojPoint` takes an optional refraction (the index as factor
  data) and then one more parameter, a shared 1-D thickness block. The
  default path is the unchanged residual, bit-identical without a cover. The
  camera centre comes from the chain generically (four chain evaluations), so
  every pose chain (single pose, rig, hand-eye, robot deltas) gets the term
  on both backends without per-chain code.
- **Config: a `target` group** (`TargetConfig`) on `RigExtrinsicsConfig`,
  `RigHandeyeConfig` and `PlanarIntrinsicsConfig`, holding
  `cover: Option<TargetCoverSpec>`. `TargetCoverSpec` is the manifest's type
  (dataset crate), used by the config as is: one JSON shape, one Python class.
  The thickness is `{"kind": "stated", "thickness_m"}` (held fixed;
  `TargetCoverSpec::stated`, `StatedCoverThickness` in Python) or
  `{"kind": "estimate", "initial_m"}`; the index defaults to 1.5 and is never
  estimated. A user-supplied value is `Stated` throughout the API
  (`Noise::Stated`, `ImageNoiseSpec::Stated`, ADR 0024), so the held
  thickness is too. `TargetConfig::with_cover` is a builder on `self`, like
  `with_blur_shift`. The cover's wire form (`TargetCover` in an export)
  accepts unknown keys, so a 1.x export that adds a field still reads (ADR
  0012); the config and manifest forms keep rejecting them.
- **Manifest: `DatasetSpec.target_cover`**, a sibling of `target`, not a
  field of each `TargetSpec` variant (one field instead of one per variant
  and its wire type). The runner moves it into a config without a cover; a
  config with a different cover is an error, not a choice.
- **Where it is estimated.** Rig BA estimates it when asked; the per-camera
  stages hold it at the stated or initial value; the hand-eye BA starts from
  the rig stage's value and refines it. Estimation where no view has two
  cameras is a typed error at the first step; planar intrinsics refuses
  `estimate` at `set_config`. An estimated thickness is in the export
  (`target_cover`) with its σ (`target.cover_thickness` in the covariance);
  a stated one is listed as fixed.
- **The laser workflows** take the cover too (see *Laser stages* below):
  the laser line lies on the cover's top surface, seen directly.
- **Unsupported elsewhere, refused:** single-camera hand-eye. Analyses that
  free each camera's pose (intrinsic floor, next-view planning) leave the
  cover out; the residual a run exports includes it.

## Consequences

- Additive: new types, optional config and manifest fields skipped when
  absent, optional export fields, no schema or session version bump; default
  results unchanged bit for bit.
- The `target` group is where a non-ideal target geometry goes
  (CAL-TARGET-OFFSETS): per-point offsets change the pattern points `P`, the
  cover maps `P` to `Q`; they compose without touching each other.
- An estimated thickness takes up any other view-angle-dependent error. On
  an uncovered machined plate (`ipgs_rig`) it comes out −0.035 ± 0.003 mm
  and lowers the held-out RMS by 9 %, with photometric and with ellipse
  centres alike. Hence the term is opt-in per target, declared only for a
  target that has a cover, and an estimate's σ is its noise part only. The
  cause on the plate is open (`docs/notes/display-targets.md`).
- Follow-ups: single-camera hand-eye estimation through the robot chain;
  other topologies.

## Laser stages (addendum)

**Physics.** The corners are seen through the cover, as above. The laser
line scatters on the cover's top surface and is seen directly, without
refraction: its points lie on the plane `z = ±t` of the target frame, on the
camera's side (the sign of the camera centre's `z`, from the model's pose
chain). Both laser residuals (point-to-plane, line distance) intersect the
pixel's ray with that surface instead of `z = 0`; the surface's pose is
`cam_se3_target · Translation(0, 0, ±t)`, so the laser cores, statistics,
diagnostics and the linear plane fit take a shifted pose and are otherwise
unchanged. `t` is the same parameter as the corners': stated, it is held;
estimated, it is the shared 1-D block, and the laser residuals inform it
too. Without the cover the line lies on the pattern plane; the planes are
then biased by the part of the offset the poses do not absorb.

**Decision.**
- **IR.** The laser factors (`LaserPointToPlane`, `LaserLineDistance`) get
  `on_cover: bool`; with it the thickness block is the factor's last
  parameter, after any robot correction. `on_cover: false` is the unchanged
  residual: no-cover results are bit-identical.
- **Config: one field per workflow, no new group.** The joint rig hand-eye
  laser calibration reuses `handeye.target` (its hand-eye stage's cover is
  the joint stage's: stated, held; estimated, the hand-eye stage's value
  starts the joint stage, which refines it). `LaserlineDeviceConfig` gets
  `target: TargetConfig` with a stated thickness only (one camera with its
  own pose per view, as planar intrinsics) and no blur shift. A rig
  laserline device takes the cover from its upstream calibration
  (`RigUpstreamCalibration.target_cover`, filled from a rig hand-eye
  export): one cover per target, declared where the target was calibrated;
  its manifest refuses `target_cover`. The upstream's thickness σ enters
  the planes' covariance with the other held upstream parameters.
- **Exports** carry `target_cover` (optional, skipped when absent); an
  estimated thickness has its σ under `target.cover_thickness`.
- **factrs.** factrs 0.3 takes at most six variables per residual. A
  covered laser residual with a per-view robot correction (hand-eye chain,
  refined robot poses) needs seven, so that one combination is refused at
  `set_config` (factrs backend, a cover and `joint_optimize.robot_poses`
  refined) and by the backend's compiler as a typed error; every other
  chain runs covered on both backends and they linearize identically
  (parity test over every camera model).

**Gauges.** The gauges of the rig stages: with free pose translations, the
plane offset along the normal and a global scale (the laser planes' offsets
scale with the scene). The laser adds no gauge: the surface sits at `t` in
the target frame, the planes are in camera frames.

**Measured** (synthetic, three cameras on a 35° ring at 0.2 m, a laser
plane per camera, 12 views, 0.1 px on corners and laser pixels;
`pipeline/tests/laser_target_cover.rs`): see
`docs/notes/display-targets.md` § Target cover.

**Open questions.**
- *Hypothesis*: a single camera's laser residuals over many plane
  orientations relative to the board may determine `t`: the line's height
  above the pattern moves the plane differently per board tilt, and a
  view's pose absorbs only the refraction's view-independent part. The
  laserline device keeps a stated thickness until a test decides it: a
  synthetic single-camera sweep of board tilts with `t` freed in the optim
  laserline bundle, measuring `t`'s σ, its Monte-Carlo agreement and the
  no-gain test on uncovered data.

## Alternatives rejected

- **A fixed-point iteration on the exit point**: converges slowly at grazing
  incidence and is not smooth at `t = 0`; Newton in the chosen variable is.
- **Evaluating the refraction at the observed pixel's ray**: shrinks the
  residual with the noise and passes a held-out check that shares the flaw.
- **Estimating the index, or the index and thickness together**: not
  identifiable from the data; a stated σ would be meaningless.
- **A new `FactorKind`**: duplicates every match over reprojection factors
  (noise family, covariance map, backends) for one optional term.
- **The cover inside every `TargetSpec` variant**: one field per target
  family and wire type for a property that does not depend on the family.
- **A cover field on the rig laserline device's config**: a second
  declaration of what the upstream calibration already states, which could
  disagree with it.
- **Refraction of the laser line**: the line scatters on the top surface;
  no ray reaches the camera through the cover.

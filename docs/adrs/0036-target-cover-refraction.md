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
- **The exit point is solved by Newton's method**, at most four steps, on
  Snell's law in a parametrization that is smooth at normal incidence and
  continues to a negative thickness (so a fit can cross zero), generic over
  `RealField`: the iteration runs on the real parts, and one more step at the
  full scalar type gives autodiff the derivative of the implicit function.
  Measured: agrees with bisection to < 1e-15 m over 1–5 mm, n 1.33–2.0,
  0.05–1 m and 0–80°; the dual-number derivative matches finite differences.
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

**Where the line scatters is a declared property, with no default.** A
matte or anti-glare top scatters the line on the cover's top surface; clear
glass passes it to the pattern (an e-ink pigment) underneath, where it
scatters and is seen through the cover. Which one a target does is not
known in general, and a wrong guess biases the planes by hundreds of µm
(measured below), so it is a typed choice on the cover,
`TargetCoverSpec.laser_scatter: Option<LaserScatter>`: one JSON shape for
the manifest and the config, a property of the physical target. A laser
workflow with a cover and no choice is a typed error at `set_config` (the
laserline device's `target`, the joint calibration's `handeye.target`), at
`set_input` for a rig laserline device (its upstream's `laser_scatter`),
and in the manifest validator; the other workflows ignore it. A rig
hand-eye export echoes the declaration (`laser_scatter`) so that
`to_upstream_calibration` carries it to a downstream laser fit, and the
laser exports record it. `LaserScatter` has two variants, `CoverTop` and
`Pattern` (amendment of 2026-12-16, below).

**Physics (`CoverTop`).** The corners are seen through the cover, as above.
The laser line scatters on the cover's top surface and is seen directly,
without refraction: its points lie on the plane `z = ±t` of the target frame, on the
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

**`Pattern` (amendment, 2026-12-16): shipped with the exact apex model.**
A study of the laser frames of the two display captures showed the line
scatters on the pattern there (`docs/notes/display-targets.md` § Laser on
the pattern), so the variant that was held back is needed. It is the exact
model the paragraph below ends on, not the collimated sheet:

- *Forward model.* A pixel's ray meets the top surface at `X` (the surface
  pose is `CoverTop`'s) with direction `u`; it refracts to the pattern
  point `P = X + t·u_∥/√(n² − |u_∥|²) − t·ẑ·side` (closed form,
  `core::cover_refract_to_pattern`, the inverse of the exit-point map). The
  light reached `P` from the laser's apex `A` through the entry point
  `E = exit_point(P, A)` on the top surface
  (`core::cover_laser_entry_point`). The laser plane holds `A` and `E`.
- *Residual.* `n·E + d`. Written as `(n·X + d) + n·(E − X)`, it is the
  `CoverTop` residual with the plane's distance moved per pixel by
  `n·(E − X)` (`optim::factors::laserline::pattern_plane_offset`), so both
  laser cores are reused: point-to-plane is exact; the line distance is the
  distance to the line the moved plane draws on the top surface, zero
  exactly on the refracted stripe and off it scaled within `O(t/h)` of a
  pixel distance. Jacobians are the autodiff of the same generic code, the
  thickness block last as for `CoverTop`; factrs takes the same variable
  layouts and refuses the same seven-variable combination.
- *The apex* is data, per laser, in its camera's frame; the residual uses
  its foot on the current plane, so the ray `A → E` is in the plane exactly
  when the residual is zero and the stated apex's distance from the plane
  does not enter. It is required with `Pattern` and has no default:
  `LaserlineDeviceConfig.laser_apex`,
  `RigLaserlineDeviceConfig.laser_apexes_cam` (the joint calibration's
  `laserline` group). It is a config field, not part of `LaserScatter`,
  because the scatter surface is a property of the target and the apex one
  of the device; stated apexes are not used on another surface.
- *IR.* `on_cover: bool` became `surface: LaserSurface` (`Target`,
  `CoverTop`, `CoverPattern { refractive_index, apex }`).
- *Initial planes* come from the linear fit on the top surface, a fraction
  of the thickness off; the refinement resolves it.
- *Not done:* estimating the apex (weakly observable, below); a mixed
  return (a top-surface shoulder of a few per cent beside the pattern
  line); the single-camera hand-eye calibration still refuses a cover.

**`Pattern` by a collimated sheet: designed, measured, rejected.** On the pattern the line
lies on `z = 0` and is seen through the cover, as a corner is: the
observed pixel's ray refracted at the top surface and continued to `z = 0`
(the back-projection of the laser residual, which has no model point to
project). The laser sheet also refracts entering the cover, and the model
has a plane `(n, d)` but no fan apex, so the refracted sheet is not a
plane: a ray along the line (direction component `a` along it) refracts
more steeply than the ray across it. The apex-free approximation is a
collimated sheet: every ray taken along the steepest in-plane direction
`w`, refracted by Snell to `w'`; a lit pattern point `P` then entered the
cover at `Q = P − w'·t/(w'·m)` and the residual is `n·Q + d`. Its error,
from the exact fan (rays from an apex at distance `ρ` from the entry line,
`a = s/√(s² + ρ²)` at `s` along it, plane incidence `θ`), measured by ray
tracing (`n = 1.5`; plane distance at the stripe):

| t | θ | a at the stripe ends | max error | mean over the stripe |
|---|---|---|---|---|
| 1 mm | 15–60° | 0.15 (± 30 mm at 0.2 m) | 1.1–3.3 µm | 0.4–1.1 µm |
| 1 mm | 15–60° | 0.29 (± 60 mm at 0.2 m) | 4.2–12.6 µm | 1.4–4.3 µm |
| 2 mm | 15–60° | 0.15 | 2.2–6.5 µm | 0.7–2.2 µm |
| 2 mm | 15–60° | 0.29 | 8.4–25.1 µm | 2.9–8.6 µm |
| 2 mm | 15–60° | 0.45 (± 100 mm at 0.2 m) | 21.9–63.8 µm | 7.7–22.7 µm |
| 2 mm | 15–60° | 0.51 (± 60 mm at 0.1 m) | 30.3–86.9 µm | 10.8–31.6 µm |

To second order the error is `y₀·cos θ·(a²/2)(n² − 1)/(n² − sin²θ)` with
`y₀ = t·sin θ/√(n² − sin²θ)` the sheet's lateral shift in the cover; it is
one-signed (a bow toward the entry line), so the planes cannot absorb it,
and it does not shrink with more data. Against the planes' σ at the stripe
(30–80 µm in the synthetic 12-view scene, smaller on a long capture) it is
negligible only for a narrow fan (`a ≲ 0.15`); a typical line laser
spanning a display at 0.1–0.2 m reaches `a` 0.3–0.5 and 10–30 µm of
mean bias. Not shipped. The alternative is exact: the apex `A` of each
laser (a point in its camera's frame, projected onto the current plane)
makes the entry point `Q = exit_point(A, P)`, the corners' exit-point map
with `A` in place of the camera centre, and the residual `n·Q + d`, with no
approximation. The apex is a device property, stated from the mechanical
design: an error `δ` along the line moves `a` by `δ/ρ`, and to first order
5 mm at 0.2 m (at `a` = 0.3, `t` = 2 mm) leaves about 5 µm. Estimating it instead (two in-plane
degrees of freedom) rests on the second-order bow alone and is weakly
observable.

**Choosing the surface on a real capture** (measured, synthetic, exact
ray tracing of a line on the pattern under a 1.5 mm cover, the apex at the
foot of each camera centre on its plane, fitted as `CoverTop`): the planes
are off by −368, −176, −207 µm at the stripe (−5.3, −2.2, −3.6 σ; fitted
with no laser cover term: −311, +86, +38 µm); the joint thickness stays the
corners' (1.4922 ± 0.0126 vs 1.4929 ± 0.0136 mm), so it does not reveal
the mistake; the noise-free laser misfit is 6–10 µm, against 15 µm mean
laser residual at 0.1 px (+2 to +22 % at that noise). A capture decides
with an independent reference (a stripe on an object of known geometry,
or the same laser on an uncovered target), or by the residual's misfit
on a large capture; see the backlog.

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
- **A default scatter surface**: which surface scatters depends on the
  cover's finish and is not known for the display captures; a wrong
  guess biases the planes beyond their σ without showing in the thickness.
- **`Pattern` by a collimated sheet**: its bow reaches the planes' σ for
  common fans (table above); the exact apex model replaces it.

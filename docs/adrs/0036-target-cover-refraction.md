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
`tilted_coded_he_eih`, `tilted_plain_he_eih`; `docs/notes/target-cover.md`):
one camera with its own pose per view absorbs the cover; a rig with one
target pose per view does not. Modelling it takes the rig stage's held-out
RMS from 0.249 to 0.186 px and from 0.198 to 0.154 px, estimates
`t = 1.505 ± 0.027` and `1.601 ± 0.039 mm`, and moves the camera rotations
by 1.4–1.8 mrad (median; up to 2.7). An earlier study
(`display-target-residual.md`) found no gain from a cover because it gave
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
- **Unsupported elsewhere, refused:** single-camera hand-eye, laser
  workflows (the joint laser config and the manifest validator refuse a
  cover). Analyses that free each camera's pose (intrinsic floor, next-view
  planning) leave the cover out; the residual a run exports includes it.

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
  cause on the plate is open (`docs/notes/target-cover.md`).
- Follow-ups: the laser stage (the line scatters on the cover's top surface,
  so laser points lie on the plane `t` above the pattern, measured 32 µm vs
  50 µm plane-fit RMS); single-camera hand-eye estimation through the robot
  chain; other topologies.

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

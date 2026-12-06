# ADR 0037: A Blur-Coupled Centre Shift Is a Per-Camera Term of the Target Observation

## Context

Behind a tilted (Scheimpflug) sensor the feature blur varies strongly across
the image, and the photometric ring centre moves with it: on the six-camera
tilted captures (registry ids `tilted_coded_cam0..5`, `tilted_plain_cam0..5`)
the held-out residual of the sharp features is well below that of the
blurred ones, and the excess has a direction per camera. The studies before
this one ruled out extra lens terms, a substituted tilt or principal point,
a free residual field at the observed pixels, a blur-gradient centre
correction, high-order σ fields and detector-side fixes
(`docs/notes/display-targets.md` lists them). What remained is the simplest
structured term: the observed centre of a feature of blur width `σ` (the
detector's measured `PointBlur::sigma_px`) is

```text
u_obs = π(θ; T·P) + σ·c + noise,     c ∈ R², one per camera
```

A quadratic term in `σ` added nothing on those captures.

Gauge and observability: `σ̄·c` is a principal-point shift. Only `σ − σ̄`
separates `c` from `(cx, cy)`; with relative spread `r = std(σ)/σ̄` the
correlation of the two is `1/√(1 + r²)` and the variance of `c` is inflated
by `1 + 1/r²`. `c` is evaluated at the model's prediction; `σ` is a measured
covariate of the feature, not a function of the observed pixel.

## Decision

- **`core::BlurShift { u, v }`**, private fields, finite by construction,
  serialized `{"u", "v"}`. It is **not** a camera slot and not in
  `CameraParams`: it belongs to a camera paired with a target and a
  detector (it changes with the feature size; measured, the same cameras
  give different `c` on the coded and the plain target).
- **IR: an option of the reprojection factor**, as the cover (ADR 0036):
  `ReprojPoint { blur: Option<BlurCoupling { sigma_px }> }` reads one more
  2-D Euclidean block right after the camera blocks. Without it the
  residual is unchanged bit for bit. The factrs backend fuses the shift into
  the camera's `VectorVar` (arity stays within six variables). Covariance
  labels: `blur_shift.u|v` (planar), `cam<i>.blur_shift.u|v` (rig).
- **Config: `TargetConfig.blur_shift: Option<BlurShiftConfig>`**, an empty
  `#[non_exhaustive]` struct (`{}` in JSON) so a stated shift or options can
  be added later without a break. Planar intrinsics, rig extrinsics and rig
  hand-eye take it; the joint laser config refuses it at `set_config`;
  the workflows without a `target` group cannot express it.
- **Where it is estimated.** The per-camera solve runs unchanged (the tilted
  multi-start included), then one warm-started joint solve adds `c` from
  zero. The rig BA and the hand-eye BA start from those shifts and **refine
  them exactly when they refine the intrinsics** (they move with the
  principal point); when the intrinsics are held, so are the shifts.
  Measured on `tilted_coded_he_eih`, refining in the rig BA gives a held-out
  RMS of 0.2421 px against 0.2447 px held (term alone) and 0.1737 against
  0.1763 px (with the stated cover).
- **Refusals, typed and before any work** (`validate_input_config`, first
  step): a camera with any feature without a blur is
  `Error::MissingBlur { camera, without, total }`; a camera whose blur
  widths vary by less than `MIN_BLUR_SPREAD = 0.05` of their mean
  (correlation 0.9988, inflation 401) is
  `Error::BlurShiftUnobservable { camera, relative_spread, min }`. Both
  variants are `#[non_exhaustive]`, so a field can be added; the
  constant is `#[doc(hidden)]`; the rule is in the rustdoc and the book.
- **Exports**: optional, skipped when absent: `blur_shift` on
  `PlanarIntrinsicsExport` (one), `blur_shifts` on `RigExtrinsicsExport`
  and `RigHandeyeExport` (one per camera; a per-camera collection is
  plural, as `cameras`, ADR 0024). The rig step results and estimates
  (`RigIntrinsicsOptimizeResult`, `RigOptimizeResult`,
  `HandeyeOptimizeResult`, optim's `RigExtrinsicsParams`,
  `HandeyeParams`) name it `blur_shifts` too. The covariance labels keep
  the singular (`cam<i>.blur_shift.u`): each labels one camera's shift.
  `BlurShift`'s wire form accepts unknown keys, like every value type in
  an export, so a 1.x export that adds a field to it still reads (ADR
  0012). The per-feature residuals, the mean errors and the rig-stage
  report are against the shifted prediction. Held-out cross-validation
  carries each fold's `c` into the scored views with the camera.

## Consequences

- Additive: a new value type, optional config, export and step-result
  fields, two error variants on a `#[non_exhaustive]` enum; no schema or
  session version bump; default results unchanged.
- Composes with the cover: the factor reads camera, shift, chain, thickness;
  both terms on the coded rig give 0.1737 px held-out against 0.1858 (cover
  alone) and 0.2490 (neither).
- `MIN_BLUR_SPREAD` is a gauge guard, not a usefulness rule: untilted
  ring-grid captures (relative spread 0.06–0.13) pass it and get a `c` with
  a σ of 0.05–0.2 that trades with the principal point. The term is opt-in
  and meant for captures with a strongly varying blur.
- The term is not tilt-specific: on an untilted machined plate
  (`ipgs_cam1..2`) it finds a small significant `c` (6–12 σ), lowers the
  held-out RMS by 6–13 % and moves the principal point 2–7 σ. Whether that
  is the same detector bias or another field it takes up is open
  (`docs/notes/display-targets.md`); hence opt-in, and `c` read with that
  caveat.
- Follow-ups (backlog): a stated or transferred `c` (one capture's shift
  held in another), the laser workflows, the single-camera hand-eye, a
  usefulness warning for low spread.
- **The intended shape of a held shift** (not built): an optional field on
  `BlurShiftConfig`, such as `stated: Option<Vec<BlurShift>>`, one per
  camera (one entry for a planar calibration). A stated shift is held, not
  estimated, so it skips the blur-spread check (`BlurShiftUnobservable`):
  at one common blur width a held `c` is a known principal-point offset,
  not a gauge. It keeps `MissingBlur`: a feature without a measured blur
  still has no known shift. The field is additive (`{}` stays valid and
  means "estimate"), which is why the config is an empty
  `#[non_exhaustive]` struct and not a unit marker.

## Alternatives rejected

- **A camera-model slot**: would put a target- and detector-dependent
  quantity into `CameraParams`, which a calibration hands to every later
  measurement with another target.
- **Estimating `c` inside the tilted multi-start**: multiplies the
  start-point search by a near-gauge direction; the warm-started last solve
  reaches the joint minimum from the converged camera.
- **Holding `c` at the per-camera value in the rig BA while refining the
  principal point**: splits a pair the data determine together; measured
  slightly worse (above).
- **A new `FactorKind`**: the same duplication ADR 0036 rejected.
- **A separate 2-D variable in the factrs factor**: exceeds the backend's
  variable arity with the cover and a hand-eye chain.

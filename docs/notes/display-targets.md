# Display and ring-grid targets — what the target adds to the error

A target shown on a display has a pixel grid, a transparent front layer and
a stack that may not be flat; a ring-grid target's centres depend on the
markers' blur. This note holds what each adds to the reprojection error and
the target-side terms that remove it: per-point offsets, the cover (ADR
0036) and the blur shift (ADR 0037). The camera side (tilt, residual model,
field origin) is [scheimpflug.md](scheimpflug.md); the ring-grid detector's
own proof pack is [ringgrid-bias.md](ringgrid-bias.md). Dev-facing.
**Measured** marks a number a harness or test produced, **hypothesis** what
is not tested.

## Captures

The real-data evidence is private captures, not published: tilted
(Scheimpflug) and untilted rigs in front of patterns on a display, and an
uncovered plate as the negative control. The note gives their conclusions in
words. The measured numbers here are synthetic with a known truth, or
computed.

## Tilted captures with pixel-aligned targets

Measures: held-out RMS over folds by view, on all markers and on the *sharp*
ones (small blur σ), per camera and at the rig stage; two separately written
implementations agreed.

- **A display has a transparent front layer.** A rig's shared poses see it,
  one camera's poses absorb it (§ Target cover).
- **Feature centres shift in proportion to their blur**, along the image
  axis of the tilt. Left out, the shift biases the tilt and the principal
  point (§ Blur shift). It is a nuisance of camera and target, not a camera
  property, and not specific to tilted sensors.
- **The two terms add**: with both, the held-out error of a tilted rig was
  the lowest on every capture.
- **The detector cannot remove the shift yet.** The marker images carry an
  odd blur component that flips sign across the line of best focus; a skew
  term in the edge model lowers the calibration's blur slope but does not
  cancel it and worsens coded centres. The coupling of an illumination ramp
  with the blur is a small part of the shift.
- **The focus-derived tilt is a diagnostic, not a prior**
  ([tilt-from-focus.md](tilt-from-focus.md)).
- **Weighting by the centre covariance is not a default.** With cover and
  blur shift on, it lowers the sharp-marker error, raises the all-point
  error and moves the tilt. The stated centre σ is short, most on sharp
  markers, so the weights trust sharp centres too much. Without cover and
  blur shift: [ringgrid-bias.md](ringgrid-bias.md), *ringgrid 0.19*.
- **Photometric fit residuals on real images are partly structured**: sensor
  noise is white, the rest a slowly varying intensity mismatch that is not a
  common profile. A centre covariance that accounts for correlated residuals
  is right when pooled, but short on sharp markers.

## Untilted devices

- **Intrinsics and the rig stage reach the calibration-free floor** of
  `calib-bench diagnose floor` on private untilted captures, and the held-out
  error is close to the fitted one. Neither the pipeline nor the photometric
  centres carry a floor of their own there; ellipse centres do.
- **A target's quality is a length, not a pixel count.** Drawing the pattern
  on whole display pixels removes the repeatable per-corner offset of an
  aliased rendering; an anti-aliased one lowers the floor further.
- **Free the tangential terms when the lens has them.** Held at zero, they
  raise the rig-stage error and bias an estimated cover thickness.
- **Hand-eye against the robot poses as given is limited by the robot.** Its
  unit is millimetres at the tool, so its pixel error scales with the
  magnification. With per-view robot corrections the stage reproduces the
  rig's error and validates nothing.
- **Rotations about one point leave the target's scale unobservable**:
  captures need translations and more than one rotation centre.

### The display residual and per-point offsets

Studied on a private corner capture of a pattern that was not aligned to the
display's pixels, with the harness `scheimpflug_model_study` (§ The study
harnesses), `--parts target`. One joint fit over several tilted cameras (own
intrinsics, tilt and pose per view, no rig constraint) with shared target
terms; folds by capture, every target term fitted on training captures only.
Terms: in-plane offsets per point or separable (`dx` per column, `dy` per
row; gauge a planar similarity); shape `w(x, y)` (H1); a cover layer (H2); an
image field per camera (H3), evaluated at the projection; a generic
view-angle shift `a₃·tan²θ` (H4).

- **The target term that matters is in-plane.** Per-point offsets lower
  every camera's held-out error and remove the repeatable per-point part of
  the residual. They are a property of the board: per-point mean residuals
  correlate between cameras in the board frame, not in image pixels, where
  cameras that see the board turned see one offset along different
  directions. `diagnose floor` takes the correlation in the board frame. The
  offsets are part smooth in-plane deformation, part pixel-grid rounding;
  the separable form recovers most of the gain with far fewer parameters.
- **H1, the board's shape: present, irrelevant** there. A shape per camera
  lowers the error more only by growing to disagreeing values: it soaks up
  camera error.
- **H2, a cover with per-camera poses: not detectable.** A camera's own pose
  absorbs a cover almost entirely; with shared rig poses it is observable
  (§ Target cover).
- **H3, the camera field, is as large as the target term**, and the two add.
  Whether it belongs to the lens type or to the unit is open
  ([scheimpflug.md](scheimpflug.md)).
- **H4, a view-angle detector bias: not seen**, and no pixel locking.
- **The remaining floor** is a per-view smooth part that does not repeat and
  per-detection scatter that is not white. Each view samples the display at a
  different phase: an aliasing pattern fits that (hypothesis).

## Target cover

Design: [ADR 0036](../adrs/0036-target-cover-refraction.md). Code:
`core::types::target_cover` (the exit point),
`optim::factors::reprojection_model::reproj_covered_residual`,
`optim::params::cover`, the rig and hand-eye stages in
`pipeline::rig_family`. Tests: `optim/tests/target_cover.rs`,
`pipeline/tests/target_cover.rs`, the core unit tests.

**Model.** Pattern on `z = 0`, cover of thickness `t` and index `n` on the
camera's side. For a pattern point `P` and camera centre `C`, `d = C − P`,
`h = |d_z|`, `D² = d_x² + d_y²`, the exit point is
`Q = P + (tμd_x, tμd_y, ±t)` where `μ` solves

```text
G(μ) = n·μ·√((h − t)² + D²(1 − tμ)²) − (1 − tμ)·√(1 + D²μ²) = 0,
```

from `μ₀ = 1/√(n²h² + (n² − 1)D²)` by four Newton steps. Only `D²` enters
(smooth at normal incidence); a negative `t` continues it analytically; `C`
comes from the current pose chain, never the observed pixel. Measured (core
unit tests): agrees with bisection to < 1e-15 m over `t` 1–5 mm, `n`
1.33–2.0, `h` 0.05–1 m, incidence 0–80°; `t = 0` and `n = 1` are the
identity; paraxial rise `t(1 − 1/n)`; dual-number derivative matches
finite differences.

**Observability** (measured on synthetic data):
- Plane offset along the normal and global scale are exact gauges
  (`plane_offset_and_global_scale_are_gauges`: cost unchanged to 1e-6, `t`
  unchanged / scaled by 1.25).
- The index is not identifiable in practice
  (`refractive_index_is_not_identifiable`: fits at `n` 1.33 and 2.0 of data
  made at 1.5 are within 0.00013 px; `t` moves +1.3 % and +15.6 %), so `n`
  is given (default 1.5).
- One camera does not observe `t`: each view's pose absorbs the normal
  rise exactly and the rest nearly. Estimation with one camera per view is
  refused (`single_camera_estimation_is_rejected`, `validate_target_input`).

**Synthetic** (measured; four cameras in a ring looking obliquely at the
board, 0.1 px noise):

| test | result |
|---|---|
| recovery, `t` = 1.5 mm, both backends | 1.4959 ± 0.0093 mm; backends agree to 1e-8 m |
| extrinsics, rotation error | 0.46 mrad with the term, 2.40 mrad without |
| no gain, plain data | `t̂` = −0.0099 ± 0.0095 mm; extrinsics move < 1e-4; held-out 0.1006 px with and without |
| given cover, noiseless | mean error < 1e-6 px; thickness listed fixed |
| hand-eye (eye-in-hand, exact robot) | 1.5001 ± 0.0072 mm |
| Monte-Carlo σ(t), 200 trials | scatter 0.0097 mm vs stated 0.0093 mm (1.04); mean 1.4991 mm |
| pipeline from scratch (3 cameras) | rig extrinsics 1.4906 ± 0.0073, rig hand-eye 1.4909 ± 0.0066 mm |

**Real data** (private captures, not published; rig stages, held-out by
folds over views, a held-out view gets one rig pose with cameras, extrinsics
and cover held):

- Every display capture gains held-out from a cover, stated or estimated;
  the two fit equally well. The cover also moves the extrinsics and the focal
  lengths.
- **The cover is a property of the display, not of the rig**: a tilted and
  an untilted rig in front of the same display give one thickness within
  their σ, with corners as with ring centres.
- **Whether the cover limits a rig depends on the geometry.** The observable
  signal grows with the incidence angle beyond the paraxial plane offset and
  with the magnification.
- **A second rig-only term remains** after the cover. Hypothesis: a
  target-side error that depends on the tilt direction and that per-camera
  poses absorb (display flatness, or a stack one layer does not describe). A
  target rotated 180° in its plane at the same poses decides target side
  against camera or robot side.

**Through the library route** (the `RigHandeyeProblem` steps as `calib-bench
run` takes them; private captures):

- The rig-stage result reproduces the study's, on both backends.
- **Replicas with no cover:** on data simulated without one, imposing a cover
  worsens the held-out error in every draw. The captures gain instead. A
  stated thickness adds no parameter, so the gain is a cover in the data, not
  freedom of the model.
- **Hand-eye with rigid robot poses:** a stated cover lowers the fitted error
  and the error of held-out views predicted from the robot pose alone. An
  *estimated* thickness there takes up robot error and predicts worse. State
  the thickness for hand-eye work, and estimate it only at the rig stage.
  When the robot poses are refined, the per-view corrections absorb the
  cover, and the hand-eye stage repeats the rig stage.
- **Ellipse centres** can bias the estimate. Hypothesis: the ellipse centre's
  perspective bias grows with the viewing angle and enters the thickness. An
  image-level replica (ellipses rendered with no cover) would decide it.
- On the tilted captures the hand-eye with rigid robot poses does not close,
  with or without a cover: the recorded robot poses and the images disagree
  systematically, and only refined robot poses absorb it
  (CAL-TILTED-HANDEYE-CLOSE). So the cover's effect on that hand-eye is not
  measured. The same captures run in the wrong mounting mode reached a low
  reprojection error only through implausibly large robot corrections.

**Negative control: an uncovered plate** (private capture):

- A stated cover that is not there is refused by the data: the held-out
  error rises strongly and the extrinsics are pulled. The term is
  observable on a real rig.
- **The estimate on an uncovered plate is small but not zero** against
  its stated σ, with both centre methods and in every fold. The plate
  has an angle-dependent error that the thickness takes up. Consequences: an
  estimated thickness carries a model error the stated σ does not include; an
  estimate is not a test for whether a cover exists; a cover is declared only
  for a target that has one.

**Laser** (ADR 0036 § Laser stages): where the line scatters is declared
on the cover (`laser_scatter`, no default). On the top (`cover_top`) the
laser points lie on the plane `z = ±t` of the target frame, unrefracted; on
the pattern (`pattern`) see § Laser on the pattern below. Code:
`TargetCover::top_surface_in_view`, `optim::factors::laserline`
(`laser_surface_pose`, `on_cover`), the three laser problems. Tests:
`pipeline/tests/laser_target_cover.rs`, the backend parity test over every
camera model, `optim/tests/rig_laserline_consider.rs` (the upstream
thickness's share of the planes' covariance against finite differences:
error 3.4e-7 of its scale). Synthetic (measured; three cameras in a ring, a
laser plane per camera, eye-in-hand with exact robot poses, 0.1 px on corners
and laser pixels):

| test | result |
|---|---|
| joint, `t` = 1.5 mm estimated from 0, both backends | 1.4872 ± 0.0125 mm on each; backends agree to < 1e-3 σ; `fx` and extrinsic rotations within 1.74 σ |
| joint planes, mean offset at the stripe, with the term | 80, −114, −37 µm (σ there 69, 80, 57 µm) |
| joint, noise-free: plane bias at the stripe without the term | 59, 244, 250 µm (0.85, 3.05, 4.36 σ of the noisy scene); with the term < 0.01 µm |
| no gain, plain data | `t̂` = −0.0093 ± 0.0127 mm; planes move ≤ 0.22 σ_d; reprojection 0.12498 vs 0.12497 px, laser residual unchanged to 4 digits |
| laserline device, stated 1.5 mm | plane RMS at the stripe 2.5 µm with, 34.1 µm without (mean −17.9) |
| rig laserline device, upstream truth and cover | plane RMS 0.9–1.1 µm with, 378–423 µm without |
| Monte-Carlo, joint, 300 trials | RMS z: thickness 0.968, plane normal 1.016, plane d 1.013, plane at the stripe 1.008 |
| wrong surface: line on the pattern (exact ray tracing, apex at each camera's foot on its plane) fitted as `cover_top` | planes −368, −176, −207 µm at the stripe (z −5.3, −2.2, −3.6); joint `t` 1.4922 ± 0.0126 mm vs corners alone 1.4929 ± 0.0136; laser residual 15.1, 19.1, 16.8 µm vs 14.8, 15.7, 15.0 on top-scattered data; no laser cover term instead: −311, +86, +38 µm |
| `Pattern` by a collimated sheet (rejected; ray-traced bound, `n` 1.5, `t` 2 mm) | max error about 0.3·`a²` mm at θ 45–60°, `a` the half-width of the stripe over the distance |

So the thickness and the residual do not reveal a wrong surface. How much of
the offset the uncovered fit absorbs depends on the plane's tilt against the
board. A single camera with its own poses absorbs most of it (34 µm RMS
against 378–423 µm with the rig's poses held). Whether one camera's laser
lines over many plane orientations determine `t` is open (hypothesis, ADR
0036 open questions).

### Laser on the pattern

**Physics.** A clear cover passes the laser's sheet: it refracts entering,
scatters on the pattern, and the camera sees the line through the cover,
refracted again. With the angles inside the cover and `ĥ` the horizontal
directions toward the laser and the camera, the entry point `E` and the point
`X` where the camera's ray meets the top are
`E − X = t (tan θ′_l ĥ_l − tan θ′_c ĥ_c)`: the two refractions partly
cancel, and a laser on the camera's line of sight would enter where the
line is seen. The laser plane holds `E`, so the residual is `n·E + d`
(ADR 0036, amendment of 2026-12-16; `core::cover_refract_to_pattern`,
`core::cover_laser_entry_point`, `optim::factors::laserline`
`pattern_plane_offset`). A fan is not a plane inside the cover, so the
model takes each laser's apex (config, no default).

**How to tell the surface from images.** A line on the pattern follows the
pattern's brightness at the same pixels, is much weaker on dark areas than on
light ones, lights the pattern beside it, and moves toward the top-surface
return over dark areas. A line on the top surface does none of these. On
private display captures all four signs said "on the pattern", with a weak
shoulder from the top face.

**Synthetic** (measured; `pipeline/tests/laser_target_cover.rs`, the rig of
the table above, exact ray-traced scatter on the pattern, 1.5 mm, `n` 1.5):

| test | result |
|---|---|
| rig laserline device, truth upstream, noise-free, `pattern` | plane RMS at the stripe 0.009–0.012 µm (point-to-plane), 0.0001 µm (line distance) |
| the same, apexes 5 mm off | 1.3–2.1 µm RMS |
| the same data fitted as `cover_top` / with no cover | −204, −199, −204 µm / +170, +214, +188 µm (positive: the plane beyond the light, seen from the camera) |
| laserline device (one camera), stated cover, noise-free | `pattern` 0.003 µm RMS; `cover_top` −246 µm |
| joint, noise-free, `t` estimated from 0 | 1.500000 mm; planes 0.009–0.012 µm |
| joint, 0.1 px | `t` 1.4922 ± 0.0126 mm; plane means −166, 21, −4 µm against σ 70, 81, 58; cameras within 2.03 σ |
| independent reference, `CoverPattern` | residuals and Jacobians equal the tiny-solver crate's (`backend/linearizer.rs` tests) |
| Monte-Carlo, joint, `pattern`, 300 trials (`pattern_sigma_matches_noise_redraws`, registered in `scripts/uncertainty_gates.py`) | RMS z: thickness 0.979, plane normal 0.994, plane d 1.000, plane at the stripe 0.987 |

**Real data** (private captures, not published; rig laserline device outside
the bench, stated cover, apexes from the mechanical design):
- `pattern` has the lowest laser residual, then `cover_top`, then no cover,
  and the choice moves every plane, as the synthetic rows predict.
- **It does not improve the agreement between two captures.** Their
  disagreement is the same under all three models and comes from the two
  hand-eye calibrations, not from the laser model. So between-capture
  agreement cannot tell the surfaces apart; the evidence for `pattern` is the
  photometry and the residual.
- **The thickness from the laser lines alone** (the corners' calibration
  held, only the laser path's thickness scanned) agrees with the corners'
  under `pattern` and not under `cover_top`. It is conditional on the
  corners' poses, so it is a consistency check of the path, not an
  independent measurement.

**Choosing** (the book's wording): a clear cover over a diffuse pattern,
`pattern`; a matte or anti-glare top, `cover_top`. Extract the line on
light areas, or show a blank light screen for the laser frames.

### Is one layer enough?

A display can be a stack: a cover lens, a touch layer, a light guide,
adhesive, perhaps an air gap, a protective sheet.

**Theory.** Through parallel layers a ray at `u = tan θ` runs sideways by
`D(u) = Σ tᵢ tan θᵢ`, `tan θᵢ = u/√(nᵢ² + (nᵢ² − 1)u²)`, independent of the
order. A corner appears shifted on the pattern plane by `S(u) = H·u − D(u)`
(`H = Σ tᵢ`). Expanding,
`S = u·Σ tᵢ(1 − 1/nᵢ) + u³·Σ tᵢ(nᵢ² − 1)/(2nᵢ³) + O(u⁵)`.
- The `u` term is the paraxial rise; it is a shift of the target along its
  normal, an exact gauge with the pose (§ Target cover, *Observability*). So
  `Σ tᵢ(1 − 1/nᵢ)` is never observed.
- The first observable is the `u³` coefficient. `(n² − 1)/(2n³)` is 0.1827,
  0.1844, 0.1852, 0.1866, 0.1904 at `n` = 1.47, 1.49, 1.50, 1.52, 1.60: the
  fitted `t` at `n` = 1.5 is the total solid thickness within 3 %.
- The index enters at `u⁵` only: a 1.5 mm, `n` 1.5 slab refitted at `n`
  1.33 / 1.45 / 1.6 / 2.0 leaves at most 2.6 / 0.6 / 1.1 / 3.6 µm over
  0–50° (`t` 1.555 / 1.502 / 1.514 / 1.686), against 115 µm of observable
  signal. Hence `n` is stated.
- An air gap (`n` = 1) contributes `t·u` to both `H·u` and `D`: nothing to
  `S`, exactly. For a line on the pattern the laser's and the camera's rays
  both cross the gap straight, and since the order of layers is free the
  gap can be moved above the stack, where it is air: also exactly nothing.
  The gap matters only for what lies on the top face (a matte-top line, the
  top-face return), which sits `H`, not the solid thickness, above the
  pattern.

Worst error of the best single slab (`n` 1.5; `t` and the gauge free)
against example stacks, on the pattern (computed, not from data):

| stack (mm / index) | fitted `t` | max error 0–40° / 0–50° / 0–60° |
|---|---|---|
| 0.7 / 1.52 + 0.5 / 1.49 + 0.2 / 1.47 (solid 1.40) | 1.400 | 0.006 / 0.019 / 0.049 µm |
| the same with a 0.1 or 0.3 mm air gap | 1.400 | the same |
| 1.1 / 1.52 + 0.3 / 1.60 (solid 1.40) | 1.396 | 0.11 / 0.38 / 1.08 µm |
| 1.0 / 1.59 + 0.5 / 1.49 (solid 1.50) | 1.492 | 0.18 / 0.60 / 1.68 µm |

**A single slab is sufficient**: to about 2 µm by theory for these stacks. On
private captures the residual showed no trend with incidence or azimuth, and
a further slab fitted to it was zero within its σ. No multi-layer parameter
is identifiable from corners or pattern-scattered lines, so none is
implemented.

Open: the depth of the weak top-face return, which is not resolved as a peak
beside the main line. A laser frame through a strip of matte tape would place
the top face, and a narrower line or a steeper camera the shoulder.

### Where the cover is modelled (audit, 2026-12-16)

| workflow | cover in the config | export | laser surface |
|---|---|---|---|
| planar intrinsics (any sensor) | stated | `target_cover`, listed fixed | – |
| rig extrinsics, rig hand-eye | stated or estimated (≥ 2 cameras per view) | `target_cover`; σ under `target.cover_thickness` | rig hand-eye carries `laser_scatter` for its laser fits |
| laserline device | stated; `laser_scatter` required; `laser_apex` with `pattern` | `target_cover`, `laser_scatter` | both |
| rig laserline device | from its upstream calibration; `laser_apexes_cam` with `pattern` | the same; the upstream σ(t) enters the planes' covariance | both |
| joint rig hand-eye laser | stated or estimated through `handeye.target` | the same, σ(t) joint | both |
| single-camera hand-eye | stated (both stages) | `target_cover`, listed fixed | – |

- Single-camera hand-eye with a stated cover (synthetic, exact robot poses,
  1.5 mm): target height error −3 µm with, −666 µm without; reprojection
  0.126 against 0.164 px (`pipeline/tests/target_cover.rs`). One camera
  cannot estimate it.
- **One cover per physical display is not a stored object.** A thickness
  estimated at the rig stage reaches the laser fits through the rig
  hand-eye export only; a project or device file does not carry it, so a
  later planar or laserline run restates it by hand.
- The studio shows no cover (the generated API types have it); the CLI
  takes it from the manifest or the config file only.
- Defaults: a target without a cover must not get one. For the rig stages of
  a declared display target, estimating rather than stating would be the
  default worth a study.

## Blur shift

Design: [ADR 0037](../adrs/0037-blur-coupled-centre-shift.md). Code:
`core::types::blur_shift`, `optim::factors::reprojection_model`
(`split_blur_shift`, `add_blur_shift`), `optim::params::blur_shift`, the
per-camera and rig stages in `pipeline::rig_family::stages`,
`pipeline::planar_intrinsics::steps` (`refine_blur_shift`), the hand-eye
stage in `pipeline::rig_family::handeye`. Tests: `optim/tests/blur_shift.rs`,
`pipeline/tests/blur_shift.rs`, the core unit tests, the Python schema and
session tests.

**Model**: `u_obs = π(θ; T·P) + σ·c + noise`, `σ = √((ψ_xx + ψ_yy)/2)` the
feature's measured blur width (`PointBlur::sigma_px`), `c = (c_u, c_v)` per
camera, evaluated at the model's prediction (`σ` is a covariate). A point
without a blur cannot carry the term (typed error).

**Gauge**: `σ̄·c` is a principal-point shift (exact). With `r =
std(σ)/σ̄` the regressor and a constant correlate at `1/√(1 + r²)` and the
variance of `c` is inflated by `1 + 1/r²`. Estimated only at `r ≥ 0.05`
(correlation 0.9988, inflation 401), else `Error::BlurShiftUnobservable`
before any work; held at a given value it is accepted (optim and pipeline
tests). A gauge guard, not a usefulness rule.

**Synthetic** (measured, `optim/tests/blur_shift.rs`; BC5 `k1 −0.15, k2
0.08`, tilt (0.04, −0.025) rad, 14 views of a 9 × 7 board up to ±0.5 rad,
`σ = 0.6 + 8·|z − 0.52|/0.52` px, 0.1 px noise):
- Recovery, both backends: injected `c = (0.12, −0.20)`, estimated (0.150 ±
  0.023, −0.242 ± 0.024); principal point and tilt within 1.7σ; backends
  agree to < 1e-6 in `c` and 0.1 % in σ(c).
- No gain: `c = (−0.008 ± 0.023, −0.027 ± 0.024)`; camera moved ≤ 0.25σ;
  held-out 0.1381 → 0.1384 px (2-D; noise floor 0.141).
- Bias without the term, noiseless: cx −0.29 px, cy −1.20 px, tilt_x
  −0.053°, tilt_y −0.005° (tilt_x 1.5σ, cy 1.2σ at 0.1 px); with the term
  < 5e-6. The bias does not shrink with data, σ does.
- Monte-Carlo (200 draws, `#[ignore]`d, 1.5 s): scatter/stated 0.944 (u),
  0.976 (v), unbiased.
- Rig and hand-eye: two cameras with different shifts recovered within 3σ,
  with and without a given 1.5 mm cover, both backends; in the hand-eye BA
  with exact robot poses σ(c) drops from 0.016 to 0.007.
- Pipeline from scratch (`pipeline/tests/blur_shift.rs`): planar, rig
  extrinsics and rig hand-eye recover three cameras' shifts within 3σ
  (σ 0.004–0.007); missing and equal blur refused at the first step with the
  camera named; the joint laser config refuses the shift.

### Real data

Private captures, not published; the archived harness `blur_shift_study`,
folds by view, a held-out view's pose solved with camera and `c` held.

- **Tilted cameras: a clear held-out gain** wherever `c` is significant, on
  all points and on the sharp ones, and the camera (tilt, principal point)
  moves by more than its σ.
- **`c` is not a camera property.** A camera without a shift shows none on
  either of two targets, so the shift follows the camera's optics; but its
  size on one camera differs between targets with different rings. Hence `c`
  lives outside `CameraParams`.
- **Rig stage**: the term composes with the cover and adds most when the
  cover is modelled. Refining `c` in the rig BA is as good as or better than
  holding it; the default refines it.
- **Negative controls are not null.** On untilted cameras `c` is mostly
  within its σ of zero, but a capture with little blur spread can give a
  significant `c` that trades with the principal point, and an uncovered
  plate gives a small, significant one. Hence opt-in.
- **σ(c)**: the stated σ is larger than the fold jackknife on some captures
  (a reproducible residual inflates the residual-scaled σ) and smaller on
  others. Neither is a repeatability.

**Ruled out before this term** (not re-run): extra lens terms; tilt or
principal-point substitution; a free residual field at the observed pixels
(the observation-evaluated field artefact); a blur-gradient centre
correction; structured high-order σ fields; a many-parameter field;
detector-side fixes. A quadratic term in σ added nothing over the linear
one.

## Terms studied for tilted rigs

Five additive terms requested for tilted-sensor rigs on covered display
targets (issue 536) were built as residuals through `optim::problem`
(2026-12-19; with every new term at zero the rebuilt rig stage reproduces the
released one) and scored on held-out views of private captures against a
baseline with `detector.ringgrid.min_confidence: 0.30`. A term goes in if,
beyond fold spread, it improves the distance between the laser planes of two
captures, the agreement of their intrinsics and poses, or the held-out error
on a fixed marker set, and harms none.

**The baseline.** The floor of 0.30 was chosen on private captures: with the
detector's default floor the laser planes of two captures of one rig
disagree, at 0.30 they agree within the split-half noise, and nearby floors
do the same. The laser fit residual is the same at every floor, so it does
not show the disagreement. A second implementation confirmed it.

| Term | On top of the floor | Verdict |
|---|---|---|
| Pupil walk `z = e·tan²θ`, one `e` | held-out error lower; camera-to-rig agreement worse; plane distance unchanged | not accepted |
| Blur gradient `κσ∇σ` | κ differs between the captures; plane distance worse | rejected |
| Target shape, tilted rig | held-out error slightly lower; plane distance worse | rejected there |
| Target shape, untilted rig | held-out error lower in every view and fold; the bow carries nearly all | accepted (CAL-TARGET-SHAPE) |
| Joint solve of two captures | cost and one held-out error slightly higher | undecided: needs a third capture |

The pupil coefficient shifts with the detector floor by many times its σ,
which a lens property would not do; an independent value of the lens's pupil
aberration would decide it. The blur gradient was estimated from a smooth fit
of σ² per image, since the detector exposes no per-feature ∇σ, which weakens
its rejection. A held-out split on one capture cannot tell a bow from another
effect fixed in the display's frame: a capture with the pattern shifted or
rotated on the display would. The study's harness is not in the repository,
so no test pins these findings.

## The study harnesses

Archived at the git tag `archive/studies-2026-12` under
`crates/vision-calibration-bench/examples/`: `scheimpflug_model_study/`,
`tilt_identifiability/`, `blur_shift_study.rs`, `target_cover_study.rs`,
`ringgrid_weighting_study.rs`, `tilt_focus_study.rs`, `tilted_limits.rs`
and `rig_consistency/`; `git checkout archive/studies-2026-12` restores them
for a new capture. Findings that must not regress are pinned by library
tests (named in each note); a finding attributed to a harness alone is not
pinned on main.

## Open questions

**Target offsets** (CAL-TARGET-OFFSETS; the design sketch, not built):
- **Where**: the configs' `target` group, next to the cover and composing
  with it (offsets move the pattern points, the cover maps them to the exit
  point). A target geometry value in core (nominal points plus an offset
  per point id, board frame, metres) that every planar workflow reads
  instead of the bare points, so the offsets reach every problem type
  without solver changes.
- **Two sources**: (a) a table measured once per target and display
  setting, applied as fixed, its σ entering the covariance as consider
  parameters; (b) an estimate, free target points in a joint multi-view,
  multi-camera solve, gauge a planar similarity, a point free only with
  enough observations, exported with its covariance block in the shape (a)
  reads. The separable form is a possible cheaper mode.
- **Not a default**: it needs orientation diversity (several cameras, or a
  board turned in the image), else the offsets trade with the distortion.
- On pixel-aligned captures the rounding part is gone (§ Untilted
  devices); whether the smooth in-plane part is worth the term there is
  not measured.

**Cover** (CAL-TARGET-COVER-FOLLOWUPS):
- The nonzero estimate on the uncovered plate (hypothesis: the plate's
  flatness or another angle-dependent detector effect): fit a board-shape
  term with the cover free and see `t̂` move to zero, or capture the plate
  turned over.
- Whether the stated σ(t) is short on real captures (hypothesis): a
  delete-one-view jackknife or repeated captures of one display.

**Blur shift** (CAL-BLUR-SHIFT-FOLLOWUPS):
- The cause (hypothesis: the photometric ring centre has a
  blur-proportional bias on any optics, largest behind a tilted sensor; on
  an uncovered plate the term may also take up a field error correlated with
  blur). A capture with the target turned 180° in its plane separates a
  target-side from a camera-side cause; a synthetic render of rings
  through the detector at controlled blur and perspective, a third ring
  size or a point target measures the detector's share; a plate capture at
  deliberately varied focus.
- σ(c) against a repeat capture split in halves.

**Display residual**:
- Repeated captures at one pose: sensor noise changes between them, a
  display aliasing pattern does not.
- The same rig against a printed board, or the display slightly defocused:
  separates the detector-on-display scatter from the lens.
- Views at one image position over a range of depths: the depth-dependent
  camera error. Views beyond 45°: the only way a cover becomes visible to
  a single camera.

**Accuracy** (the remaining items of the accuracy studies):

| open question | settles it |
|---|---|
| Cause of the defocus- and depth-coupled displacement on a tilted ring-grid rig | the same poses at two apertures: a geometric term stays, a defocus term scales with blur (CAM-FIELD-ORIGIN, [scheimpflug.md](scheimpflug.md)) |
| Whether a window or filter in front of the lenses is tilted to the lens axis (hypothesis: a tilted plate gives a depth-dependent, non-radial shift) | the hardware description; then a plate model with three or four parameters |
| The disagreement between the distortion- and focus-derived tilt | the datasheets (pitch, focal length, f-number, pupil magnification); a capture at two focus settings ([tilt-from-focus.md](tilt-from-focus.md)) |
| Scatter on sharp markers beyond the pixel-noise covariance | repeated frames at one fixed pose; a printed target |
| On untilted devices: robot repeatability against drift against kinematic error; a view-by-view disagreement between cameras that follows the tool orientation (rig flex or a view-angle centre bias); a shared out-of-plane display shape | repeated visits to one pose over a session |

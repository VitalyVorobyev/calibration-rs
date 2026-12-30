# Scheimpflug intrinsics — proof pack

Family: single-camera intrinsics from planar-target views on a tilted
sensor (`ScheimpflugIntrinsicsProblem`), and the tilted cameras of the rig
and hand-eye workflows. Init in `vision-calibration-linear::scheimpflug_init`,
refinement in `vision-calibration-optim::problems::scheimpflug_intrinsics`,
staging in `vision-calibration-pipeline::scheimpflug_intrinsics::steps`, the
rig cameras in `pipeline::planar_family` and `pipeline::rig_family::tilted`.
Design: ADR 0011 (seeded solve), ADR 0031 (tilt determination, proposed),
ADR 0030 (residual field, on hold). Dev-facing. Evidence from private
captures is not published: the note states its conclusions in words, and
every number is synthetic or derived. What a displayed or ring-grid target
adds to the error is [display-targets.md](display-targets.md); the focus
route to the tilt is [tilt-from-focus.md](tilt-from-focus.md); the
published counterparts are [scheimpflug-literature.md](scheimpflug-literature.md).

**Derived** marks algebra, **measured** a number a harness or test prints,
**hypothesis** what neither shows.

**Harnesses.** Two study harnesses, both archived at the git tag
`archive/studies-2026-12`; every harness number below is printed by one of
them (`git checkout archive/studies-2026-12` restores them):

- the study harness `tilt_identifiability` (archived at the git tag
  `archive/studies-2026-12`,
  `crates/vision-calibration-bench/examples/tilt_identifiability/`): `scene.rs`
  cameras and view designs, `model.rs` four parameterizations and the
  Fisher information, `solve.rs` the library solves, `determine.rs`,
  `downstream.rs`, `verdict.rs`, `procedure.rs` the determination study.
  `cargo run --release -p vision-calibration-bench --example
  tilt_identifiability -- [--parts analytic,fisher,mc,basin,solver,determine,prior,rule] [--quick]`
  (about 25 + 35 minutes on 12 cores);
- the study harness `scheimpflug_model_study` (archived at the git tag
  `archive/studies-2026-12`,
  `crates/vision-calibration-bench/examples/scheimpflug_model_study/`):
  `cargo run --release -p vision-calibration-bench --features tier-b
  --example scheimpflug_model_study -- --registry
  <registry.json> --out <dir> --parts
  <parts> <dataset-id>...`, parts `lib,gen,basin,blur,xcam` (model
  variants), `field`, `fieldsweep`, `mimic`, `synth` (the residual field),
  `tiltbias`, `tiltsweep` (the tilt bias).

Their unit tests were archived with them. Pinned on main:
`vision-calibration-core::models::sensor::tests::tilt_is_a_rotated_pinhole`
(the factorization), `vision-calibration-optim/tests/tilt_without_distortion.rs`
(no tilt without distortion), `vision-calibration/tests/quality_tilt_conditioning.rs`
(the tilt's trade-offs and the σ gain of holding `p1, p2`), the facade's
`scheimpflug_intrinsics.rs`, `rig_extrinsics_scheimpflug.rs` and the
pipeline's `rig_tilted_recovery.rs` (named below). Not pinned on main: the
decentring identity `Δτx = −p1/k1`, the downstream evaluation, the
decentring seed, the plain camera's frame, the field artefact and the
tilt bias fits.

## Model

`pixel = K(sensor(distortion(projection(dir))))` (ADR 0005): pinhole
projection, a distortion model on normalized coordinates (Brown–Conrady by
default; [planar-intrinsics.md](planar-intrinsics.md)), the OpenCV-compatible
`ScheimpflugParams { tilt_x, tilt_y }` homography `H(τ) = P_z(R)·R(τ)`,
`R = Ry(τy)·Rx(τx)` (`HomographySensor`,
`vision_calibration_core::models::sensor`), then `K`. Multiplying out
(**derived**; **measured** to 1e-12 px for tilts up to (20°, 20°), pinned in
core):

```text
K·H(τ) = K'(τ)·R(τ),   K' = [ fx·R22   0        cx − fx·R02 ]
                            [ 0        fy·R22   cy − fy·R12 ]
                            [ 0        0        1           ]
```

with `R02 = −sin τy cos τx`, `R12 = sin τx`, `R22 = cos τx cos τy`. `K'` is
a zero-skew pinhole whose principal point is the foot of the perpendicular
from the projection centre to the sensor; `(cx, cy)` is where the lens axis
meets the sensor, the distortion centre. Two camera frames follow: the
**lens-axis frame** (`z` the lens axis, what an estimated tilt reports) and
the **sensor-normal frame** (`z` the sensor normal, the frame of `K'`).

## Identifiability

### Without distortion the tilt is a gauge

The camera is a pinhole `K'` looking through a lens whose frame is rotated
by `R(τ)`, the distortion applied in the lens frame. With no distortion
`R` commutes into every view pose: a tilt is undone by a common rotation
of the poses and a change of `K` (focal lengths ×`R22`, principal point by
`f·sin τ`). **The tilt is unobservable without distortion, from any view
geometry** (**derived**; the Fisher information is singular, F1's first
row; pinned by `the_tilt_is_determined_only_through_the_distortion`). This
is published (Kumar & Ahuja 2014; Steger 2017, Theorem 2; the literature
note). Such a configuration is refused before solving
([lm-stopping.md](lm-stopping.md)).

### First order: the tilt is the offset of the distortion centre

In the sensor frame the distortion is centred at
`a = (−tan τy, tan τx)` (normalized) and taken in a plane rotated by `R`.
Expanding a radial distortion decentred by `a` to first order,
`x + k1·x·r² − k1·(a·r² + 2x(x·a))`: the last term is Brown's tangential
term (Conrady's decentring), so (**derived**)

```text
p1 ≈ −k1·tan τx,   p2 ≈ k1·tan τy.
```

Left after a tangential term absorbs it: the rotation of the distortion
plane (`k1·τ·r⁴`), the decentring of `k2` (`k2·τ·r⁴`), and `O(τ²)`. A
camera rotation adds `ω + x(x·ω)`, and `(r², 0) = (r² + 2x², 2xy) − 2(x²,
xy)`, so the thin-prism `r²` terms equal the tangential ones up to a pose
rotation and a principal-point shift (`s1 ≡ p2`, `s3 ≡ p1`).

Verification (**measured**, `--parts analytic`): noise-free tilted data
fitted with the tilt held at zero.

| HFOV | corner distortion | tilt | RMS, `p` held | RMS, `p` free | RMS, `s` free | `p1` fitted / predicted |
|---|---|---|---:|---:|---:|---:|
| 30° | −0.02 | 1° | 0.062 px | 0.0014 px | 0.0034 px | 1.01 |
| 30° | −0.10 | 5° | 0.45 | 0.049 | 0.16 | 1.04 |
| 60° | −0.10 | 5° | 0.98 | 0.11 | 0.26 | 1.08 |
| 90° | −0.10 | 20° | 1.5 | 0.82 | 0.97 | 1.14 |

The tangential term takes 90–98 % of the tilt's signal at a 30° field and
60 % at 90° (24 cells printed; `p2` follows `k1·tan τy` likewise).

| combination | kind | broken by |
|---|---|---|
| tilt ↔ principal point, focal lengths, common pose rotation | exact, all orders | only lens distortion, which the tilt moves relative to the sensor |
| tilt ↔ `p1, p2`; tilt ↔ `s1..s4` | first order in `τ` and field angle | the `k1·τ·r⁴`, `k2·τ·r⁴` remainder: strong distortion at a wide field; not depth or board tilt (F3) |
| `p1, p2` ↔ `s1..s4` | first order | as above; `corr(p1, s3) = −0.995 … −1.000` everywhere |
| tilt ↔ focal length | second order (`fx' = fx·cos τ`) | `corr(fx, τx)` 0.12 at 5°, 0.68 at 20° |
| tilt ↔ `k1` | none to first order | `|corr| ≤ 0.14` everywhere |

**The mechanism of σ(tilt).** The tilt is `(c − c')/f`: the offset between
the distortion centre `c` (determined by the distortion) and the projective
principal point `c'` (determined by perspective). It is lost when either
is: weak distortion (σ ∝ 1/(f·|k1|·r²)), or a narrow field (σ floors at
σ(c')/f). `corr(cy, τx)` is near +1 when `c'` is the determined one, negative
when `c` is.

### The map (Fisher information at the truth, **measured**)

Noise 0.2 px per coordinate (σ scales linearly), poses eliminated, free set
`fx, fy, cx, cy, k1, k2, τx, τy`. Baseline: 1280×960, HFOV 50°, corner
distortion `k1·r_c² = −0.05`, tilt (5°, 0), 20 views, board tilt ±30°,
depth 1.5:1, full coverage, 12×9 corners. The Fisher σ equals the library's
stated σ to two digits in every Monte-Carlo cell (table M).

**F1 — σ(τx) in degrees** (`unobs.`: above 5°); **F1′** the same with
`p1, p2` free (`corr(p1, τx)` −0.90 … −1.000 in every cell):

| corner distortion | 10° | 20° | 35° | 50° | 70° | 90° | F1′: 20° | 35° | 50° | 70° | 90° |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | unobs. | unobs. | unobs. | unobs. | unobs. | unobs. | | | | | |
| −0.005 | 0.070 | 0.19 | 0.39 | 0.57 | 0.83 | 1.1 | unobs. | unobs. | unobs. | 3.6 | 2.7 |
| −0.02 | 0.13 | 0.034 | 0.067 | 0.12 | 0.19 | 0.26 | 3.3 | 1.8 | 1.2 | 0.82 | 0.61 |
| −0.05 | 0.14 | 0.056 | 0.018 | 0.030 | 0.057 | 0.081 | 1.1 | 0.64 | 0.43 | 0.28 | 0.19 |
| −0.15 | 0.14 | 0.065 | 0.031 | 0.016 | 0.0079 | 0.0062 | 0.23 | 0.13 | 0.082 | 0.052 | 0.021 |

`corr(cy, τx)` is 0.98–1.000 wherever σ(τx) > 0.1°, −0.8 … −0.87 in the
narrow-field cells (the 10° column needs `k1` up to −12: read it as a
limit, not a lens).

- **F2, tilt size**: σ(τx) = 0.028–0.033° and σ(cy) = 1.1–1.4 px for every
  tilt from 0 to (20°, 20°); only the focal coupling grows (`corr(fx, τx)`
  0.12 → 0.68, the camera block's condition 245 → 992).
- **F4, image size**: σ(τ) ∝ 1/f (0.054° at 720×540, 0.017° at 1920×1080)
  while σ(c) stays 1.2–1.6 px: a tilt is a principal-point offset over `f`.

**F3 — view design** (baseline camera; last column a weak lens, −0.01):

| factor | level | σ(τx) ° | σ(fx) px | σ(cy) px | σ(τx) ° with `p` free | σ(τx) °, weak lens |
|---|---|---:|---:|---:|---:|---:|
| baseline | | 0.030 | 0.68 | 1.3 | 0.43 | 0.27 |
| views | 5 / 10 / 40 | 0.065 / 0.048 / 0.022 | 1.7 / 1.1 / 0.42 | 3.0 / 2.1 / 0.92 | 1.0 / 0.61 / 0.32 | 0.61 / 0.43 / 0.18 |
| board tilt | ±3° / ±10° / ±45° | 0.025 / 0.025 / 0.035 | 2.0 / 1.5 / 0.51 | 1.5 / 1.3 / 1.5 | 0.43–0.44 | 0.26–0.30 |
| depth ratio | 1 / 2 / 3 | 0.029–0.031 | 0.65–0.71 | 1.3 | 0.42–0.46 | 0.26–0.27 |
| coverage | central 50 % / left half | 0.072 / 0.11 (τy 0.20) | 1.3 / 2.3 | 3.0 / 5.0 | 1.9 / 1.0 | 0.58 / 1.0 |
| roll | 0 / ±90° / ±180° | 0.030–0.034 | 0.66–0.68 | 1.3–1.6 | 0.41–0.45 | 0.27–0.31 |

The tilt needs coverage of the periphery, where the distortion is; depth
range, roll and board tilt do nothing for it (board tilt is for the focal
length).

**F6 — free sets** (σ(τx) in degrees, × inflation over the σ with the rest
known):

| cell | default | + `k3` | + `p1, p2` | + `s1..s4` | + `p`, `s` | `corr(τx, p1)` |
|---|---:|---:|---:|---:|---:|---:|
| baseline (50°, −0.05) | 0.030 (×3.0) | 0.030 | 0.43 (×43) | 0.20 (×20) | 29 (×2900) | −0.997 |
| 90°, −0.15 | 0.0062 (×1.3) | 0.0071 | 0.021 (×4.4) | 0.010 (×2.2) | 0.21 (×45) | −0.953 |
| 20°, −0.02 | 0.034 (×1.3) | 0.034 | 3.3 (×126) | 0.22 (×8.6) | 80 | −1.000 |

`p1, p2` are well determined with the tilt held (σ(p1) 8e-5 at baseline)
and lost with it free (1.2e-3): the pair is the problem.

**Table M — stated σ against Monte-Carlo** (100 draws per cell through
`optimize_planar_intrinsics` from the truth; scatter / mean stated σ over
`fx, cx, cy, k1, τx, τy`; Factrs agrees to 0.016; "tight" stops at a 1e-14
relative decrease):

| cell | ratio, default stop | ratio, tight | notes |
|---|---|---|---|
| baseline; HFOV 20°; tilt 20°; 5 views; board ±3°; left half; 0.5 px | 0.84–1.15 | 0.85–1.15 | |
| weak distortion (−0.005) | **0.69–0.82** (k1 1.02) | 1.03–1.15 | the default stopped in the valley; fixed by the σ-unit stop |
| `p1, p2` free | **0.76–0.89** | 0.89–1.01 | σ(τx) 0.42°, 14× the default's |
| `p1, p2` free, 90°, −0.15 | 0.72–1.03 | 0.72–1.03 | stated σ of τx, `p1`, `cy` 25–40 % above the scatter |
| true `p1 = 5e-4`, `p` held | 0.89–1.15 | 0.89–1.15 | **bias τx +0.19° (6σ), cy +4.5 px (3.4σ)**; predicted 0.195°, 4.7 px |
| true `p1 = 5e-4`, `p` free | 0.79–0.89 | 0.89–1.02 | no significant bias; σ(τx) 0.42° |

Every result had a covariance. Where the tilt is determined the stated σ is
honest on both backends; the default stop's under-dispersion in the valley
is gone with the σ-unit rule ([lm-stopping.md](lm-stopping.md): default and
tight agree in every cell of tables M and S).

### Tangential terms, the default fix list, view design

- Freeing `p1, p2` with the tilt multiplies σ(tilt) by 3.4 (90°, −0.15) to
  about 100 (20°, −0.02); thin prism ×2.2–20; both together is
  unidentified. They separate only on a wide field with strong distortion,
  a fisheye-like regime, not a Scheimpflug lens.
- **The price of holding them** (measured, table M): a real decentring is
  reported as tilt, `Δτx = −p1/k1`, `Δcy ≈ fy·Δτx`, invisible in the
  covariance. Freeing `p1, p2` removes the bias at 14× the σ. Neither
  measures a physical tilt on a decentred lens.
- **Policy: keep** the default (only `k1, k2` free under a tilt; `p1, p2`,
  `k3`, `s1..s4` held). `k3` free costs nothing on σ(tilt) (F6). When the
  quality report flags a tilt pair, its `ParameterConditioning` check names
  the cause with the tilt's σ inflation `1/√(1 − R²)`
  (`quality_tilt_conditioning.rs`); the book's Scheimpflug chapter carries
  the observability, the view design and the decentring bias for users.
- **View design** for σ(tilt) ≲ 0.1° at 0.2 px: at least ~2 % corner
  distortion on a 35–70° field (else hold the tilt at a known mount angle,
  or accept `corr(c, τ) ≈ 1`); corners out to the image corners (central
  coverage 2.4×, one-sided 3.7–7×); board tilt ±20–45° for the focal
  length; σ(tilt) ∝ 1/√views.

**Parameterizations** (F5, measured). Four coordinate choices: P0 raw
(current), P1 `c̃ = c − f·tan τ`, P2 the sensor-normal pinhole `K'`, P3 `K'`
with sensor-frame poses (the tilt's column is then the distortion signal
alone). σ(τx) is identical in all four (a marginal σ is invariant); what
moves is which coordinate carries the correlation, and that depends on the
regime: the camera block's condition is 281 / 246 / 243 / 243 at baseline,
21 000 / 935 / 232 / 232 with weak distortion, 545 / 568 / 543 / 543 on a
20° field. From the seeded route's linear init (16 starts per cell and seed
level) no parameterization reaches a minimum another misses, except P3's
four wrong-sign or local-minimum results on five views and P0's two valley
stops (now gone, above); P3 halves the iterations in the weak valley and
doubles them on a narrow field; P1 is never best. On private captures P0
and P1 both converge from every perturbed start, and P1 needs more
iterations and has the stronger `cy`/tilt correlation. **Decision: keep the
raw parameterization.** Tilt as the homography's entries `(h20, h21)` only
relabels. Exporting `K'` as "the well-determined intrinsics" is not
recommended: it is the better-determined set only with weak distortion.

## The seeded solve and its basin

**The cold start's traps.** Zhang's pinhole init ignores tilt and
underestimates the focal length on a tilted sensor, and the solve settles in
a wrong tilt/focal basin; and from `k1 = 0` the fixed-tilt sub-problem has a
spurious minimum near `k1 = 0` (the poses absorb the radial distortion; more
iterations do not escape it, a multi-start over `k1` does). Hence the
supported route is seeded (ADR 0011).

`step_init_with_seed` takes a coarse prior — `fx = fy =
focal_mm·1000/pixel_pitch_um`, the principal point at the image centre, the
mount tilt (`device_seed::scheimpflug_seed`) — and a seeded tilt makes
`step_optimize` trust that basin:

- **Phase A** sweeps the leading radial term (`k1`; `lambda` for
  `Division1`) over `{0, −0.20, −0.40}` with intrinsics and tilt fixed,
  each start preceded by a pose-only adaptation.
- **Phase B** refines the best start jointly under Huber, tilt within
  `seed ± 0.10 rad`, focal length within `[0.75, 1.5]×` the seed, principal
  point free. The first pose is not fixed (planar intrinsics has no pose
  gauge).
- Fixed parameters are `CameraFix` lists named in each model's own
  coefficients; a `None` slot takes `CameraModelSpec::default_fix`, which
  under a Scheimpflug sensor holds all but `k1, k2` (Division1's `lambda`).
- A held coefficient is neither swept nor freed in Phase A: a held leading
  term gives Phase A one start at its initial value, and held `k1`/`k2`
  stay out of A1's free set (measured: before this, a held `k1`, `k2` or
  `lambda` ended at Phase A's value, e.g. a `k2` held at 0.03 ended at
  0.072). The staged cold start likewise seeds only the free tilt
  components. Pinned by the `held_*` tests of
  `tests/scheimpflug_distortion_models.rs` and
  `staged_solve_keeps_a_held_tilt_component_at_its_initial_value`.
- Unseeded `step_init` remains, experimental, with a warning.

**A seeded `k1` is replaced by Phase A's best start, and that does not
matter** (measured, both backends; tilt 0.087 rad, 10 views, 0.1 px, true
`k1 ∈ {−0.30, −0.45, −0.60}`): a run seeded with a datasheet-seeded run's
result lands on that run's optimum within 5.4e-4 σ; the `−0.40` start
reaches even the `−0.60` basin. Pinned by
`dataset_runner::seed::tests::a_seeded_scheimpflug_k1_lands_on_the_optimum`
(release-only, `scripts/uncertainty_gates.py`). Synthetic guard:
`seeded_coarse_prior_converges_on_strong_tilt_distortion`
(`crates/vision-calibration/tests/scheimpflug_intrinsics.rs`, focal seed
about 9 % low).

**Real-data basin** (`calib-bench basin`,
`crates/vision-calibration-bench/src/basin.rs`; `cargo run --release -p
vision-calibration-bench --bin calib-bench --features "tier-b laser" --
basin`): each registered `scheimpflug_intrinsics` entry detected once, its
device-spec seed perturbed in focal length, tilt and principal point, the
seeded route re-run per cell against the entry's acceptance gate. On private
captures the basin comfortably contains a realistic spec error, and what
limits it is the focal length: the route fails when the seed is far enough
off to meet its bounds.

**Table B — synthetic convergence** (measured, both backends). Seeds
perturbed from the truth (each error uniform in [0.5, 1]× the bound, random
sign): good 5 %, 2°, 20 px; coarse 15 %, 5°, 50 px; poor 30 %, 10°, 100 px;
bad 50 %, 15°, 200 px; 16 starts per cell and level at 0.2 px. *Reached*:
every camera parameter within 0.5σ of a tight solve from the truth.
*Flagged*: the result shows the failure (no covariance, or RMS > 1.1× the
reference). Cells: baseline, weak −0.005, HFOV 20°, tilt (20°, 0), tilt
(10°, 10°) with −0.01, 5 views, and one with a strongly distorting lens.

| solve | good / coarse / poor | bad | failure modes, bad seeds | flagged |
|---|---|---|---|---|
| seeded route, tiny-solver and Factrs alike | 336 / 336 | 31 / 112 | on a bound 75, local minimum 4, valley 2 | 76 of 81 |
| direct joint solve from the route's linear init, unbounded (P0) | 334 / 336 (2 valley stops) | **112 / 112** | — | 0 of 2 |
| P1, P2 from the same init | 336 / 336 | 112 / 112 | — | — |
| P3 from the same init | 335 / 336 | 109 / 112 | wrong sign 2, local minimum 1 | 3 of 3 |

**The route's bounds set its basin**: past 30 % / 10° / 100 px the route
fails in two thirds of the starts on its bounds (`fx` within [0.75, 1.5]×,
principal point ±0.15·f), while the unbounded solve from the same init
reaches the minimum every time (9–46 iterations); private captures fail on
the same bounds. This is the evidence for CAL-TILT-BOUNDS. Frozen
Jacobi scaling is not the limit (the tilt columns' norms move ≤ 1.8×
between init and truth). **Table S** (default against tight stop, coarse
seed): baseline 8 / 10 iterations, 0.0006σ median move; the weak cell 20 /
28 and 0.66σ before the σ-unit rule. **The cold route** (8 draws per cell
and backend) reaches the minimum on the baseline and 5-view cells, 4/8 on
the weak lens, 0/8 on HFOV 20°, tilt 20°, (10°, 10°) weak and the cell
with the strongly distorting lens (a wrong principal-point basin).

### Rig cameras

The rig workflows calibrate each tilted camera from its own views first
(`planar_family::{bootstrap_camera, optimize_camera}`), and the rig bundle
adjustment refines intrinsics and tilt (`rig.refine_sensor`,
`handeye_optimize.refine_sensor`, the laser joint stage's default fix). The
rig solve is local, so the per-camera stage must land near the camera's own
minimum.

**Why the rig solve refines the tilt** (measured, Monte-Carlo, held tilt
against refined):

| scene | held: `fx` bias / scatter / stated σ | refined: `fx` bias / scatter / stated σ | refined: tilt scatter / σ |
|---|---|---|---|
| 4 cameras, `k1 ≈ −0.4`, −5°, 6 views ≤ 0.1 rad, 0.2 px (60 draws, `pipeline/tests/rig_tilted_recovery.rs`) | −17 to −26 / 27–32 / 3.4–3.6 px | ≤ 0.3 / 7.2–7.8 / 6.9–7.6 px | 0.048–0.053° / 0.049–0.050° |
| 2 cameras, `k1 ≈ −0.04`, 8 views ≤ 0.45 rad, 0.1 px (100 draws, facade `rig_extrinsics_scheimpflug.rs`) | `cx`: 0 / 1.5–2.6 / 0.10–0.14 px | `cx`: 0 / 1.5–2.6 / 1.5–2.3 px | 0.07–0.08° / 0.07–0.08° |

Held, the tilt's error goes into `fx` and the principal point and the
conditional covariance does not show it; refining fixes the bias and the σ
(consider parameters would fix only the σ). Gate
`rig_covariance_with_tilts_matches_monte_carlo` (400 draws per backend):
scatter / stated σ 0.94–1.02 for `fx, fy, cx, cy, tilt_x, tilt_y`. On a
private capture that pins the tilt / `cy` / `fx` valley weakly, refining
moves the cameras far along the valley for a slightly lower reprojection
error; neither solution is trustworthy there, the refined covariance is the
less overconfident.

Two rules make the per-camera stage land there:

- **The linear stage holds `p1, p2` at zero on a tilted camera**
  (`IntrinsicsInitConfig::distortion_fit_opts`): a fitted tangential term,
  frozen by the default fix list, moves the solution along the tilt /
  principal-point valley.
- **The camera's own solve frees every target pose**
  (`planar_family::camera_solve_opts`).

Evidence (solver benchmark `rig_extrinsics/scheimpflug/*/clean`, camera 1
tilted (0.06, −0.04) rad, `k1 = −0.04`, mount-tilt seed 0.6° off, 0.1 px):

| per-camera stage | principal point error | tilt error | objective | RMS |
|---|---:|---:|---:|---:|
| fitted `p1, p2` frozen, view 0 held | (−24.8, −8.7) px | (−0.52, +1.41)° | 22.41 | 0.298 px |
| `p1, p2` zero, view 0 held | (−31.1, −26.9) px | (−1.60, +2.08)° | 12.56 | 0.223 px |
| fitted `p1, p2` frozen, poses free | (+59.3, −10.9) px | (−0.76, −4.10)° | 4.980 | 0.141 px |
| `p1, p2` zero, poses free (= started at the truth) | (−1.8, −0.9) px | (−0.07, +0.13)° | 4.983 | 0.141 px |

With `p2 = −0.003` frozen the free solve reaches the noise floor in a basin
60 px and 4° off (noise-free objective 0.045 there; on 36 views 0.8 worse
than the truth and still a local minimum). At the minimum σ(cx) 2.4 px,
σ(tilt_x) 0.09°, ρ(cy, tilt_x) = +0.995. After the fix every clean scene
reaches the noise floor with principal point and tilt within 1.5σ; the
contaminated scenes (5 % outliers) stay 20–45 px and 2–3° off, because the
staged solve's last stage runs without the robust loss and is rejected on
the mean error.

**From scratch: the tilted recovery.** After a full auto-init, the rig
intrinsics stage of `rig_extrinsics` and `rig_handeye` solves each tilted
camera through `rig_family::tilted`: a wide multi-start over linear tilt
seeds and, for a Brown-Conrady camera still above 0.5 px, a re-solve from a
nominal seed of the well-fitted cameras. Seeded cameras skip it; it runs
before any robot coupling. Measured (`rig_extrinsics`, `k3, p1, p2` fixed,
Huber 1 px), recovery off → on:

| scene | mean reprojection | worst camera | runtime (release) |
|---|---:|---:|---:|
| synthetic 4 cameras (as above) | 0.340 → 0.264 px | 0.564 → 0.266 px | 0.7 → 1.5 s |
| synthetic 6 cameras, 12 views ≤ 0.35 rad, 0.1 px, 8 seeds; also with one camera at 1 px | unchanged (≤ 1e-4 px) | unchanged | +20 % / +140 % |

On the first synthetic scene the wrong basin is 290 px and 14° off, and the
recovery lands within 3.3 px and 0.3°. On private rigs the recovery lowers
the mean and the worst camera's reprojection error on every capture:
without it single cameras settle at a focal length and tilt, even a tilt
sign, that disagree with their neighbours of the same design; with it they
agree.

## Determination (ADR 0031)

Question: fit the plain camera, decide from the data whether the tilt is
determined, estimate it if so, otherwise use a prior if one is given,
otherwise fix it at zero — what decides, what each branch costs, and in
what frame is the result. `--parts determine,prior,rule` (35 minutes).

| fit | tilt | `p1, p2` | what it is |
|---|---|---|---|
| M0 | held at 0 | held | the default fix list with the tilt fixed |
| M0p | held at 0 | free | the plain Brown-Conrady camera |
| M1 | free | held | today's tilted fit |
| M2 | free | free | tilt told from decentring only by the `r⁴` remainder |

Fits from the truth to a 1e-14 relative decrease. Sweep: HFOV 20–90° ×
corner distortion −0.005 … −0.15 × tilt 0–20° × {20 views over the image, 8
views over its central half} × noise {0.2, 0.5} px, 4 draws (1600 draws).
**Downstream metrics**, each on noise-free held-out data and invariant to
the camera frame: held-out reprojection after a pose refit; a rig with a
second, exactly known camera (transfer and triangulation); hand-eye with
exact robot poses. *Floor*: M1's error under noise; *cost*: a fit's
noise-free error over the floor, worst of the four.

**A — the statistic** (measured): the larger semi-axis `s` of the tilt's
stated 2×2 covariance, **with the view-scatter scaling**. Under independent
noise the stated σ equals the Fisher σ (A1: stated / Fisher 0.99–1.02 at 20
views, 0.55–1.08 with 8 central views; it does not depend on the tilt), and
"determined iff `s ≤ θ`" errs only at the threshold (A2: 8 of 1456
non-borderline draws at θ = 0.5°; label: determined when the Fisher σ ≤
θ/1.25, undetermined when ≥ 1.25·θ):

| θ | labelled determined | false undetermined | labelled undetermined | false determined | borderline (decided determined) |
|---|---:|---:|---:|---:|---|
| 0.1° | 380 | 0 | 1096 | 0 | 124 (77) |
| 0.25° | 700 | 8 | 716 | 0 | 184 (92) |
| 0.5° | 944 | 4 | 512 | 4 | 144 (74) |
| 1° | 1168 | 6 | 304 | 8 | 128 (66) |

**A3**,
errors shared by a view's corners (0.2 px plus a per-view quadratic field of
0.3 px; 16 draws): the library scaled the covariance in 318 of 320 draws
(`k` 7.5–19); scaled, the stated σ is 0.71–1.57 of the Monte-Carlo σ,
unscaled 0.20–0.44. At θ = 0.25° the unscaled σ calls 64 of 160
undetermined draws determined, the scaled one none. **The statistic must be
the scaled σ.** Rejected: σ with `p` free (≤ 0.5° only for strongly
distorting lenses), the likelihood ratio alone (no power at a small tilt
while the fix still costs), the σ inflation `1/√(1 − R²)` (says why a σ is
large, not whether it is).

**B — what fixing the tilt costs** (20 views, 0.2 px; cost ×floor at tilt
2 / 5 / 10 / 20°, M0 / M0p; `U` undetermined at 0.5°):

| HFOV | distortion | σ(τ) M1 / M2 | 2° | 5° | 10° | 20° |
|---|---|---|---|---|---|---|
| 20 | −0.005 | 0.19° / 14° | 4.0 / 0.048 | 8.4 / 0.091 | 12 / 0.27 | 15 / 0.94 |
| 20 | −0.15 | 0.065° / 0.24° | 12 / 3.2 | 30 / 12 | 60 / 30 | 122 / 71 |
| 35 | −0.02 | 0.068° / 1.8° | 10 / 0.38 | 22 / 0.71 | 34 / 1.3 | 47 / 4.0 |
| 50 | −0.005 | 0.58° / 5.5° U | 1.3 / 0.15 | 3.1 / 0.31 | 5.7 / 0.46 | 9.0 / 1.0 |
| 50 | −0.05 | 0.031° / 0.43° | 26 / 2.0 | 56 / 4.0 | 87 / 6.4 | 120 / 15 |
| 70 | −0.005 | 0.84° / 3.7° U | 0.87 / 0.19 | 2.1 / 0.42 | 4.0 / 0.70 | 7.1 / 1.5 |
| 90 | −0.005 | 1.1° / 2.7° U | 0.60 / 0.24 | 1.5 / 0.56 | 2.8 / 1.0 | 5.0 / 1.8 |
| 90 | −0.02 | 0.26° / 0.62° | 2.9 / 1.1 | 7.5 / 3.1 | 14 / 5.0 | 24 / 8.5 |
| 90 | −0.15 | 0.0062° / 0.028° | 189 / 61 | 634 / 182 | 849 / 388 | 1137 / 567 |

Over every camera undetermined at θ = 0.5° (tilt 5–20°, 85 cells): **M0
(`p` held) median 2.0×, max 31×, 51 % above 2× — refuted; M0p (`p` free)
median 0.29×, max 12.8×, 6 % above 2× — the first-order equivalent**
(θ = 1°: 1.1× / 0.17×). M0p's costly cells are narrow fields with strong
distortion at 10–20° and 90°, −0.02 at 0.5 px. **B2**: to first order M0
costs `Δχ² ≈ (τ/σ(M1))²` and M0p `(τ/σ(M2))²` (**derived**); measured at 2°
the ratio is 0.79–1.22 (M0, all 20 cameras) and 0.7–1.3 (M0p, 15); at 20°
M0 saturates and M0p exceeds the prediction up to 12× in narrow fields,
where `tan τ` exceeds the field and the expansion fails. **B3**: the rig and
hand-eye solves absorb the frame rotation exactly; what reaches them is the
distortion misfit, so the four metrics move together (e.g. 50°, −0.005,
20°: M0 0.13 px held-out and 9.5σ in `k1`, M0p 0.016 px, 1.3σ).

**C — a prior** `τ ~ N(τ₀, σₚ²)` per axis, weighed against the corners at
the plain fit's pixel σ; 16 draws. **C0, the solve must reach the
posterior**: with `p` free and σₚ = 1° the raw coordinates stop 1° from the
posterior mean (cost 1798.72 against 1798.10); gauge-aligned coordinates
(`K'`, sensor-frame poses) reach it in 9–16 iterations; the library needs
those or the σ-unit stop. **C1** (`tilt_x` bias / stated posterior σ,
degrees / conflict count: draws with `|τ̂ − τ₀| / √(σ̂² + σₚ²) > 3`):

| camera | no prior: M1 / M2 | σₚ, offset | `p` held | `p` free |
|---|---|---|---|---|
| determined (50°, −0.05, 5°) | −0.005 ± 0.030 / −0.12 ± 0.43 | 0.25°, 0 | −0.005 / 0.030 / 0 | −0.023 / 0.22 / 0 |
| | | 0.25°, 1° | 0.009 / 0.030 / 16 | 0.73 / 0.22 / 2 |
| | | 0.25°, 3° | 0.039 / 0.030 / 16 | 2.3 / 0.22 / 16 |
| | | 1°, 3° | −0.003 / 0.030 / 7 | 0.39 / 0.39 / 6 |
| undetermined (70°, −0.005, 10°) | −0.08 ± 0.84 / −1.1 ± 2.8 | 0.25°, 0 | −0.001 / 0.24 / 0 | −0.005 / 0.25 / 0 |
| | | 0.25°, 1° | 0.92 / 0.24 / 2 | 0.99 / 0.25 / 0 |
| | | 0.25°, 3° | 2.7 / 0.24 / 9 | 3.0 / 0.25 / 1 |
| | | 1°, 1° | 0.39 / 0.64 / 0 | 0.85 / 0.97 / 0 |
| | | 1°, 3° | 1.2 / 0.64 / 5 | 2.8 / 0.98 / 1 |
| 8 central views (50°, −0.02, 10°) | 0.07 ± 0.44 / −0.1 ± 3.5 | 0.25°, 3° | 2.2 / 0.21 / 16 | 3.0 / 0.25 / 2 |
| decentred, determined (`p1` 5e-4) | **0.18** ± 0.030 / −0.12 ± 0.43 | 0.25°, 0 | **0.18** / 0.030 / 0 | **−0.024** / 0.22 / 0 |
| decentred, undetermined (`p1` 1e-4) | 0.75 ± 0.83 / −1.7 ± 2.9 | 1°, 0 | 0.46 / 0.64 / 0 | −0.099 / 0.96 / 0 |

Where the data leave the tilt undetermined the posterior σ is the prior's
(0.64 and 0.97 against the analytic 0.64 and 0.94 for σₚ = 1°). **Freeing
`p1, p2` under a prior** removes the decentring bias (0.18° → −0.024°) at
no downstream cost (median metric ratio 0.998–1.14); with `p` held a
determined lens ignores the prior. **A wrong prior** biases the tilt by
`offset·σ_data²/(σ_data² + σₚ²)` (measured 0.85° of 1°, predicted 0.89°) and
is detected only beyond about `3·√(σ_data² + σₚ²)`; with `p` free the
decentring absorbs it and predictions move ≤ 1.6×: **a wrong prior with `p`
free is a wrong frame, not a wrong camera.**

**D — the frame each branch reports** (rotation of the fitted frame from
the lens-axis / sensor-normal frame, degrees, noise-free):

| camera | tilt | M0 | M0p | M1, M2 |
|---|---|---|---|---|
| 50°, −0.05 | 5° | 7.7 / 2.7 | 5.1 / 0.12 | 0 / 5.0 |
| 50°, −0.05 | 20° | 25 / 5.3 | 21 / 0.52 | 0 / 20 |
| 35°, −0.02 | 20° | 23 / 3.1 | 20 / 0.22 | 0 / 20 |
| 50°, −0.005 | 20° | 21 / 0.51 | 20 / 0.052 | 0 / 20 |
| 90°, −0.005 | 20° | 20 / 0.19 | 20 / 0.049 | 0 / 20 |
| 90°, −0.15 | 20° | 29 / 9.3 | 18 / 2.7 | 0 / 20 |

Estimated or prior: the lens-axis
frame. Fixed with `p` free: the sensor-normal frame (within 0.01–0.05° on
weak lenses, 0.05–0.5° on moderate ones; pinned in the archived harness at
< 0.1°). Fixed with `p` held: neither (0.06–9° from the normal) — not a
reportable state. A rig with free extrinsics and a hand-eye with exact
robot poses absorb the difference, so branches may differ between a rig's
cameras as long as each record states its frame. To record (not
implemented): `tilt_source ∈ {estimated, estimated_imprecise, prior,
fixed_undetermined}`, `frame ∈ {lens_axis, sensor_normal}`, `s` and θ, the
likelihood ratio, σ with `p` free.

**F — the procedure.** F1, candidate rules over every draw (ratio: worst
metric of the picked fit over M1's):

| rule | tilt | ratio > 1.5 | 99th pct | max | estimated |
|---|---|---:|---:|---:|---:|
| always estimate (M1) | any | 0 | 1.00 | 1.00 | 100 % |
| always fix, `p` free (M0p) | 2° / 20° | 29 / 71 % | 62 / 359 | 166 / 915 | 0 |
| `s ≤ 0.5°` → M1, else M0 | 5° / 20° | 24 / 28 % | 8.9 / 26 | 13 / 47 | 63–65 % |
| `s ≤ 0.5°` → M1, else M0p | 5° / 20° | 5.3 / 13 % | 2.2 / 7.5 | 4.1 / 21 | 63–65 % |
| `s ≤ 0.25°`, else M0p, LR guard | 0–20° | ≤ 6.6 % | ≤ 2.4 | 4.9 | 49–70 % |
| **`s ≤ 0.5°`, else M0p, LR guard** | 0–20° | ≤ 5.3 % | ≤ 1.9 | 4.9 | 63–76 % |
| `s ≤ 1°`, else M0p, LR guard | 0–20° | ≤ 2.5 % | ≤ 1.7 | 2.6 | 75–84 % |
| σ(M2) ≤ 0.5° → M2, else M0p, LR guard | 0–20° | 7–14 % | 2.5–4.8 | 21 | 18–68 % |
| LR guard alone | 2° | 10 % | 5.1 | 21 | 26 % |

LR guard: `(cost(M0p) − cost(M2))·dof / cost(M2) > 9.21` (χ²₂ at 99 %)
keeps the tilted fit. With θ = 0.5° and the guard, 8 of 1600 draws exceed
2× (max 4.9×), seven of them with 8 central views, where the training data
cannot show what the full image does; a prior or views reaching the corners
is the remedy. θ is the precision asked of the lens-axis frame; 0.5° is
proposed.

F2, end to end (step 1 the plain camera through the pipeline's cold route;
step 2 the tilted fit seeded by the decentring identity, unbounded, tight
stop; θ = 0.5° with the guard; 8 draws per cell; E estimated / I estimated
imprecise / Z fixed with `p` free):

| cell | E / I / Z | seed reached | `s` | ratio median / max | reported `tilt_x` error |
|---|---|---|---|---|---|
| 20 views, 35°, −0.005, tilt 0 / 5 / 20° | 7/0/1, 7/0/1, 8/0/0 | 8/8 each | 0.38–0.47° | 1.00 / 1.29 | ≤ 0.09° |
| 20 views, 50°, −0.005, tilt 0 / 5 / 20° | 0/0/8, 0/1/7, 0/4/4 | 8/8 | 0.56–0.66° | 1.03–1.40 / 2.19 | Z: −τ |
| 20 views, 90°, −0.005, tilt 0 / 5 / 20° | 0/0/8, 0/2/6, 0/8/0 | 8/8 | 1.2° | 1.00–1.18 / 1.65 | I at 20°: −0.50° |
| 20 views, −0.02, −0.15 (all fields, tilts) | all E | 8/8 | 0.006–0.27° | 1.00 / 1.00 | ≤ 0.17° |
| 8 central, 90°, −0.02, tilt 20° | 0/6/2 | 8/8 | 1.2° | 1.00 / 2.68 | −1.5° |
| 8 central, −0.005 (35°, 50°, 90°; each tilt) | 6–8 Z of 8, rest I | 8/8 | 1.4–5.7° | 0.89–1.11 / 1.64 | Z: −τ |
| 8 central, −0.02, 50° and 90°, tilt 0 / 5° | 7–8 Z of 8 | 8/8 | 0.55–1.3° | 1.00–1.28 / 1.98 | Z: −τ |
| 8 central, 50°, −0.02, tilt 20° | 6/1/1 | 8/8 | 0.48° | 1.00 / 1.00 | −0.09° |
| decentred, untilted, 50°, −0.05, `p1` 5e-4 | 8/0/0 | 8/8 | 0.032° | 1.00 / 1.00 | **0.19°** |
| decentred, untilted, 70°, −0.005, `p1` 1e-4 | 0/0/8 | 8/8 | 0.93° | 1.07 / 1.09 | 0 (exact) |

A cell with a strongly distorting lens, with 32 draws at full and at central
coverage, is estimated in every draw.

**The decentring seed reaches the reference minimum in 512 of 512 draws**,
tilts to 20° and fisheye-like distortion included: the plain fit carries the
tilt in `p1, p2` to first order, so it is a cold-start seed with no tilt
sweep. The cold plain route fails at 35°, −0.15 in every draw (15 % corner
distortion defeats Zhang's undistorted homographies), so step 1 then needs
an intrinsics seed. A decentred, untilted lens is reported as tilted by
`−p1/k1` = 0.19° (6σ) when the distortion determines it; only σ(M2) or a
prior with `p` free separates the two.

### The systematics safeguard

A small σ does not protect against a systematic: an unmodelled
displacement biases the tilt by about the same number of σ in every regime
(next section). Safeguards that need no metric datum, in order of cost
(recommendations):

1. **A systematic-sensitivity term** `σ_sys`: refit the camera with a
   nuisance displacement law and take the tilt's shift — the depth law
   (`z̄/z − 1` × monomials of degree 1–4, any detector) and, when the
   detector reports blur, the `|g|` law (× degree 0–3). On private captures
   `σ_sys` exceeds the stated σ on some cameras, its sign agreeing with the
   focus gap. "Determined" then needs `√(σ² + σ_sys²)` below θ. A
   signed-defocus law cannot serve (it makes the tilt unidentified).
2. **A residual-systematics statistic**: the held-out gain of the nuisance
   law, which is large on private captures; where significant, the stated σ
   is a lower bound.
3. **The focus-direction check** (when the detector reports blur): the
   azimuth of the plane of sharp focus against the tilt's
   ([tilt-from-focus.md](tilt-from-focus.md)); on private captures it flags
   differences far above their σ.
4. **Export** the tilt with its stated σ, `σ_sys` and its law, the
   statistic, the focus-direction difference, and a status with a third
   value, "determined, systematics dominate". The view-jackknife scale `k`
   already catches a part on displaced synthetic data.

## The tilt bias

On private ring-grid captures the routed tilt and the focus-derived tilt
disagree by more than their σ, and the differences anti-correlate across the
cameras of a rig ([tilt-from-focus.md](tilt-from-focus.md)). Tested here:
does the routed tilt absorb the defocus/depth-coupled displacement of the
residual (below)? `--parts tiltbias` (real), `--parts tiltsweep`
(synthetic).

**Mechanism** (**derived**). A camera parameter's pixel direction depends
only on the image position, a pose's also on depth, so the route takes the
image-fixed part of an unmodelled displacement, and the tilt — determined
only by the small distortion-tilt interplay — moves most in units of its σ.
A law for the displacement fixes its image-fixed part from its
depth-varying part; the captures cannot test that part, so the size of the
correction depends on the law.

**The fit.** The route's camera, every pose and a law's coefficients by
Gauss-Newton with step halving to convergence (each iterate re-linearized,
Huber 1 px). A law is a per-point covariate times complex monomials of the
image position: `g = κ·(1/z − π·(x, y, 1))`, the signed defocus about the
fitted plane of sharp focus; `|g|`; the geometric blur; depth `z̄/z − 1`;
the depth-varying parts of `g`, `|g|`. **Covariates are held per point**:
re-evaluating them at each iterate couples them to the poses (`a·κ/z`
follows a translation exactly) and the fit exploits it (training below the
floor, held-out worse). Refitting the covariates at the solution moves the
camera by well under one σ. Checks: the plain model re-converged equals the
library route; held-out reproduces the field harness.

**Real data** (private captures, not published).

- A law in the signed defocus `g` is **not identified**: its image-fixed
  part `−κ·π·(x, y, 1)` reproduces the tilt's distortion signature. Free,
  the tilt and the focal length walk away, training falls below the floor
  and held-out fails.
- Laws in `|g|`, in the geometric blur, in depth and in the depth-varying
  parts alone are identified and lower the held-out error; geometric blur
  with depth is the best.
- Under these laws the refitted tilts move toward the focus tilt about the
  tilt's own axis, the tilts of one rig's cameras agree better with each
  other, and the gap shrinks without closing. The gap about the other axis
  (the direction) stays.
- Holding both tilt axes at the focus value (the rest refitted from the
  gauge-transported route, test
  `transport_is_a_gauge_without_distortion`) costs held-out error under the
  plain route and more under the laws: the laws sharpen the distortion tilt.

**Verdict: partly supported, not the explanation.** The coupling biases the
routed tilt towards the focus tilt, but accounts for only a part of the
disagreement about the tilt's axis and none of the disagreement in
direction; with a signed-defocus law the size is not even bounded.

**Synthetic bias map.** A displacement of the `(|g| − med) × deg 0–3` form
was added to noise-free views of a tilted camera behind a thin lens, over
tilt size and direction, distortion, field, depth range and view count; the
bias by one Gauss-Newton step agrees with the iterated fit to 1 % and with a
Monte-Carlo through the seeded route on both backends.

- The bias of this form is along the tilt's own axis and grows with the tilt
  (the blur pattern's image-fixed average is mirror-symmetric about the tilt
  plane, as the tilt's signature is); a random law biases both axes at any
  tilt.
- In noise σ the bias is about the same in every regime, and it is many σ
  when the displacement is as large as the noise; in degrees it scales with
  σ(tilt), so weak distortion is worst. More views do not help; a wide depth
  range does.
- Controls of the same visible size: a random image-fixed field biases 5–14σ
  (median), the depth-varying parts only 2–6σ. The joint fit with the law
  removes the bias (≤ 0.5σ), and data without a displacement show none
  (≤ 0.4σ).
- The library's stated σ grows on displaced data (the view-jackknife scale
  `k` responds) but leaves 2–3 stated σ of bias.

Rule of thumb (hypothesis beyond the sweep): `|bias|/σ ≈ ρ·(δ/σ_n)·√(2N)`,
`δ` the visible systematic RMS, `σ_n` the noise, `N` the points, `ρ` the
overlap with the tilt's signature (0.05–0.2 in the sweep).

## The residual model and the field's origin

**Data.** Private captures of tilted cameras with two target patterns, a
coded ring grid (photometric centres with a per-marker blur) and a
PuzzleBoard; not published, so this section gives its conclusions in words
and numbers for synthetic data only. Yardstick: the calibration-free
smooth-fit floor of `calib-bench diagnose floor` (a quartic in board
coordinates per view). Held-out: 4 folds by view, the camera refitted on
three, the fourth fold's poses fitted with the camera held; variants written
as `optim::problem` user residuals reproduce the library route exactly.

### Model variants (`--parts lib,gen`)

Compared with the route (`k1 k2` and the tilt), held out and by the spread
of the camera parameters between folds and between cameras:

- `k3`, `p1 p2`, all of `k3 p1 p2`, rational and thin-prism terms, `p s`
  with the tilt held, a distortion centre of its own, the tilt before the
  distortion, a field-dependent tilt, a sensor height over the foot of the
  normal or a free centre, a depth-dependent `k1`, an elliptic radial metric
  and a radial sensor bowl;
- a polynomial image field of degree 2–4 at the projection, and a bicubic
  spline, free or orthogonal to the camera's parameters.

**No parametric term carries the camera-fixed part**: every physical
candidate gains little, or gains by trading with the tilt and principal
point, which then differ strongly between folds and between cameras of one
design. Depth-dependent distortion is real and small. An out-of-plane board
shape lowers the training error, but its coefficients disagree between
cameras that see one board: it absorbs camera error. Polynomial fields put
single held-out points far off: an unbounded basis extrapolates. The
orthogonal spline has the lowest held-out error and leaves the camera
stable. **Not the solver**: a much tighter solve from the route changes
nothing. **The parameters are stable**: with the route's model the
delete-one-fold jackknife is of the size of the stated σ, with the thin-prism
model it is far above it.

**Blur dependence** (train on one half of each camera's markers, score the
other). A field learned on sharper-than-typical markers does not carry to
blurrier ones at the same image positions: those carry an extra displacement
that is not a function of image position alone. With random halves the field
carries over. Simple regressions on blur, its gradient and depth explain
almost none of it.

### The observation-evaluated field (an artefact)

A field evaluated at the *observed* pixel, `r = u_obs − P(θ, X) −
F(u_obs)`, is not a camera model: with `u_obs = u + n`,
`r ≈ [u − P − F(u)] − (I − ∂F/∂u)·n`, so a field whose Jacobian is near
`I` shrinks the noise. A large negative `k1` compresses the image and the
field expands it back (`3|k1|r² ≈ 1`): the optimum has a `k1` many times
the lens's own. Held-out views do not catch it (their pose-only fit
evaluates the field at their observations too). Synthetic plain-model data,
20 views, two seeds (measured):

| model | held-out RMS | camera |
|---|---:|---|
| plain | 0.0988 / 0.0980 | at the truth |
| field 2–4 at the projection | 0.0989 / 0.0981 | at the truth |
| field 2–4 at the observation | **0.0881 / 0.0893** | `k1` ten times the truth, half the tilt |

On private captures the observation form likewise reported a held-out error
below the smooth-fit floor, and most of its gain vanishes at the projection.
With the camera held both forms agree, which locates the effect in the `k1`
runaway. Every image-field result in these notes is at the projection.

### A designed field

A bicubic B-spline over the image, at the projection, orthogonal to the
camera's parameters, weakly smoothed (ADR 0030):

- **Spanning the camera.** A cubic spline reproduces every polynomial of
  degree ≤ 3, so a free spline contains `fx, fy, cx, cy` and the tilt's
  keystone. Holding it to `Σ J_jᵀ B(u)·c = 0` for the eight camera
  parameters and a common rotation leaves the camera where the route has it.
- **No common translation in the constraint**: a translation moves a point
  by its inverse depth, which a field cannot copy; constraining it raises
  the held-out error.
- **Camera held or orthogonal: equal held-out**, but off the points the held
  form carries camera-like terms into uncovered border cells. Orthogonality
  over the covered image or over the points gives the same held-out error;
  the covered-image form has the smaller fold scatter.
- **Bounded** (argument clamped to the image); **weak smoothing** (the gain
  grows as the penalty weakens and then stays flat). The term needs a
  selection rule, not a tuned default.

On one of the private rigs the field raises the fold scatter of `fx` and
`tilt_x` well beyond σ (user-residual solves without the view-scatter
scaling).

**Monte-Carlo** (truth: a tilted camera plus a 0.15 px orthogonal 6×5
spline; 40 draws, TinySolver; MC sd / stated σ): with the smoothing as a
penalty the control points are honest (0.89–1.03; 0.16–0.19 if the
smoothing is counted as known information), `k1, k2` 0.95–0.97, tilt
0.88–0.97; the orthogonality constraint as a stated residual at 1e-4 px
leaks into `cx, cy` (0.34–0.37; 1e-6 matches the plain model but a solve
from the route then accepts no step) — a hard constraint (a subspace
manifold) has neither problem. Scored on held-out views (noise alone
0.099): plain data 0.0988 route / 0.0993 spline (the spline costs 0.5–0.9 %,
what a selection rule must reject); plus a 0.15 px orthogonal spline 0.1704
/ 0.0993; plus a quartic outside the spline's span 0.1041 / 0.0993.

**What it looks like** (`--parts mimic`, private captures): cubic and
quartic, not radial, and alike across the cameras of one design. The
parametric candidates that preserve the tilt leave most of it. A field from
one camera held on another helps some pairs and hurts others.

### Is the field a camera property? (`--parts field`)

Linearized about the route (one Gauss-Newton step, poses eliminated per
view; reproduces the nonlinear held-out error), always at the projection,
covariates from geometry or the detector, never the residual. `φ`: complex
monomials `z^p z̄^q` to degree 6 with the camera's directions removed. Each
term is fitted alone and next to `φ`: the held-out gain, and the share of the
image field's energy that moves when the term is added. The terms: the
measured blur, the geometric blur (blur² modelled from image position and
inverse depth), depth `z̄/z − 1`, board-frame polynomials and per-point
offsets shared by the cameras, board orientation, pixel phase, the
circle-centre perspective bias and the local scale. On plain synthetic data
no term lowers the held-out variance (+0.0 … +1.2 %).

On private captures (not published):

- **Most of the "camera-fixed" field is coupled to defocus and depth.** A
  field following the geometric blur predicts held-out views better than the
  image-fixed field; with depth and an image field on top it reaches the
  smooth-fit floor. The detector's per-marker blur noise is not the carrier.
  The depth part is not radial (not the pupil walk of a symmetric lens).
  Within a small image cell the depth varies widely and the blur is V-shaped
  in depth, so defocus and depth are separable; they add.
- **The target is not the source.** Board-frame terms shared by the cameras,
  which see the target at different rolls, move little of the image field;
  the per-point offsets are a separate additive term
  ([display-targets.md](display-targets.md)). Orientation, pixel phase and
  the perspective bias explain nothing.
- **Same unit across captures**: the fields of one camera in two captures
  correlate more than those of different cameras.
- **Compact per rig**: a few principal fields with per-camera coefficients
  hold most of the gain, but the coefficients scatter beyond their σ between
  folds. Most of each field's energy is mirror-symmetric about the tilt
  plane.

**Lens terms of decentred optics** (**derived**): surfaces decentred by
`σ_j` produce `w^p w̄^q σ^a σ̄^b` with `p − q + a − b = 1`; beyond the
library's model a decentred group adds skew, `NAT B5` (`B̄w³ + 3Bww̄²`) and
`NAT A5` at plausible order, while `w̄²`, `w̄³` need third- and fourth-order
decentring. On private captures the skew and `NAT B5` alone gain almost
nothing, `NAT A5` little (not identifiable under a tilt), and `w̄² + w̄³`
the most (identifiable, recovered within σ on synthetic data). Next to the
defocus and depth terms `w̄² + w̄³` add little and `Im w̄²` changes sign:
largely a projection of the coupling. Their phases are what the mirror
symmetry of a tilt about `x` allows, which the defocus pattern shares.

**Verdict** (ADR 0030 on hold). Most of the field is a coupling between
defocus/depth and the measured position, so its image-fixed average belongs
to the camera *and* the capture's depth distribution (and possibly the
detector); a camera slot fitted on one capture would carry a
capture-specific error into the next. What stays image-fixed after the
coupling is small and not the same between captures. No default change is
supported: the fix list, the stopping rule and the parameterization are each
measured above and none is the limit. The blur-dependent rest belongs to the
detector or to a depth effect.

## Open questions

**Pack and solve.**
- The synthetic-GT matrix test of this pack.
- **A tilt seed without an intrinsics seed** (CAL-TILT-SEED-INIT):
  `planar_family::bootstrap_camera` fits the intrinsics at the seeded tilt
  only from the candidates the linear init builds around it (the seed with
  the untilted Zhang `K`, and the homography-decomposition fits whose tilt
  drifts before the seed replaces it); when those fit badly the start is
  degenerate where the full sweep found the basin: one Monte-Carlo draw in
  20 at `k1 = −0.30` and 0.087 rad, and a private camera that ends on the
  tilt bound (measured).
- **The runaway guard** (design for CAL-TILT-BOUNDS, not measured): solve
  the joint stage unbounded and fall back to the bounded solve only on a
  runaway (focal length outside [0.3, 3]× the seed, tilt beyond 45°,
  principal point outside the image), or widen the window to that; the
  `k1` trap must still be avoided. Gate: table B's bad seeds and the
  real-data `basin`.
- Not swept: `k2`-dominated lenses, rational and division models under a
  tilt, robust losses, lenses with true decentring and a true tilt beyond
  the one `p1` cell. The 90° `p`-free cell's stated σ is 25–40 % above the
  scatter (hypothesis: linearization over a wide field).

**Determination.**
- **Real data** (the gate of ADR 0031): the procedure's branch per camera
  and its held-out error against `Estimate` on the private Scheimpflug
  rigs; the decentring seed against the seeded route there.
- **Rig re-decision** (hypothesis): the joint stage adds no tilt
  information beyond each camera's distortion (the extrinsic rotation
  absorbs it), so deciding per camera suffices.
- **θ per axis**: the rule uses the worse direction; a tilt determined on
  one axis only would fix both. The scaled σ's 0.71–1.57 ratio is measured
  only on the quadratic per-view error model.

**Bias and residual.**
- **The image-fixed part of the defocus coupling** decides the size of the
  tilt correction and is not testable on these captures; the same poses at
  two apertures (a defocus-coupled term scales with the blur, a chief-ray
  term does not) measure it directly (CAM-FIELD-ORIGIN). Then the same
  rendered markers blurred with the measured, not Gaussian, PSF through the
  detector, for the detector's share.
- **The τy (direction) disagreement** with the focus tilt is untouched by
  every law: a lens rotated 180° in its mount, the datasheet `m_p`
  ([tilt-from-focus.md](tilt-from-focus.md)).
- **Signed defocus** is, at a fixed image position, affine in inverse depth,
  so next to an image field it is the depth term; views through focus at one
  position cannot separate a vignetting centroid shift from a pupil term,
  two focus settings or apertures can. A signed law would bias the tilt
  more; not mapped.
- **The display**: a printed board removes a display's offsets and
  aliasing; the board-frame terms clear only its static part.
- **A different lens type** tests whether `w̄²`, `w̄³` follow the lens
  design or the tilt geometry; views that put one image region at different
  depths, over the whole image, test a depth-dependent or non-central origin
  and remove the border extrapolation.
- **The camera's σ with a field on real views**: on a private rig the field
  raises the fold scatter of `fx`, `tilt_x`; whether ADR 0026's view-scatter
  scaling covers it is for an implementation to measure.

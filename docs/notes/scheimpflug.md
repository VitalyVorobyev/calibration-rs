# Scheimpflug intrinsics — proof pack

Family: single-camera intrinsics from planar-target views on a tilted
sensor (`ScheimpflugIntrinsicsProblem`), and the tilted cameras of the rig
and hand-eye workflows. Init in `vision-calibration-linear::scheimpflug_init`,
refinement in `vision-calibration-optim::problems::scheimpflug_intrinsics`,
staging in `vision-calibration-pipeline::scheimpflug_intrinsics::steps`, the
rig cameras in `pipeline::planar_family` and `pipeline::rig_family::tilted`.
Design: ADR 0011 (seeded solve), ADR 0031 (tilt determination, proposed),
ADR 0030 (residual field, on hold). Dev-facing; private datasets by
registry id, aggregate numbers only. What a displayed or ring-grid target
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
  crates/vision-calibration-bench/registry/private.json --out <dir> --parts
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
when `c` is; hence 0.995 in one cell and 0.005–0.115 with 16 good views on
a 35° lens.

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
doubles them on a narrow field; P1 is never best. On the real ring-grid
cameras (96 starts with one tilt perturbed by up to ±8.6°) P0 and P1 both
converge every time, P1 in 2–4× the iterations and with `corr(cy, tilt_x)`
−0.90 … −0.93 against P0's 0.005–0.115. **Decision: keep the raw
parameterization.** Tilt as the homography's entries `(h20, h21)` only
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
basin`, about 1.5 minutes): each registered `scheimpflug_intrinsics` entry
detected once, its device-spec seed perturbed along three axes, the seeded
route re-run per cell against the entry's acceptance gate. Cameras passing,
of 6 (both captures since superseded for metric results; these are pixel
gates):

| cell | `scheimpflug_rig_ref` | `scheimpflug_rig_ringgrid` |
|---|---:|---:|
| unperturbed; focal ×0.85 … ×1.30 | 6 | 6 |
| focal ×0.70 / ×1.50 | 4 / 1 | 5 / 3 |
| focal ×0.50 / ×2.00 | 0 / 0 | 0 / 0 |
| every tilt offset (to ±4°), every principal-point offset (to ±100 px) | 6 | 6 |

The all-pass basin is ×[0.85, 1.30] in focal length and at least ±4° in
tilt, two to three times a realistic spec error (±5 %, ±2°).

**Table B — synthetic convergence** (measured, both backends). Seeds
perturbed from the truth (each error uniform in [0.5, 1]× the bound, random
sign): good 5 %, 2°, 20 px; coarse 15 %, 5°, 50 px; poor 30 %, 10°, 100 px;
bad 50 %, 15°, 200 px; 16 starts per cell and level at 0.2 px. *Reached*:
every camera parameter within 0.5σ of a tight solve from the truth.
*Flagged*: the result shows the failure (no covariance, or RMS > 1.1× the
reference). Cells: baseline, weak −0.005, HFOV 20°, tilt (20°, 0), tilt
(10°, 10°) with −0.01, 5 views, real-rig-like.

| solve | good / coarse / poor | bad | failure modes, bad seeds | flagged |
|---|---|---|---|---|
| seeded route, tiny-solver and Factrs alike | 336 / 336 | 31 / 112 | on a bound 75, local minimum 4, valley 2 | 76 of 81 |
| direct joint solve from the route's linear init, unbounded (P0) | 334 / 336 (2 valley stops) | **112 / 112** | — | 0 of 2 |
| P1, P2 from the same init | 336 / 336 | 112 / 112 | — | — |
| P3 from the same init | 335 / 336 | 109 / 112 | wrong sign 2, local minimum 1 | 3 of 3 |

**The route's bounds set its basin**: past 30 % / 10° / 100 px the route
fails in two thirds of the starts on its bounds (`fx` within [0.75, 1.5]×,
principal point ±0.15·f), while the unbounded solve from the same init
reaches the minimum every time (9–46 iterations); this matches the real
focal ×0.5 / ×2 failures and is the evidence for CAL-TILT-BOUNDS. Frozen
Jacobi scaling is not the limit (the tilt columns' norms move ≤ 1.8×
between init and truth). **Table S** (default against tight stop, coarse
seed): baseline 8 / 10 iterations, 0.0006σ median move; the weak cell 20 /
28 and 0.66σ before the σ-unit rule. **The cold route** (8 draws per cell
and backend) reaches the minimum on the baseline and 5-view cells, 4/8 on
the weak lens, 0/8 on HFOV 20°, tilt 20°, (10°, 10°) weak and real-rig-like
(a tilt of 4–6.5° in a wrong principal-point basin, `cy` 150–500 px off).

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
scatter / stated σ 0.94–1.02 for `fx, fy, cx, cy, tilt_x, tilt_y`. On
`scheimpflug_rig` (ChArUco, from scratch), which pins the tilt / `cy` / `fx`
valley weakly, refining moves the cameras up to about 25° of tilt and 25 %
of `fx` for an 8 % lower mean reprojection error; neither solution is
trustworthy there, the refined covariance is the less overconfident.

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
| `scheimpflug_rig_ref` (6 cameras) | 0.632 → 0.304 px | 2.55 → 0.35 px | 3.3 → 3.5 s |
| `scheimpflug_rig` (6, ChArUco) | 1.025 → 0.837 px | 1.20 → 0.94 px | 2.4 → 13.9 s |
| `scheimpflug_rig_ringgrid` (6) | 0.928 → 0.592 px | 1.38 → 0.81 px | 1.7 → 6.5 s |
| synthetic 4 cameras (as above) | 0.340 → 0.264 px | 0.564 → 0.266 px | 0.7 → 1.5 s |
| synthetic 6 cameras, 12 views ≤ 0.35 rad, 0.1 px, 8 seeds; also with one camera at 1 px | unchanged (≤ 1e-4 px) | unchanged | +20 % / +140 % |

Without it one `scheimpflug_rig_ref` camera ends at fx 1061 px and tilt_x
−3.4° against its neighbours' 1143–1159 px and −5.0 … −5.3° (with it 1152
px, −5.2°); on `scheimpflug_rig` five cameras settle at tilts of either sign
without it, all at +13.1 … +14.8° with it; on the synthetic scene the wrong
basin is 290 px and 14° off and the recovery lands within 3.3 px and 0.3°.
`rig_handeye`'s final means are 0.302, 0.792 and 0.571 px on the three real
rigs.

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
stop; θ = 0.5° with the guard; 8 draws per cell, 32 for the real-rig-like
ones; E estimated / I estimated imprecise / Z fixed with `p` free):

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
| real-rig-like (720×540, 35°, −0.07, (−5°, 0.3°), 22 views) | 32/0/0 | 32/32 | 0.034° | 1.00 / 1.00 | −0.008° |
| real-rig-like, 8 central views | 32/0/0 | 32/32 | 0.14° | 1.00 / 1.00 | −0.032° |

**The decentring seed reaches the reference minimum in 512 of 512 draws**,
tilts to 20° and fisheye-like distortion included: the plain fit carries
the tilt in `p1, p2` to first order, so it is a cold-start seed with no tilt
sweep. The cold plain route fails at 35°, −0.15 in every draw (15 % corner distortion
defeats Zhang's undistorted homographies), so step 1 then needs an
intrinsics seed. A decentred, untilted lens is reported as tilted by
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
   detector reports blur, the `|g|` law (× degree 0–3). On the six
   ring-grid cameras `σ_sys` would be 0.001–0.008 rad against a stated
   0.0012–0.0018, its sign agreeing with the focus gap. "Determined" then
   needs `√(σ² + σ_sys²)` below θ. A signed-defocus law cannot serve (it
   makes the tilt unidentified).
2. **A residual-systematics statistic**: the held-out gain of the nuisance
   law (25–67 % of the variance there); where significant, the stated σ is
   a lower bound.
3. **The focus-direction check** (when the detector reports blur): the
   azimuth of the plane of sharp focus against the tilt's
   ([tilt-from-focus.md](tilt-from-focus.md)); it flags all six ring-grid
   cameras (2–14°, 3.5–36 jackknife σ).
4. **Export** the tilt with its stated σ, `σ_sys` and its law, the
   statistic, the focus-direction difference, and a status with a third
   value, "determined, systematics dominate". The view-jackknife scale `k`
   already catches about 4× on displaced synthetic data.

## The tilt bias

On the six ring-grid cameras the routed tilt and the focus-derived tilt
disagree by about ±0.5° per camera and anti-correlate across cameras (−0.84)
([tilt-from-focus.md](tilt-from-focus.md)). Tested here: does the routed
tilt absorb the defocus/depth-coupled displacement of the residual (below)?
`--parts tiltbias` (real), `--parts tiltsweep` (synthetic), about 4 and 1
minutes.

**Mechanism** (**derived**). A camera parameter's pixel direction depends
only on the image position, a pose's also on depth, so the route takes the
image-fixed part of an unmodelled displacement, and the tilt — determined
only by the small distortion-tilt interplay — moves most in units of its σ.
A law for the displacement fixes its image-fixed part from its
depth-varying part; this capture cannot test that part, so the size of the
correction depends on the law.

**The fit.** The route's camera, every pose and a law's coefficients by
Gauss-Newton with step halving to convergence (each iterate re-linearized,
Huber 1 px). A law is a per-point covariate times complex monomials of the
image position: `g = κ·(1/z − π·(x, y, 1))`, the signed defocus about the
fitted plane of sharp focus; `|g|`; the geometric blur; depth `z̄/z − 1`;
the depth-varying parts of `g`, `|g|`. **Covariates are held per point**:
re-evaluating them at each iterate couples them to the poses (`a·κ/z`
follows a translation exactly) and the fit exploits it (training below the
floor, held-out 2–5× worse, measured). Refitting the covariates at the
solution moves the camera ≤ 0.31σ. Checks: the plain model re-converged
equals the library route to ≤ 0.01σ; held-out reproduces the field harness
(0.0824 against 0.0833 px).

**Real data** (measured; held-out pooled px, route 0.1426):

| law | held-out | Δ var | σ(τx) with / without the law, ×stated |
|---|---:|---:|---|
| `g × deg 0–3`; `g + |g| × deg 0–3`; `g × deg 0–1 + |g| × deg 0–3` | 0.360 / 0.481 / 0.289 | +311 … +1036 % | 11–18 (12–30 at the route): **not identified** |
| `(|g| − med) × deg 0–3` | 0.0993 | −52 % | 0.54–0.86 |
| `|g| × deg 0–3` | 0.0914 | −59 % | 0.69–0.97 |
| geometric blur 0–3 + depth 1–4 | **0.0824** | −67 % | 0.52–0.71 |
| depth × deg 1–4 | 0.1237 | −25 % | 0.80–0.97 |
| `g, |g|` depth-varying only × deg 0–3 | 0.1051 | −46 % | 0.69–0.81 |

A signed-defocus law's image-fixed part `−κ·π·(x, y, 1)` reproduces the
tilt's distortion signature: free, the tilt walks by +0.09 … +0.22 rad, `fx`
drops 30–67 px, training falls below the floor and held-out fails.

Under the best law (geometric blur + depth) `k1` moves +0.011 … +0.026 on
every camera (3–12 jackknife σ), `cy` −1 … −5 px on five, τx by up to
+0.0083 rad (cam0, 4.6 stated σ). Δτx (rad) by law against the focus −
route gap (at the common `pitch/m_p` that matches the two routes on
average):

| camera | focus − route | `|g| − med` | `|g|` | geo + depth | depth | depth-varying only |
|---|---:|---:|---:|---:|---:|---:|
| cam0 | +0.0132 | +0.0085 | +0.0059 | +0.0083 | +0.0047 | +0.0073 |
| cam1 | −0.0061 | +0.0002 | −0.0019 | +0.0014 | +0.0030 | +0.0034 |
| cam2 | −0.0070 | −0.0004 | −0.0032 | +0.0012 | +0.0018 | +0.0044 |
| cam3 | +0.0086 | +0.0036 | +0.0018 | +0.0040 | +0.0035 | +0.0069 |
| cam4 | −0.0095 | −0.0013 | −0.0083 | −0.0010 | +0.0006 | +0.0038 |
| cam5 | −0.0046 | −0.0009 | −0.0051 | −0.0004 | −0.0009 | +0.0018 |
| slope on the gap, corr | | +0.36, +0.95 | +0.51, +0.93 | +0.31, +0.93 | +0.13, +0.74 | +0.13, +0.85 |

With the refitted tilts the routed tilts' spread across the six falls from
0.0060 to 0.0017–0.0044 rad and the implied `pitch/m_p` spread from 11 % to
6–9 %; the τx gap stays 0.0045–0.0072 rad RMS (χ² 120–245 on 5 dof), the τy
(direction) gap 0.0107–0.0112 untouched, the anti-correlation −0.65 …
−0.92. **Reverse**: both tilt axes held at the focus value (rest refitted
from the gauge-transported route, test
`transport_is_a_gauge_without_distortion`) costs +42 % held-out variance
under the plain route and +61 … +84 % under the laws: the laws sharpen the
distortion tilt. **Verdict (measured): partly supported, not the
explanation** — the coupling biases the routed tilt towards the focus tilt
on every camera by up to 0.5°, accounting for 13–51 % of the τx
disagreement and none of the τy one; with a signed-defocus law the size is
not even bounded.

**Synthetic bias map** (measured). The library's camera with a thin lens of
the same tilt for the focus plane (F = 6 mm, f/1.22), 720×540, 8 × 7 board,
20 views ±0.45 rad; displacement the `(|g| − med) × deg 0–3` law with the
rig-mean coefficients, scaled so the plain route leaves 0.10 px RMS of it;
bias by one Gauss-Newton step (the iterated fit agrees to 1 %); noise 0.07
px per axis. Baseline: tilt −5.2°, HFOV 35°, corner distortion −0.065.

| cell | σ(τx) | τx bias | τy | cy px | random laws \|τx\|/σ median / 90 % |
|---|---:|---|---|---|---|
| baseline | 0.013° | −0.135° (−11σ) | −0.006° | −2.7 (−6σ) | 10 / 20 |
| tilt 0° | 0.012° | +0.016° (+1σ) | −0.020° | −0.2 | 4.3 / 9 |
| tilt −2° / −10° / −15° | 0.012–0.015° | −0.060 / −0.164 / −0.169° | ≤ 0.03° | −1.2 / −3.3 / −3.5 | 6–11 / 16–20 |
| tilt (0°, 5°) | 0.011° | +0.008° | +0.037° (+3σ) | −4.0 (−10σ) | 3.5 / 8 |
| tilt (−10°, 10°) | 0.013° | −0.090° (−7σ) | +0.090° (+8σ) | −4.0 | 12 / 24 |
| corner distortion −0.005 / −0.02 | 0.29 / 0.055° | −1.76 / −0.44° (−6 / −8σ) | +1.09 / +0.20° | −35 / −9 | 5–7 / 13–16 |
| corner distortion −0.15 | 0.020° | −0.059° (−3σ) | −0.060° | −1.0 | 4 / 10 |
| HFOV 20° / 60° / 90° | 0.037 / 0.026 / 0.051° | −0.04 / −0.26 / −0.34° | −0.12 / +0.13 / +0.34° | −2.1 / −2.6 / −2.0 | 3.5–7.5 / 8–16 |
| depth 0.23–0.27 / 0.12–0.5 m | 0.013 / 0.015° | −0.163 / −0.069° (−13 / −5σ) | ≈ 0 | −3.6 / −0.9 | 11 / 7 |
| 5 / 10 / 40 views | 0.026 / 0.017 / 0.008° | −0.12 / −0.14 / −0.12° (−4.5 / −8 / −14σ) | ≈ 0 | −1.9 / −2.7 / −2.4 | 6.5 / 9 / 15 |

Controls of the same visible size: a random image-fixed field biases 5–14σ
(median), the depth-varying parts only 2–6σ. Monte-Carlo (16 draws per
cell, the seeded route then tight refines; both backends agree to every
printed digit): null data ≤ 0.4σ (scatter/stated 0.72–1.10); displaced
data, baseline τx −0.153 ± 0.018° (linear −0.146), corner −0.02 −0.50 ±
0.05° (−0.45), HFOV 60° −0.274 ± 0.021° (−0.272); the joint fit with the law
≤ 0.5σ. The library's stated σ is 3.7–4× the noise-only σ on displaced
data (the view-jackknife scale `k` responds), leaving 2–3 stated σ of bias.

Regimes: the measured form's bias is along the tilt's own axis and grows
with the tilt (the blur pattern's image-fixed average is mirror-symmetric
about the tilt plane, as the tilt's signature is); a random law biases both
axes at any tilt. In noise σ the bias is about regime-independent (4–15σ
for 0.10 px visible against 0.07 px noise); in degrees it scales with
σ(tilt). More views do not help; a wide depth range does. Rule of thumb
(hypothesis beyond the sweep): `|bias|/σ ≈ ρ·(δ/σ_n)·√(2N)`, `δ` the
visible systematic RMS, `σ_n` the noise, `N` the points, `ρ` the overlap
with the tilt's signature (0.05–0.2 here).

## The residual model and the field's origin

**Data.** `scheimpflug_rig_ringgrid_cam0..5` (coded ring grid, photometric
centres, per-marker blur 0.7–3.4 px) and `scheimpflug_rig_ref_cam0..5`
(PuzzleBoard corners): the same six cameras (720×540, `f ≈ 1150 px`,
`tilt_x ≈ −0.09 rad`, `k1 ≈ −0.41`), both patterns on the same e-ink
display. Both captures are superseded for metric results
([display-targets.md](display-targets.md)); every result in this section is
in pixels and stands. Yardstick: the calibration-free smooth-fit floor of
`calib-bench diagnose floor` (a quartic in board coordinates per view):
**0.073 px RMS** (ring-grid), **0.213** (display PuzzleBoard). Held-out:
4 folds by view, the camera refitted on three, the fourth fold's poses
fitted with the camera held; variants written as `optim::problem` user
residuals reproduce the library route exactly.

### Model variants (measured, `--parts lib,gen`)

Held-out RMS / mean / median px and per-camera mean; *spread* the standard
deviation over the six cameras, *fold sd* the mean within-camera sd over
the training folds (`fx`, `cy` px, `tilt_x` mrad).

| model (ring-grid; floor 0.073) | held-out | per-camera mean | spread fx / cy, tilt_x | fold sd fx / cy, tilt_x |
|---|---|---|---|---|
| route `k1 k2` + tilt | 0.143 / 0.121 / 0.109 | 0.091–0.146 | 8.5 / 6.5, 6.0 | 1.5 / 0.19, 0.9 |
| + `k3 p1 p2` | 0.140 / 0.119 / 0.107 | 0.088–0.144 | 6.9 / 39, 31 | 4.7 / 21, 19 |
| thin prism, all free | 0.117 / 0.099 / 0.087 | 0.084–0.123 | 47 / 280, 174 | 26 / 114, 68 |
| depth-dependent `k1` | 0.141 / 0.119 / 0.108 | 0.089–0.145 | 8.3 / 6.5, 6.0 | 1.6 / 0.16, 1.0 |
| tilt first + distortion centre | 0.140 / 0.119 / 0.107 | 0.089–0.144 | 8.5 / 6.5, 6.1 | 1.6 / 0.20, 1.0 |
| `k3` + distortion centre | 0.139 / 0.118 / 0.105 | 0.089–0.142 | 11 / 65, 52 | 3.0 / 14, 12 |
| sensor height deg 2–3 @ foot / @ free centre | cam5 diverges / 0.114 | 0.084–0.135 / 0.077–0.130 | 158 / 380, 259 / 14 / 34, 70 | 7.8 / 11, 5.1 / 7.3 / 13, 15 |
| poly field 2–4 at the projection, camera free / held | 0.109 / 0.116 | 0.074–0.117 / 0.076–0.123 | 106 / 29, 82 / route | 40 / 51, 76 / route |
| spline 6×5, camera free, σ 10 | 0.168 / 0.090 / 0.071 | 0.079–0.105 | 50 / 34, 9.5 | 23 / 18, 4.7 |
| spline 6×5, orthogonal, σ 10 / σ 30 | 0.105 / 0.103 | 0.071–0.110 | 7.9 / 6.4, 4.3 | 2.0–2.1 / 0.23, 1.6–1.7 |
| **spline 10×8, orthogonal, σ 10** | **0.100 / 0.079 / 0.064** | 0.068–0.099 | 7.8 / 6.4, 4.3 | 2.0 / 0.23, 1.6 |

| model (display; floor 0.213) | held-out | per-camera mean | spread fx / cy, tilt_x | fold sd fx / cy, tilt_x |
|---|---|---|---|---|
| route `k1 k2` + tilt | 0.315 / 0.268 / 0.238 | 0.230–0.310 | 5.5 / 5.0, 2.1 | 1.4 / 0.18, 0.7 |
| + `k3 p1 p2` | 0.308 / 0.263 / 0.234 | 0.227–0.306 | 12 / 75, 64 | 3.2 / 20, 17 |
| thin prism, all free | 0.284 / 0.241 / 0.214 | 0.207–0.279 | 47 / 267, 193 | 6.5 / 52, 17 |
| sensor height @ foot / @ free centre | 0.297 / 0.277 | 0.213–0.296 / 0.208–0.277 | 5.6 / 11, 7.5 / 67 / 94, 138 | 1.8 / 1.2, 1.3 / 36 / 30, 54 |
| poly field 2–4 at the projection, camera free / held | 0.265 / 0.278 | 0.195–0.266 / 0.206–0.277 | 135 / 98, 166 / route | 53 / 27, 84 / route |
| **spline 10×8, orthogonal, σ 10** | **0.248 / 0.207 / 0.177** | 0.183–0.239 | 5.8 / 5.0, 2.0 | 2.3 / 0.26, 2.0 |

On an earlier detection run of the ring-grid capture (route 0.138 px
held-out) the remaining variants each lowered the held-out RMS by at most
4 %: `k3` alone 0.137, `p1 p2` 0.135 (tilt spread 24 mrad), rational8 all
free 0.134, thin prism `s1–s4` with `k1 k2` 0.128 (`cy` spread 181 px), `p
s` free with the tilt held 0.131, a separate distortion centre 0.134, tilt
before distortion 0.136, a field-dependent tilt `×(1 + η r²)` 0.133. Depth-
dependent distortion is real and small (`k1 + kz·(z₀/Z − 1)`: `kz` −0.021 …
−0.035 on all six, 3–8σ; about 1 %). An out-of-plane board shape lowers
training (0.125 held-out) but its coefficients disagree between the six
cameras that see one board: it absorbs camera error. An elliptic radial
metric and a radial sensor bowl change camera 0 by < 0.001 px. Polynomial
fields of degree 3 and the `k3` + centre model put single held-out display
points tens of px off (pooled 21 px): an unbounded basis extrapolates.

**No parametric term carries the camera-fixed part**: every physical
candidate gains under 5 % or gains by trading with the tilt and principal
point, which then differ between folds by tens of px and between cameras
by hundreds. **Not the solver**: a 1e-14, 3000-iteration solve from the
route agrees in cost to every printed digit (`fx` < 0.01 px, `tilt_x` < 5
µrad). **The parameters are stable**: across the six units `fx` spreads
8.5 px against σ 2–3 px (the units differ), but the delete-one-fold
jackknife over stated σ is 0.5–1.6 (`fx`), 0.5–1.1 (`cx`), 0.7–1.2
(`tilt_x`); with the thin-prism model it reaches 20–40.

**Blur dependence** (ring-grid, train on one half of each camera's markers,
score the other; field = degree 2–4 at the projection, camera free):

| split | model | sharp → sharp | sharp → blurred | blurred → blurred | blurred → sharp |
|---|---|---:|---:|---:|---:|
| random halves (control) | route / field | 0.136 / 0.100 | 0.137 / 0.102 | 0.137 / 0.099 | 0.136 / 0.103 |
| blur relative to position | route | 0.093 | 0.146 | 0.117 | 0.107 |
| blur relative to position | field | **0.048** | 0.183 | 0.092 | 0.104 |
| absolute blur | field | 0.046 | 0.271 | 0.097 | 0.093 |

A field learned on sharper-than-typical markers does not carry to blurrier
ones at the same image positions: those carry an extra displacement that is
not a function of image position alone. Simple regressions on blur, its
gradient and depth explain ≤ 3 %.

### The observation-evaluated field (an artefact)

A field evaluated at the *observed* pixel, `r = u_obs − P(θ, X) −
F(u_obs)`, is not a camera model: with `u_obs = u + n`,
`r ≈ [u − P − F(u)] − (I − ∂F/∂u)·n`, so a field whose Jacobian is near
`I` shrinks the noise. A large negative `k1` compresses the image and the
field expands it back (`3|k1|r² ≈ 1`): the optimum at `k1 ≈ −8.7`
(ring-grid) and −6 (display). Held-out views do not catch it (their
pose-only fit evaluates the field at their observations too). Synthetic
plain-model data, 20 views, two seeds (measured):

| model | held-out RMS | `k1` | `tilt_x` |
|---|---:|---:|---:|
| plain (truth −0.415, −0.096) | 0.0988 / 0.0980 | −0.4151 | −0.0961 |
| field 2–4 at the projection | 0.0989 / 0.0981 | −0.4152 | −0.0960 |
| field 2–4 at the observation | **0.0881 / 0.0893** | −4.12 | −0.044 |

On the real rigs the observation form reported 0.072 (ring-grid) and 0.183
(display) held-out; at the projection the gain is a third of that (0.109,
0.265). With the camera held both forms agree (ring-grid camera 0 0.1429 /
0.1429), which locates the effect in the `k1` runaway. Every image-field
number in these notes is at the projection.

### A designed field

A bicubic B-spline over the image, at the projection, orthogonal to the
camera's parameters, weakly smoothed (ADR 0030):

- **Spanning the camera.** A cubic spline reproduces every polynomial of
  degree ≤ 3, so a free spline contains `fx, fy, cx, cy` and the tilt's
  keystone (the folds put `fx` 23 px apart). Holding it to
  `Σ J_jᵀ B(u)·c = 0` for the eight camera parameters and a common rotation
  leaves the camera where the route has it (10×8: `fx` +0.8 px, `cy` −1.1
  px, `tilt_x` −2.3 mrad on average).
- **No common translation in the constraint**: a translation moves a point
  by its inverse depth, which a field cannot copy (camera 1: 0.0978 with it,
  0.0850 without).
- **Camera held or orthogonal: equal held-out** (0.103 against 0.103–0.105;
  display 0.250 / 0.250), but off the points the held form carries
  camera-like terms into uncovered border cells (control values 20–96 px
  against 1.7–7.4 px). Orthogonality over the covered image or over the
  points gives the same held-out numbers; the covered-image form has the
  smaller fold scatter.
- **Bounded** (argument clamped to the image); **weak smoothing** (gain
  grows to σ 30 and is flat beyond: 1 → 0.116, 10 → 0.105, 30 → 0.103 at
  6×5; 10×8 adds 0.002–0.003 px). The term needs a selection rule, not a
  tuned default.

Fold jackknife sd / stated σ (RMS over cameras, ±40 % each):

| rig, model | `fx` | `cx` | `cy` | `tilt_x` | `k1` |
|---|---:|---:|---:|---:|---:|
| ring-grid, route | 1.84 | 1.41 | 0.71 | 1.60 | 1.17 |
| ring-grid, spline 10×8 orthogonal over the points | 2.19 | 0.73 | 0.90 | 2.86 | 1.85 |
| ring-grid, spline 10×8 orthogonal over the covered image | 2.18 | 0.74 | 0.37 | 2.05 | 0.44 |
| display, route | 2.29 | 1.31 | 0.82 | 1.66 | 1.80 |
| display, spline 10×8 orthogonal over the points | 4.74 | 1.61 | 1.33 | 6.29 | 2.64 |
| display, spline 10×8 orthogonal over the covered image | 4.65 | 1.67 | 0.92 | 4.96 | 1.57 |

On the display rig the field doubles the fold scatter of `fx` and `tilt_x`
beyond σ (user-residual solves without the view-scatter scaling).

**Monte-Carlo** (truth: the typical camera plus a 0.15 px orthogonal 6×5
spline; 40 draws, TinySolver; MC sd / stated σ): with the smoothing as a
penalty the control points are honest (0.89–1.03; 0.16–0.19 if the
smoothing is counted as known information), `k1, k2` 0.95–0.97, tilt
0.88–0.97; the orthogonality constraint as a stated residual at 1e-4 px
leaks into `cx, cy` (0.34–0.37; 1e-6 matches the plain model but a solve
from the route then accepts no step) — a hard constraint (a subspace
manifold) has neither problem. Scored like the datasets (noise alone
0.099): plain data 0.0988 route / 0.0993 spline (the spline costs 0.5–0.9 %,
what a selection rule must reject); plus a 0.15 px orthogonal spline 0.1704
/ 0.0993; plus a quartic outside the spline's span 0.1041 / 0.0993.

**What it looks like** (`--parts mimic`, the route's camera plus a degree-4
field taken as truth): cubic and quartic, not radial (degree 3 explains
25–52 %, degree 4 36–60 %, the radial part none), the largest rotation order
`m = −4` (`z̄³`, 14–37 %); cell maps correlate +0.53 … +0.87 across the
ring-grid units, +0.13 … +0.84 across the display ones. Of that noise-free
copy (route 0.069–0.093 / 0.120–0.189 px, ring-grid / display) the
tilt-preserving candidates leave 0.043–0.093 / 0.077–0.189, the ones that
lose the tilt 0.023–0.048 / 0.050–0.169, a cubic-only field (8 terms)
0.022–0.047 / 0.044–0.085. A field from one ring-grid camera held on
another helps some pairs (camera 2: 0.135 → 0.110 with camera 0's) and
hurts others.

### Is the field a camera property? (`--parts field`, measured)

Linearized about the route (one Gauss-Newton step, poses eliminated per
view; reproduces the nonlinear held-out numbers to the fourth digit), always
at the projection, covariates from geometry or the detector, never the
residual. `φ`: complex monomials `z^p z̄^q` to degree 6 with the camera's
directions removed (49 fields). *Moves*: the share of the image field's
energy that changes when the term is fitted next to it.

| term | ring-grid alone | ring-grid with field | moves | corners alone | corners with field |
|---|---|---|---:|---|---|
| route | 0.1426 | — | | 0.3150 | — |
| image field `φ` ≤ 6 | 0.1041 (−47 %) | — | | 0.2543 (−35 %) | — |
| measured blur × deg 0–3 | 0.1016 (−49 %) | 0.0857 (−32 %) | 35 % | no blur | |
| geometric blur × deg 0–3 | 0.0986 (−52 %) | 0.0846 (−34 %) | 44 % | 0.2430 (−40 %)¹ | 0.2137 (−29 %) |
| blur residual × deg 0–3 | 0.1337 (−12 %) | 0.0933 (−20 %) | 24 % | | |
| depth `(z̄/z − 1)` × deg 1–4 | 0.1223 (−26 %) | 0.0856 (−32 %) | 37 % | 0.2859 (−18 %) | 0.2095 (−32 %) |
| — radial part only / `|m| ≥ 2` only | 0.1393 / 0.1301 | 0.1007 / 0.0916 | 1.5 / 12 % | 0.3108 / 0.3048 | 0.2435 / 0.2320 |
| geometric blur + depth | **0.0834 (−66 %)** | **0.0731 (−51 %)** | collinear | 0.2262 (−48 %)¹ | 0.2113 (−31 %) |
| board in-plane polynomial ≤ 6, shared | 0.1418 (−1 %) | 0.1048 | 6 % | 0.3012 (−9 %) | 0.2460 |
| board per-point offsets, shared | 0.1420 (−1 %) | 0.1039 | 1 % | 0.2660 (−29 %) | 0.2059 (−34 %) |
| board orientation, pixel phase, circle-centre perspective bias | ≥ 0.1426 | ≥ 0.1043 | 0 % | ≥ 0.3146 | ≥ 0.2544 |
| local scale × deg 0–2 | 0.1371 (−8 %) | 0.0983 (−11 %) | 7 % | 0.3084 (−4 %) | 0.2321 (−17 %) |

¹ The same unit's geometric blur model from the ring-grid capture, applied
to the corner capture's geometry. On plain synthetic data no row lowers the
held-out variance (+0.0 … +1.2 %).

- **Most of the "camera-fixed" field is coupled to defocus and depth.** A
  field following the geometric blur (blur² modelled from image position
  and inverse depth, 84–91 % of the blur variance) beats the image-fixed
  field; with depth it reaches the floor (0.0731) with an image field on
  top. The detector's per-marker blur noise is not the carrier (12 % against
  52 %). The depth part is not radial (not the pupil walk of a symmetric
  lens). Within a 60 px cell the depth spans 1.8–2.1× and the blur is
  V-shaped in depth, so defocus and depth are separable; they add.
- **The display is not the source.** Board-frame terms shared by the six
  cameras (which see the display at rolls about 60° apart) move ≤ 16 % of
  the image field; the per-point offsets are a separate additive term on
  the corner capture only ([display-targets.md](display-targets.md)).
- **Same unit across captures**: field correlation +0.76 ± 0.07 (different
  units +0.61 ± 0.14); `Im w̄²` correlates +0.84 between captures.
- **Compact per rig**: two principal fields with per-camera coefficients
  give 84 % of the field's held-out gain (ring-grid; 76 % corners); two
  fields from five cameras give 76 % on the sixth (55 %); their
  coefficients scatter 1.4–3.5 times their σ between folds. Mirror
  symmetry about the tilt plane: 0.75–0.96 of each field's energy (null
  0.44–0.63).

**Lens terms of decentred optics** (**derived**): surfaces decentred by
`σ_j` produce `w^p w̄^q σ^a σ̄^b` with `p − q + a − b = 1`; beyond the
library's model a decentred group adds skew, `NAT B5` (`B̄w³ + 3Bww̄²`) and
`NAT A5` at plausible order, while `w̄²`, `w̄³` need third- and fourth-order
decentring. Measured alone (ring-grid / corners): skew −1.5 / −0.6 %, `NAT
B5` −1.6 / −1.7 %, `NAT A5` −8.1 / −7.4 % (not identifiable under a tilt),
`w̄²` −20.8 / −10.1 %, `w̄³` −22.8 / −11.8 %, `w̄² + w̄³` −30.9 / −17.4 %
(consistent across all twelve camera-captures, identifiable, synthetic
recovery `(2.48 ± 0.06, −1.53 ± 0.08)·10⁻³` of `(2.5, −1.5)·10⁻³`, null within
1σ). Next to the defocus and depth terms `w̄² + w̄³` add 0.5 % (corners) and
10.7 % (ring-grid) and `Im w̄²` changes sign: largely a projection of the
coupling. Their phases are what the mirror symmetry of a tilt about `x`
allows, which the defocus pattern shares.

**Verdict** (ADR 0030 on hold). Most of the field is a coupling between
defocus/depth and the measured position, so its image-fixed average belongs
to the camera *and* the capture's depth distribution (and possibly the
detector); a camera slot fitted on one capture would carry a
capture-specific error into the next. What stays image-fixed after the
coupling is small and not the same on the two captures. No default change
is supported: the fix list, the stopping rule and the parameterization are
each measured above and none is the limit. The blur-dependent rest
(`√(0.100² − 0.073²) = 0.068` px on the ring-grid rig) belongs to the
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
  20 at `k1 = −0.30` and 0.087 rad, and one of the 12 private Scheimpflug
  cameras, which ends on the tilt bound (measured).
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
- **Signed defocus** is, at a fixed image position, affine in inverse
  depth, so next to an image field it is the depth term (0.0868 against
  0.0867); views through focus at one position cannot separate a
  vignetting centroid shift from a pupil term, two focus settings or
  apertures can. A signed law would bias the tilt more; not mapped.
- **The display**: a printed board removes the display's offsets and
  aliasing; the board-frame rows clear only its static part.
- **A different lens type** tests whether `w̄²`, `w̄³` follow the lens
  design or the tilt geometry; views that put one image region at
  different depths, and the top third covered, test a depth-dependent or
  non-central origin and remove the border extrapolation.
- **The camera's σ with a field on real views**: the display rig doubles
  the fold scatter of `fx`, `tilt_x`; whether ADR 0026's view-scatter
  scaling covers it is for an implementation to measure.

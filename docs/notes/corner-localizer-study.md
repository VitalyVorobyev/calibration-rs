# Corner-localizer default study

Which corner localizer should a chess-corner target (chessboard, ChArUco,
PuzzleBoard) use by default on real images? No dataset here has a ground
truth for corner positions. The study therefore separates what a localizer
does to the corners' noise from what it does to their bias, and lists the
one judge with an external reference (a robot's prediction of held-out
views) on its own. It covers every bench dataset with these targets.
Measured 2026-12-13 on calibration-rs 1.3.0, with the study tooling at the
commit that last changes this note.

## Answer

| target | what the saddle point does against ChESS's centre of mass | default from 1.4.0 |
|---|---|---|
| chessboard | removes a measurable pixel lock; corner scatter −27 %; parameter scatter not lower (split σ fx ×1.07); robot judge 1.03 (`kuka_1` worse in every fold, DS8 neutral) | saddle point, radius 2 (owner's decision) |
| PuzzleBoard | removes the lock to the 2× upscale's pixel grid; corner scatter −12 %; parameter scatter ×0.84; robot judge 0.97 (no interval excludes 1) | saddle point, radius 2 (owner's decision) |
| ChArUco | corner scatter −3 % (all of it on `stereo_charuco`; `scheimpflug_rig` neutral); robot judge 1.00 | unchanged: ChESS's centre of mass |

- **Pixel locking: the reason that does not depend on a fit.** ChESS's
  centre of mass pulls corners toward pixel centres. The mean of
  `cos(2π·frac)` over the detected coordinates, which is 0 for an unbiased
  localizer, is +0.078 ± 0.004 on `kuka_1`, +0.119 ± 0.004 on DS8 and
  +0.190 ± 0.009 on `stereo_rig` with ChESS, and +0.007, +0.008 and +0.023
  with the saddle point. On the PuzzleBoards, where corners are found on a
  2× upscaled copy, ChESS locks to that copy's pixel grid instead
  (`cos(4π·frac)` −0.065 ± 0.005 and −0.056 ± 0.005 on `rtv3s_pb_a/b`);
  radius 2 is within 2σ of 0 on every PuzzleBoard. A rendered board
  moved by eighths of a pixel shows the same lag (0.025 px RMS for the
  centre of mass, 0.003 for the saddle point), pinned by a unit test.
- **Less noise, which is not accuracy.** On the corners every localizer
  found, the saddle point lowers the refit residual (−27 % chessboard,
  −12 % PuzzleBoard, −3 % ChArUco, geometric means), the epipolar RMS
  (−27 %, −11 %, −23 %) and the RMS of triangulated board lengths against
  the printed square (−41 %, −19 %, −6 %). These fall whenever the corners
  scatter less about *some* model: a bias shared across views is absorbed
  by the camera and the poses and does not show. The refit residual equals
  the in-sample residual to four digits on `kuka_1`; it is a noise measure.
- **Bias-sensitive measures barely separate the localizers.** The signed
  epipolar mean is within its standard error of 0 on every rig for every
  localizer, except `stereo_charuco`, where every localizer shares −0.04 px
  (a property of that calibration). The signed board-length error is
  within its standard error of 0 everywhere except DS8, where ChESS's
  triangulated lengths are 1.72 ± 0.23 % long and the saddle point's
  0.49 ± 0.23 % (Radon 0.55 ± 0.23 %), and `stereo_charuco` (+0.017 against
  +0.014 %, both about 2σ). DS8 is the one dataset where a bias measure
  separates them, and it favours the saddle point.
- **Parameter scatter does not fall on chessboards.** The split-half σ of
  fx is ×1.07 (geometric mean over the four chessboards; `kuka_1`
  0.65 → 0.79 px, DS8 7.17 → 9.56 px), and `kuka_1`'s split hand-eye
  rotation 59.5 → 68.4 mdeg. In the public suite the `view_scatter` factor
  (how many times the parameters' variance across views, by leaving one
  out, exceeds what the residual noise predicts) rises as the per-corner
  noise falls (`stereo_left` 3.8 → 8.3, `stereo_right` 4.9 → 10.6, DS8
  37 → 53, `kuka_1` 2.8 → 3.2), while the stated σ, which it scales,
  barely moves: the view-correlated error that limits the parameters is
  unchanged; only the noise under it fell. On the PuzzleBoards the split σ
  of fx falls (×0.84), most on the blurred low-resolution cameras.
- **The robot judge is neutral to slightly negative on chessboards.**
  `kuka_1`: robot-predicted views 1.043 [1.030, 1.052] against ChESS, worse
  in all 5 folds (1.017–1.054); every other localizer is also worse there
  (Radon 1.030, radius 4 1.031). DS8: 1.012 [0.997, 1.033], lower in 2 of
  5 folds. PuzzleBoards: `rtv3s_pb_a` 1.000 [0.999, 1.001], `rtv3s_pb_b`
  0.992 [0.983, 1.001], `imx226_pb` 0.926 [0.849, 1.095]. The robot's own
  pose error dominates it (0.5–2.8 px against 0.1–0.2 px of corner
  residual), so it resolves a localizer only through what the localizer
  does to the camera and the hand-eye.
- **The Radon strategy** comes close to the saddle point on `stereo_rig`
  and DS8, is worse than ChESS on `kuka_1`, loses 2 of 13 views on
  `opencv_stereo`, 42 % of the ChArUco corners on one rig and the whole
  board on the other, finds no PuzzleBoard on five of the nine PuzzleBoard
  datasets and 16 % fewer corners on two more; it is 1.3–10× slower and
  degrades fastest with blur. **ChESS located by Radon** (`locator`) takes
  Radon's positions, and with `drop` Radon's losses too.
- **Radius**: 2 is the robust choice; no rule for a larger one is shown
  never worse (PuzzleBoard section, (f)).

**Recommendation.** The saddle point is a less noisy corner estimate that
does not lock to the pixel grid, at the same cost and robustness as ChESS's
centre of mass. It is not shown to give more accurate parameters: the
noise measures it wins cannot see a shared bias, the parameter scatter does
not fall on chessboards, and the one external judge is neutral to slightly
negative on chessboards (`kuka_1` worse in every fold) and neutral on
PuzzleBoards. On this evidence alone the study does not establish that the
default should change. What would decide it, a real capture with a truth,
is open (backlog DETECT-CORNER-DEFAULT).

**Decision.** On 2026-12-13 the owner decided to make the saddle point the
default for chessboards and PuzzleBoards in 1.4.0, before that evidence
exists, as an exception to AGENTS.md §8 (a default that moves numbers is a
major). This is a decision, not a conclusion of this study; the Decision
section below records it with the re-frozen baselines. ChArUco stays as it
is.

**What would change my mind**: a capture with a truth (a measured rig, a
calibrated robot, or a reference calibration) where ChESS's centre of mass
predicts better; more robot datasets where every localizer but ChESS
predicts the robot's views worse, as on `kuka_1`; for ChArUco, a rig where
the saddle fit on marker-adjacent corners measurably moves the extrinsics.

## Method

`calib-bench diagnose localizer` (crate `vision-calibration-bench`, feature
`tier-b`; `laser` too for a registry with laser entries) detects an entry
once per localizer through the detection cache, then calibrates it the way
`calib-bench run` does (the entry's config, seed and solver) and measures
three kinds of thing. Only the last is a prediction with a reference the
localizer does not control.

**Noise and consistency.** These fall when the corners scatter less about
*some* model that fits them; a bias the corners share across views is
absorbed by the camera and the poses and does not show.

1. *Refit* — 5-fold over views (a view's fold is its key modulo 5; keys are
   numbered by image path, so every localizer gets the same folds). Each
   fold calibrates the other views; each of its views is scored with each
   camera's pose refitted to that camera's corners alone, the camera held
   fixed (Levenberg–Marquardt on 6 parameters). The refitted pose absorbs
   most of what the camera gets wrong: on `kuka_1` the refit RMS equals the
   in-sample RMS to four digits. It is a corner-noise measure, not a
   held-out prediction. *Rig refit*: one rig pose for all cameras, through
   the fold's extrinsics.
2. *A rig's cameras* — per held-out view, matched corners' distance from
   the other camera's epipolar line (px, fold calibration); the corners
   triangulated (midpoint of the two rays) and every two on one row or
   column 1–7 squares apart measured against the declared square size (%
   of a square); the per-view pose of each camera pair against the
   calibrated one. Reported as RMS, these mix scatter and bias.

**Bias-sensitive.**

3. *Signed means* — the epipolar distance and the board-length error as
   signed means, with standard errors clustered by view (the corners of one
   view share its pose). A mean board length off the printed square is a
   scale error; a mean epipolar offset is a systematic disagreement between
   the cameras.
4. *Pixel locking* — the mean of `cos(2π·frac)` over every detected x and y
   coordinate, in the image's pixels. A board's corners fall at every
   sub-pixel position alike, so an unbiased localizer gives 0; one that
   pulls corners toward pixel centres gives a positive value. The second
   harmonic `cos(4π·frac)` is negative for a pull toward quarter-pixel
   positions, where the pixel centres of a 2× upscaled copy fall (the
   PuzzleBoard detector's), and the share of coordinates within 0.1 px of
   an integer is 0.2 when unlocked. It needs no truth and no calibration.
   Its standard error treats the coordinates as independent.
5. *Split halves* — 8 random half-splits of the views (16 on `kuka_1`);
   the standard deviation of one half's fx, fy, cx, cy, k1, extrinsics and
   hand-eye, `sqrt(mean((a − b)²) / 2)`. Parameter precision, which a
   lower per-corner noise should improve when the noise is what limits it.

**Prediction.**

6. *Robot-predicted* — on a robot dataset, each held-out view placed by the
   gripper pose and the fold's hand-eye, with no per-view fit. The robot's
   own pose error dominates it (0.5–2.8 px against 0.1–0.2 px of corner
   residual), so it resolves a localizer only through what the localizer
   does to the camera and the hand-eye; it is the only judge here with an
   external reference.

**Paired comparisons** take the views both localizers have, on the common
corners (below), and give the ratio of the pooled RMS
(`sqrt(Σ ssr / Σ n)`), the ratio within each fold, and a 95 % interval from
2000 bootstrap draws of whole folds: a fold's views share its calibration
and hand-eye, so resampling views would understate the uncertainty. With
five folds the interval is coarse; the per-fold ratios are given beside it.

**Residual structure** — the held-out refit residual by distance from the
principal point (with its mean signed radial component), by the board's
obliquity to the ray, by the projected square size, and by the blur σ the
detector measures at the corner (one extra ChESS pass with
`measure_blur`).

**Common corners** — every judge on each localizer's own features and on
the corners every localizer found in the same view and camera (views and
cameras every localizer has, at least 8 common corners each). Summaries
and paired comparisons use the common corners where there are any.

The study refuses an entry with a target cover or a blur shift: its
pose-only scoring predicts each corner where its point projects.

Localizers: `chess` (ChESS's centre of mass, today's default); `radon` (the
Radon strategy); `saddle:rN` (ChESS + saddle point, radius N, other tuning
default); `locator` and `locator:keep` (ChESS located by Radon,
`on_unmatched = "drop"` / `"keep_chess"`); `default` (the manifest as
written, whatever the release's default is).

### Rerun

Public entries: `kuka_1`, `stereo_rig` and `stereo_charuco` read their
images from `data/` (fetched as the suite's `fetch` tables say);
`opencv_stereo` and DS8 from `calib-bench suite fetch` into
`target/suite-images` (DS8 is the original TIFF/JPEG capture; the
measurements of an earlier draft used a lossless PNG copy and gave the same
corners). The private entries need the bench's private registry and
`privatedata/` (AGENTS.md §11); they are named here by registry id, with
aggregate numbers only.

```bash
cb() { cargo run --release -p vision-calibration-bench --features "tier-b laser" \
  --bin calib-bench -- "$@"; }
cb suite fetch --only opencv_stereo,ds8
cb diagnose localizer --splits 16 --dataset kuka_1 --out kuka.json
cb diagnose localizer --splits 8 --dataset stereo_rig,stereo_charuco --out a.json
cb diagnose localizer --splits 8 --images target/suite-images --dataset opencv_stereo,ds8 --out b.json
cb diagnose localizer --splits 8 --out pb1.json \
  --dataset scheimpflug_rig_ref_cam0,scheimpflug_rig_ref_cam1,scheimpflug_rig_ref_cam2
cb diagnose localizer --splits 8 --out pb2.json \
  --dataset scheimpflug_rig_ref_cam3,scheimpflug_rig_ref_cam4,scheimpflug_rig_ref_cam5
cb diagnose localizer --splits 8 --out pb3.json --dataset rtv3s_pb_a
cb diagnose localizer --splits 8 --out pb4.json --dataset rtv3s_pb_b
cb diagnose localizer --splits 8 --out pb5.json --dataset imx226_pb,scheimpflug_rig
cb diagnose localizer-report --md tables.md \
  --input kuka.json,a.json,b.json,pb1.json,pb2.json,pb3.json,pb4.json,pb5.json
cb diagnose localizer-timing --dataset kuka_1,stereo_rig,stereo_charuco --count 6 --rounds 2
cb diagnose localizer-timing --dataset scheimpflug_rig_ref_cam0 rtv3s_pb_a imx226_pb \
  --variants chess,saddle:r2,saddle:r3,saddle:r4 --rounds 3
cb diagnose localizer-synthetic --out synth.json
```

The residual structure and cost tables are condensed from the report's
per-entry sections and from `localizer-timing`. Defaults: the seven localizers above but
`default`, `--folds 5 --splits 10 --seed 1`. The machine was heavily loaded
throughout: wall times are only good as ratios.

## Results

`diagnose localizer-report` prints every table below from the rerun's JSON
files. The paired and bias tables omit `locator:keep` where it repeats
`locator`, and the bias table shows ChESS, Radon and radius 2 for the
non-PuzzleBoard entries; the report has every row. The chessboard and
ChArUco entries ran on a build without the half-pixel lock, so those cells
are empty.

### Summary: ratio to ChESS, geometric mean over entries

On the common corners, each localizer's own in brackets; corners on its
own. Refit, rig refit, epipolar and board length RMS measure noise and
consistency, not accuracy. `n` entries where it is not all of them.

Chessboard (`kuka_1`, `stereo_rig`, `opencv_stereo`, DS8):

| localizer | refit | rig refit | epipolar RMS | board length RMS | robot-predicted | split σ fx | corners |
|---|---|---|---|---|---|---|---|
| chess | 1.00 [1.00] | 1.00 (n=3) | 1.00 (n=3) | 1.00 (n=3) [1.00 (n=3)] | 1.00 (n=2) | 1.00 | 1.00 |
| radon | 0.80 [0.80] | 0.81 (n=3) | 0.84 (n=3) | 0.59 (n=3) [0.56 (n=3)] | 1.02 (n=2) | 1.01 | 0.95 |
| saddle:r2 | 0.73 [0.73] | 0.78 (n=3) | 0.73 (n=3) | 0.59 (n=3) [0.61 (n=3)] | 1.03 (n=2) | 1.07 | 1.01 |
| saddle:r3 | 0.74 [0.74] | 0.77 (n=3) | 0.71 (n=3) | 0.58 (n=3) [0.60 (n=3)] | 1.03 (n=2) | 1.08 | 1.00 |
| saddle:r4 | 0.73 [0.73] | 0.77 (n=3) | 0.69 (n=3) | 0.58 (n=3) [0.60 (n=3)] | 1.02 (n=2) | 1.09 | 1.00 |
| locator | 0.80 [0.80] | 0.81 (n=3) | 0.84 (n=3) | 0.59 (n=3) [0.62 (n=3)] | 1.02 (n=2) | 1.01 | 1.01 |
| locator:keep | 0.80 [0.80] | 0.81 (n=3) | 0.84 (n=3) | 0.59 (n=3) [0.62 (n=3)] | 1.02 (n=2) | 1.01 | 1.00 |

ChArUco (`stereo_charuco`, `scheimpflug_rig`):

| localizer | refit | rig refit | epipolar RMS | board length RMS | robot-predicted | split σ fx | corners |
|---|---|---|---|---|---|---|---|
| chess | 1.00 [1.00] | 1.00 | 1.00 | 1.00 [1.00] | 1.00 (n=1) | 1.00 | 1.00 |
| radon | 0.96 (n=1) [0.85 (n=1)] | 0.96 (n=1) | 0.68 (n=1) | 0.93 (n=1) [0.77 (n=1)] | – | 1.07 (n=1) | 0.58 (n=1) |
| saddle:r2 | 0.97 [0.99] | 0.97 | 0.77 | 0.94 [0.97] | 1.00 (n=1) | 0.70 | 1.00 |
| saddle:r3 | 0.96 [1.00] | 0.96 | 0.76 | 0.93 [0.96] | 1.00 (n=1) | 0.77 | 1.00 |
| saddle:r4 | 0.96 [1.01] | 0.96 | 0.76 | 0.93 [0.97] | 1.00 (n=1) | 0.85 | 1.00 |
| locator | 1.16 [0.75] | 1.11 | 0.88 | 1.20 [0.96] | 1.00 (n=1) | 1.04 | 0.55 |
| locator:keep | 1.16 [1.01] | 1.12 | 0.88 | 1.20 [1.07] | 1.00 (n=1) | 1.04 | 1.00 |

PuzzleBoard (`scheimpflug_rig_ref_cam0`…`5`, `rtv3s_pb_a`, `rtv3s_pb_b`,
`imx226_pb`):

| localizer | refit | rig refit | epipolar RMS | board length RMS | robot-predicted | split σ fx | corners |
|---|---|---|---|---|---|---|---|
| chess | 1.00 [1.00] | 1.00 (n=2) | 1.00 (n=2) | 1.00 (n=2) [1.00 (n=2)] | 1.00 (n=3) | 1.00 (n=8) | 1.00 |
| radon | 1.26 (n=4) [0.88 (n=4)] | 0.99 (n=2) | 0.97 (n=2) | 0.92 (n=2) [0.93 (n=2)] | 0.99 (n=2) | 1.16 (n=3) | 0.36 (n=4) |
| saddle:r2 | 0.88 [0.91] | 0.96 (n=2) | 0.89 (n=2) | 0.81 (n=2) [0.83 (n=2)] | 0.97 (n=3) | 0.84 (n=8) | 1.00 |
| saddle:r3 | 0.81 [0.83] | 1.00 (n=2) | 0.92 (n=2) | 0.86 (n=2) [0.88 (n=2)] | 0.97 (n=3) | 0.76 (n=8) | 0.99 |
| saddle:r4 | 0.83 [0.82] | 1.13 (n=2) | 1.10 (n=2) | 1.17 (n=2) [1.20 (n=2)] | 0.98 (n=3) | 0.71 (n=8) | 0.99 |
| locator | 1.53 [1.25] | 0.99 (n=2) | 0.97 (n=2) | 0.92 (n=2) [0.93 (n=2)] | 1.00 (n=3) | 1.34 (n=8) | 0.66 |
| locator:keep | 1.53 [1.26] | 0.99 (n=2) | 0.97 (n=2) | 0.92 (n=2) [0.93 (n=2)] | 1.00 (n=3) | 1.34 (n=8) | 1.00 |

### Paired against ChESS, folds resampled

Per held-out view, the ratio of the pooled RMS (`sqrt(Σ ssr / Σ n)` over
the views both localizers have, on the common corners) to ChESS's, with a
95 % interval from 2000 draws of whole folds (a fold's views share its
calibration and hand-eye), the folds where the localizer is lower with the
range of the per-fold ratios, and the views where it is lower.

| dataset | localizer | corners | refit | lower in folds (range); views | robot-predicted | lower in folds (range); views |
|---|---|---|---|---|---|---|
| kuka_1 | radon | common | 1.063 [0.995, 1.129] | 1/5 (0.950–1.140); views 14/30 | 1.030 [1.011, 1.053] | 0/5 (1.007–1.066); views 8/30 |
| kuka_1 | saddle:r2 | common | 0.906 [0.866, 0.952] | 5/5 (0.834–0.970); views 24/30 | 1.043 [1.030, 1.052] | 0/5 (1.017–1.054); views 8/30 |
| kuka_1 | saddle:r3 | common | 0.953 [0.912, 0.997] | 3/5 (0.879–1.003); views 20/30 | 1.037 [1.021, 1.047] | 0/5 (1.005–1.053); views 9/30 |
| kuka_1 | saddle:r4 | common | 0.913 [0.875, 0.946] | 5/5 (0.849–0.949); views 25/30 | 1.031 [1.015, 1.043] | 1/5 (0.999–1.051); views 10/30 |
| kuka_1 | locator | common | 1.063 [0.995, 1.129] | 1/5 (0.950–1.140); views 14/30 | 1.030 [1.011, 1.053] | 0/5 (1.007–1.066); views 8/30 |
| stereo_rig | radon | common | 0.612 [0.589, 0.640] | 5/5 (0.584–0.665); views 20/20 | – | – |
| stereo_rig | saddle:r2 | common | 0.620 [0.604, 0.644] | 5/5 (0.596–0.667); views 20/20 | – | – |
| stereo_rig | saddle:r3 | common | 0.623 [0.604, 0.648] | 5/5 (0.601–0.668); views 20/20 | – | – |
| stereo_rig | saddle:r4 | common | 0.621 [0.603, 0.647] | 5/5 (0.600–0.667); views 20/20 | – | – |
| stereo_rig | locator | common | 0.612 [0.589, 0.640] | 5/5 (0.584–0.665); views 20/20 | – | – |
| stereo_charuco | radon | common | 0.958 [0.955, 0.963] | 5/5 (0.953–0.967); views 27/27 | – | – |
| stereo_charuco | saddle:r2 | common | 0.944 [0.938, 0.950] | 5/5 (0.934–0.953); views 27/27 | – | – |
| stereo_charuco | saddle:r3 | common | 0.944 [0.938, 0.950] | 5/5 (0.934–0.952); views 27/27 | – | – |
| stereo_charuco | saddle:r4 | common | 0.944 [0.938, 0.949] | 5/5 (0.934–0.952); views 27/27 | – | – |
| stereo_charuco | locator | common | 0.958 [0.955, 0.963] | 5/5 (0.953–0.967); views 27/27 | – | – |
| opencv_stereo | radon | common | 0.961 [0.883, 1.054] | 2/5 (0.821–1.079); views 5/11 | – | – |
| opencv_stereo | saddle:r2 | common | 0.825 [0.802, 0.857] | 5/5 (0.792–0.871); views 11/11 | – | – |
| opencv_stereo | saddle:r3 | common | 0.800 [0.772, 0.841] | 5/5 (0.763–0.854); views 11/11 | – | – |
| opencv_stereo | saddle:r4 | common | 0.790 [0.764, 0.831] | 5/5 (0.750–0.842); views 11/11 | – | – |
| opencv_stereo | locator | common | 0.961 [0.883, 1.054] | 2/5 (0.821–1.079); views 5/11 | – | – |
| ds8 | radon | common | 0.657 [0.645, 0.669] | 5/5 (0.643–0.674); views 32/32 | 1.008 [0.991, 1.030] | 2/5 (0.984–1.045); views 22/32 |
| ds8 | saddle:r2 | common | 0.625 [0.613, 0.638] | 5/5 (0.612–0.645); views 32/32 | 1.012 [0.997, 1.033] | 2/5 (0.996–1.046); views 19/32 |
| ds8 | saddle:r3 | common | 0.639 [0.629, 0.650] | 5/5 (0.624–0.658); views 32/32 | 1.014 [1.000, 1.032] | 1/5 (0.998–1.044); views 17/32 |
| ds8 | saddle:r4 | common | 0.649 [0.639, 0.659] | 5/5 (0.635–0.667); views 32/32 | 1.014 [1.002, 1.031] | 1/5 (0.998–1.042); views 15/32 |
| ds8 | locator | common | 0.657 [0.645, 0.669] | 5/5 (0.643–0.674); views 32/32 | 1.008 [0.991, 1.030] | 2/5 (0.984–1.045); views 22/32 |
| scheimpflug_rig | saddle:r2 | common | 1.003 [0.997, 1.012] | 2/5 (0.991–1.016); views 7/20 | 1.002 [1.000, 1.005] | 1/5 (0.998–1.006); views 7/20 |
| scheimpflug_rig | saddle:r3 | common | 0.974 [0.963, 0.986] | 5/5 (0.956–0.995); views 15/20 | 1.002 [1.000, 1.004] | 1/5 (0.998–1.005); views 8/20 |
| scheimpflug_rig | saddle:r4 | common | 0.970 [0.950, 0.989] | 5/5 (0.934–0.999); views 15/20 | 1.004 [1.003, 1.005] | 0/5 (1.002–1.006); views 2/20 |
| scheimpflug_rig | locator | common | 1.415 [1.351, 1.493] | 0/5 (1.312–1.526); views 0/20 | 1.000 [0.990, 1.009] | 3/5 (0.985–1.016); views 13/20 |

### Bias-sensitive measures

Pixel lock: mean `cos(2π·frac)` of the detected coordinates (0 unlocked,
> 0 toward pixel centres) ± its standard error; the half-pixel lock
`cos(4π·frac)`; the share within 0.1 px of an integer (0.2 unlocked).
Epipolar and board-length means: signed, ± a standard error clustered by
view, on the common corners. Split-half σ over the splits, common corners.

| dataset | localizer | pixel lock (own) | ½-px lock | within 0.1 px | epipolar mean px | board length mean % | split σ fx | split σ cx | split σ cy | split hand-eye mdeg / ‰ |
|---|---|---|---|---|---|---|---|---|---|---|
| kuka_1 | chess | +0.078 ± 0.004 | – | – | – | – | 0.65 | 0.96 | 0.54 | 59.5 / 1.67 |
| kuka_1 | radon | +0.021 ± 0.004 | – | – | – | – | 0.69 | 0.99 | 0.54 | 60.9 / 1.47 |
| kuka_1 | saddle:r2 | +0.007 ± 0.004 | – | – | – | – | 0.79 | 0.98 | 0.74 | 68.4 / 1.51 |
| stereo_rig | chess | +0.190 ± 0.009 | – | – | +0.001 ± 0.008 | +0.011 ± 0.021 | 15.30 | 2.87 | 2.12 | – |
| stereo_rig | radon | -0.007 ± 0.009 | – | – | +0.001 ± 0.007 | +0.001 ± 0.016 | 15.27 | 2.55 | 2.07 | – |
| stereo_rig | saddle:r2 | +0.023 ± 0.009 | – | – | +0.001 ± 0.007 | +0.002 ± 0.017 | 14.98 | 2.74 | 2.06 | – |
| stereo_charuco | chess | +0.021 ± 0.004 | – | – | -0.040 ± 0.007 | +0.017 ± 0.007 | 51.11 | 17.82 | 30.60 | – |
| stereo_charuco | radon | -0.005 ± 0.005 | – | – | -0.041 ± 0.007 | +0.014 ± 0.007 | 54.57 | 19.72 | 31.81 | – |
| stereo_charuco | saddle:r2 | -0.004 ± 0.004 | – | – | -0.039 ± 0.006 | +0.014 ± 0.007 | 54.00 | 19.94 | 31.38 | – |
| opencv_stereo | chess | -0.046 ± 0.014 | – | – | -0.002 ± 0.017 | +0.051 ± 0.102 | 1.53 | 2.23 | 1.08 | – |
| opencv_stereo | radon | -0.023 ± 0.015 | – | – | +0.001 ± 0.016 | +0.018 ± 0.064 | 1.18 | 1.77 | 1.71 | – |
| opencv_stereo | saddle:r2 | -0.002 ± 0.013 | – | – | +0.003 ± 0.020 | +0.048 ± 0.099 | 1.26 | 2.00 | 1.13 | – |
| ds8 | chess | +0.119 ± 0.004 | – | – | +0.003 ± 0.054 | +1.718 ± 0.225 | 7.17 | 2.53 | 2.39 | 233.9 / 26.87 |
| ds8 | radon | -0.016 ± 0.004 | – | – | +0.003 ± 0.054 | +0.554 ± 0.228 | 9.11 | 2.59 | 2.56 | 229.0 / 33.75 |
| ds8 | saddle:r2 | +0.008 ± 0.004 | – | – | +0.003 ± 0.054 | +0.489 ± 0.230 | 9.56 | 2.63 | 2.76 | 229.1 / 34.91 |
| scheimpflug_rig | chess | -0.014 ± 0.007 | +0.008 ± 0.007 | 0.195 | -0.003 ± 0.027 | -0.048 ± 0.049 | 50.03 | 247.23 | 98.50 | 14931.9 / 69.41 |
| scheimpflug_rig | saddle:r2 | -0.008 ± 0.006 | -0.001 ± 0.006 | 0.195 | -0.004 ± 0.026 | -0.044 ± 0.042 | 23.24 | 198.50 | 74.44 | 12772.3 / 60.42 |

### Per dataset

Refit RMS px on the localizer's own features / on the common corners; rig
refit, epipolar (px), board length (% of a square) and split-half σ of fx
(px) on the common corners; robot-predicted (px) on its own features. `–`:
not measurable for that entry (one camera, or no robot). DS8 enters with 33
of its 42 views for every localizer.

#### chessboard

| dataset | localizer | views | corners own / common | refit own / common | rig refit | robot-predicted | epipolar RMS | board length RMS % | split σ fx |
|---|---|---|---|---|---|---|---|---|---|
| kuka_1 | chess | 30/30 | 14280 / 14276 | 0.152 / 0.152 | – | 2.729 | – | – | 0.65 |
| kuka_1 | radon | 30/30 | 14276 / 14276 | 0.162 / 0.162 | – | 2.808 | – | – | 0.69 |
| kuka_1 | saddle:r2 | 30/30 | 14280 / 14276 | 0.138 / 0.138 | – | 2.845 | – | – | 0.79 |
| kuka_1 | saddle:r3 | 30/30 | 14280 / 14276 | 0.145 / 0.145 | – | 2.829 | – | – | 0.82 |
| kuka_1 | saddle:r4 | 30/30 | 14280 / 14276 | 0.139 / 0.139 | – | 2.813 | – | – | 0.87 |
| kuka_1 | locator | 30/30 | 14280 / 14276 | 0.162 / 0.162 | – | 2.811 | – | – | 0.69 |
| kuka_1 | locator:keep | 30/30 | 14280 / 14276 | 0.162 / 0.162 | – | 2.811 | – | – | 0.69 |
| stereo_rig | chess | 20/20 | 3080 / 3080 | 0.275 / 0.275 | 0.284 | – | 0.241 | 0.64 | 15.30 |
| stereo_rig | radon | 20/20 | 3080 / 3080 | 0.168 / 0.168 | 0.181 | – | 0.164 | 0.31 | 15.27 |
| stereo_rig | saddle:r2 | 20/20 | 3080 / 3080 | 0.171 / 0.171 | 0.182 | – | 0.149 | 0.34 | 14.98 |
| stereo_rig | saddle:r3 | 20/20 | 3080 / 3080 | 0.171 / 0.171 | 0.183 | – | 0.152 | 0.34 | 14.91 |
| stereo_rig | saddle:r4 | 20/20 | 3080 / 3080 | 0.171 / 0.171 | 0.183 | – | 0.149 | 0.34 | 15.03 |
| stereo_rig | locator | 20/20 | 3080 / 3080 | 0.168 / 0.168 | 0.181 | – | 0.164 | 0.31 | 15.27 |
| stereo_rig | locator:keep | 20/20 | 3080 / 3080 | 0.168 / 0.168 | 0.181 | – | 0.164 | 0.31 | 15.27 |
| opencv_stereo | chess | 13/13 | 1350 / 1121 | 0.231 / 0.225 | 0.234 | – | 0.169 | 1.14 | 1.53 |
| opencv_stereo | radon | 11/13 | 1123 / 1121 | 0.216 / 0.216 | 0.226 | – | 0.173 | 0.93 | 1.18 |
| opencv_stereo | saddle:r2 | 13/13 | 1404 / 1121 | 0.187 / 0.185 | 0.198 | – | 0.130 | 0.88 | 1.26 |
| opencv_stereo | saddle:r3 | 13/13 | 1350 / 1121 | 0.182 / 0.180 | 0.192 | – | 0.118 | 0.85 | 1.28 |
| opencv_stereo | saddle:r4 | 13/13 | 1350 / 1121 | 0.179 / 0.178 | 0.189 | – | 0.109 | 0.85 | 1.27 |
| opencv_stereo | locator | 13/13 | 1402 / 1121 | 0.219 / 0.216 | 0.226 | – | 0.173 | 0.93 | 1.18 |
| opencv_stereo | locator:keep | 13/13 | 1350 / 1121 | 0.220 / 0.216 | 0.226 | – | 0.173 | 0.93 | 1.18 |
| ds8 | chess | 33/42 | 13440 / 13020 | 0.216 / 0.216 | 0.335 | 2.355 | 0.506 | 6.81 | 7.17 |
| ds8 | radon | 33/42 | 13160 / 13020 | 0.142 / 0.142 | 0.294 | 2.434 | 0.423 | 3.56 | 9.11 |
| ds8 | saddle:r2 | 33/42 | 13440 / 13020 | 0.136 / 0.135 | 0.290 | 2.360 | 0.420 | 3.38 | 9.56 |
| ds8 | saddle:r3 | 33/42 | 13300 / 13020 | 0.139 / 0.138 | 0.291 | 2.343 | 0.420 | 3.36 | 9.41 |
| ds8 | saddle:r4 | 33/42 | 13300 / 13020 | 0.141 / 0.140 | 0.292 | 2.345 | 0.423 | 3.41 | 9.27 |
| ds8 | locator | 33/42 | 13440 / 13020 | 0.143 / 0.142 | 0.294 | 2.346 | 0.423 | 3.56 | 9.11 |
| ds8 | locator:keep | 33/42 | 13440 / 13020 | 0.143 / 0.142 | 0.294 | 2.346 | 0.423 | 3.56 | 9.11 |

Against image scale and blur (medians over the held-out corners; ratios to `chess`, common corners):

| dataset | square px | blur σ px | radon refit / robot | saddle:r2 refit / robot | saddle:r3 refit / robot | saddle:r4 refit / robot | locator refit / robot | locator:keep refit / robot |
|---|---|---|---|---|---|---|---|---|
| kuka_1 | – | – | 1.063 / 1.030 | 0.906 / 1.043 | 0.953 / 1.037 | 0.913 / 1.031 | 1.063 / 1.030 | 1.063 / 1.030 |
| stereo_rig | – | – | 0.612 / – | 0.620 / – | 0.623 / – | 0.621 / – | 0.612 / – | 0.612 / – |
| opencv_stereo | – | – | 0.961 / – | 0.825 / – | 0.800 / – | 0.790 / – | 0.961 / – | 0.961 / – |
| ds8 | – | – | 0.657 / 1.008 | 0.625 / 1.012 | 0.639 / 1.014 | 0.649 / 1.014 | 0.657 / 1.008 | 0.657 / 1.008 |

#### charuco

| dataset | localizer | views | corners own / common | refit own / common | rig refit | robot-predicted | epipolar RMS | board length RMS % | split σ fx |
|---|---|---|---|---|---|---|---|---|---|
| stereo_charuco | chess | 27/27 | 17897 / 10377 | 0.450 / 0.399 | 0.405 | – | 0.185 | 0.42 | 51.11 |
| stereo_charuco | radon | 27/27 | 10429 / 10377 | 0.384 / 0.382 | 0.389 | – | 0.125 | 0.39 | 54.57 |
| stereo_charuco | saddle:r2 | 27/27 | 17894 / 10377 | 0.454 / 0.377 | 0.383 | – | 0.108 | 0.38 | 54.00 |
| stereo_charuco | saddle:r3 | 27/27 | 17880 / 10377 | 0.443 / 0.377 | 0.383 | – | 0.109 | 0.38 | 55.12 |
| stereo_charuco | saddle:r4 | 27/27 | 17856 / 10377 | 0.438 / 0.377 | 0.383 | – | 0.110 | 0.38 | 55.32 |
| stereo_charuco | locator | 27/27 | 13826 / 10377 | 0.444 / 0.382 | 0.389 | – | 0.125 | 0.39 | 54.57 |
| stereo_charuco | locator:keep | 27/27 | 17897 / 10377 | 0.458 / 0.382 | 0.389 | – | 0.125 | 0.39 | 54.57 |
| scheimpflug_rig | chess | 20/20 | 5911 / 2286 | 0.972 / 0.388 | 0.486 | 15.314 | 0.584 | 0.62 | 50.03 |
| scheimpflug_rig | radon | no board | | | | | | | |
| scheimpflug_rig | saddle:r2 | 20/20 | 5918 / 2286 | 0.948 / 0.390 | 0.485 | 15.310 | 0.589 | 0.61 | 23.24 |
| scheimpflug_rig | saddle:r3 | 20/20 | 5903 / 2286 | 0.987 / 0.378 | 0.474 | 15.352 | 0.578 | 0.59 | 27.24 |
| scheimpflug_rig | saddle:r4 | 20/20 | 5879 / 2286 | 1.024 / 0.377 | 0.472 | 15.359 | 0.569 | 0.60 | 33.69 |
| scheimpflug_rig | locator | 20/20 | 2315 / 2286 | 0.550 / 0.550 | 0.630 | 16.153 | 0.669 | 0.95 | 50.90 |
| scheimpflug_rig | locator:keep | 20/20 | 5914 / 2286 | 0.967 / 0.550 | 0.630 | 15.332 | 0.669 | 0.95 | 50.88 |

Against image scale and blur (medians over the held-out corners; ratios to `chess`, common corners):

| dataset | square px | blur σ px | radon refit / robot | saddle:r2 refit / robot | saddle:r3 refit / robot | saddle:r4 refit / robot | locator refit / robot | locator:keep refit / robot |
|---|---|---|---|---|---|---|---|---|
| stereo_charuco | – | – | 0.958 / – | 0.944 / – | 0.944 / – | 0.944 / – | 0.958 / – | 0.958 / – |
| scheimpflug_rig | 53.8 | – | – | 1.003 / 1.002 | 0.974 / 1.002 | 0.970 / 1.004 | 1.415 / 1.000 | 1.415 / 1.000 |

`scheimpflug_rig` is a refined-robot-pose dataset: its robot-predicted
15 px measures the robot poses, not the localizer. Its split-half σ of fx
(tens of px) says the planar-pose intrinsics are poorly determined there.

## PuzzleBoard

PuzzleBoard is the target most real captures here use. The nine private
PuzzleBoard entries (registry ids; aggregate numbers only): the six
720 × 540 Scheimpflug cameras `scheimpflug_rig_ref_cam0`…`5` (planar
intrinsics, squares about 30 px, blur σ 0.9–1.3 px), the two three-camera
robot rigs `rtv3s_pb_a` and `rtv3s_pb_b` (squares about 18.6 px, blur σ
about 0.5 px) and the one-camera robot `imx226_pb` (squares 48.7 px, blur
σ 2.5 px). The detector finds corners on a 2× upscaled copy and reports
them in the original image; a saddle-point refiner is scaled for the copy
(radius and offset ×2, determinant thresholds ÷16), so radius 2 means 2 px
of the original image.

**(a) Pixel lock**, in original pixels. Pooled over the nine entries (about
40,000 corners, standard error 0.003):

| localizer | `cos(2π·frac)` | `cos(4π·frac)` | within 0.1 px of an integer |
|---|---|---|---|
| chess | +0.013 | −0.034 | 0.195 |
| saddle:r2 | +0.006 | +0.005 | 0.203 |
| saddle:r3 | +0.006 | +0.005 | 0.204 |
| saddle:r4 | +0.006 | +0.005 | 0.202 |
| unlocked | 0 | 0 | 0.200 |

The upscaled copy's pixel centres fall at original-pixel fractions 0.25 and
0.75, where `cos(4π·frac)` is −1: ChESS's centre of mass, which locks to
the grid it runs on, shows up as a negative half-pixel term, and fewer
corners than chance near integers. It is clearest on the sharp rigs
(`rtv3s_pb_a` −0.065 ± 0.005, `rtv3s_pb_b` −0.056 ± 0.005, 11–13σ; within
0.1 px 0.185 and 0.189). On the blurred cameras ChESS also shows a small
integer lock (`scheimpflug_rig_ref_cam0` +0.026 ± 0.009, `…cam3`
+0.029 ± 0.010, `imx226_pb` +0.021 ± 0.010). Radius 2 is within 2σ of 0 on
both terms on every entry, radius 3 and 4 within 2.6σ.

**(b) Fit residual, corners, boards.** Refit RMS, radius 2 against ChESS:
×0.91 on own corners and ×0.88 on the common corners (in-sample ×0.91);
paired on the common corners 0.81–0.94 on the Scheimpflug cameras,
`rtv3s_pb_a` 0.925 [0.897, 0.948], `rtv3s_pb_b` 0.954 [0.937, 0.970],
`imx226_pb` 0.854 [0.837, 0.865], lower in every fold and every view of all
nine. Corners: 39,791 → 39,557 in total (−0.6 %), −0.3 to −0.9 % per entry
and none lost on `imx226_pb`; the lost corners lie on the edge of the
visible board, where the fit's patch reaches past the decoded squares.
Views: 136 of 144 for every localizer; no board is gained or lost.

**(c) Split-half scatter** (8 splits; ref. cam5 has too few common corners
for a split). Radius 2 against ChESS, geometric means over eight entries:
σ fx ×0.84, σ cx ×0.89, σ cy ×0.72. Worse on single entries:
`scheimpflug_rig_ref_cam1` (σ fx 3.07 → 3.54 px, σ cy 0.49 → 0.52),
`scheimpflug_rig_ref_cam2` (σ fx 9.14 → 13.85, σ cx 2.30 → 2.60),
`rtv3s_pb_b` (σ fx 2.66 → 2.72), `rtv3s_pb_a` (σ cx 1.14 → 1.16). The split
hand-eye: `rtv3s_pb_a` 212.7 → 214.1 mdeg and 1.22 → 1.23 ‰, `rtv3s_pb_b`
187.7 → 192.5 mdeg and 1.07 → 1.11 ‰ (both worse), `imx226_pb`
259.8 → 129.9 mdeg and 11.85 → 4.55 ‰. A σ from 8 splits has a relative
standard error of about 27 %: every worse move above is within it.

**(d) Robot-predicted views**, paired, folds resampled: `rtv3s_pb_a` 1.000
[0.999, 1.001], lower in 4 of 5 folds; `rtv3s_pb_b` 0.992 [0.983, 1.001],
4 of 5; `imx226_pb` 0.926 [0.849, 1.095], 3 of 5. No entry is worse; no
interval excludes 1.

**(e) Rigs** (`rtv3s_pb_a`, `rtv3s_pb_b`), ChESS → radius 2: epipolar RMS
0.107 → 0.095 and 0.107 → 0.096 px, signed mean +0.005 ± 0.007 →
+0.004 ± 0.006 and +0.005 ± 0.008 → +0.006 ± 0.007 px; board-length RMS
0.57 → 0.44 and 0.64 → 0.54 %, signed mean −0.009 ± 0.070 →
−0.012 ± 0.070 and −0.013 ± 0.067 → −0.018 ± 0.067 %; rig refit
0.127 → 0.120 and 0.137 → 0.132 px. Every signed mean is within its
standard error of 0: no scale or epipolar bias is detectable for either
localizer.

**(f) Radius against image scale and blur.** The entries form two
clusters. On the Scheimpflug cameras (squares about 30 px, blur σ ≥ 0.9 px)
radius 3 and 4 lower the refit further (×0.67–0.85 against ChESS, radius 2
×0.81–0.94), and on `imx226_pb` (48.7 px, 2.5 px) to ×0.77 and ×0.74, with
its robot-predicted ratio 0.918 and 0.914 against radius 2's 0.926, all
inside the same wide interval. On the sharp rigs (18.6 px, 0.5 px) radius 3
is level with ChESS on the refit and worse on `rtv3s_pb_a`'s robot judge
(1.008 [1.005, 1.012], 0 of 5 folds lower), and radius 4 is worse on every
measure (refit ×1.17–1.19, robot 1.023 [1.016, 1.037], board-length RMS
×1.17). No rule is shown never worse than radius 2: radius 3 loses on the
robot judge for small sharp squares and on `scheimpflug_rig_ref_cam1`'s
split σ fx (3.91 against 3.54), and the large-square cluster has no rig and
only one noise-limited robot judge. A larger radius for squares of 30 px
and more with blur of 1 px and more is a plausible opt-in, not a default.

**(g) Cost.** Detection, median ms per image, uncached, chess / r2 / r3 /
r4: `scheimpflug_rig_ref_cam0` 10 / 10 / 10 / 10, `rtv3s_pb_a`
9 / 8 / 8 / 8, `imx226_pb` 156 / 156 / 154 / 154. The same cost.

**Worse on some measure with radius 2**: corner counts on every entry but
`imx226_pb` (−0.3 to −0.9 %); split σ on `scheimpflug_rig_ref_cam1` (fx,
cy), `scheimpflug_rig_ref_cam2` (fx, cx), `rtv3s_pb_b` (fx) and
`rtv3s_pb_a` (cx); the split hand-eye on `rtv3s_pb_a` and `rtv3s_pb_b`. All
within the split's noise. None is worse on the robot judge, the refit or
the rig measures.

**Verdict for PuzzleBoard.** Radius 2 removes ChESS's lock to the upscaled
grid, lowers the corner noise on all nine entries in every fold and the
rigs' epipolar and board-length RMS, keeps every board and 99.4 % of the
corners, costs the same, and is neutral on the robot-predicted views (no
interval excludes 1). It is less noisy and unlocked; it is not shown more
accurate. Radius 2 stays the radius.

### PuzzleBoard tables

Paired against ChESS, bias-sensitive measures and per entry, as above.

| dataset | localizer | corners | refit | lower in folds (range); views | robot-predicted | lower in folds (range); views |
|---|---|---|---|---|---|---|
| scheimpflug_rig_ref_cam0 | saddle:r2 | common | 0.841 [0.828, 0.853] | 5/5 (0.826–0.859); views 11/11 | – | – |
| scheimpflug_rig_ref_cam0 | saddle:r3 | common | 0.704 [0.688, 0.719] | 5/5 (0.679–0.729); views 11/11 | – | – |
| scheimpflug_rig_ref_cam0 | saddle:r4 | common | 0.666 [0.648, 0.679] | 5/5 (0.636–0.682); views 11/11 | – | – |
| scheimpflug_rig_ref_cam0 | locator | common | 1.484 [1.434, 1.535] | 0/5 (1.415–1.548); views 0/11 | – | – |
| scheimpflug_rig_ref_cam1 | saddle:r2 | common | 0.859 [0.843, 0.887] | 5/5 (0.842–0.913); views 15/15 | – | – |
| scheimpflug_rig_ref_cam1 | saddle:r3 | common | 0.808 [0.783, 0.847] | 5/5 (0.779–0.880); views 15/15 | – | – |
| scheimpflug_rig_ref_cam1 | saddle:r4 | common | 0.836 [0.797, 0.892] | 5/5 (0.786–0.938); views 14/15 | – | – |
| scheimpflug_rig_ref_cam1 | locator | common | 1.928 [1.880, 1.967] | 0/5 (1.837–1.979); views 0/15 | – | – |
| scheimpflug_rig_ref_cam2 | saddle:r2 | common | 0.846 [0.822, 0.872] | 5/5 (0.809–0.883); views 11/11 | – | – |
| scheimpflug_rig_ref_cam2 | saddle:r3 | common | 0.754 [0.718, 0.789] | 5/5 (0.699–0.809); views 11/11 | – | – |
| scheimpflug_rig_ref_cam2 | saddle:r4 | common | 0.743 [0.695, 0.797] | 5/5 (0.676–0.837); views 11/11 | – | – |
| scheimpflug_rig_ref_cam2 | locator | common | 1.964 [1.906, 2.027] | 0/5 (1.865–2.046); views 0/11 | – | – |
| scheimpflug_rig_ref_cam3 | saddle:r2 | common | 0.813 [0.801, 0.823] | 5/5 (0.799–0.830); views 11/11 | – | – |
| scheimpflug_rig_ref_cam3 | saddle:r3 | common | 0.665 [0.651, 0.681] | 5/5 (0.639–0.693); views 11/11 | – | – |
| scheimpflug_rig_ref_cam3 | saddle:r4 | common | 0.646 [0.619, 0.674] | 5/5 (0.607–0.688); views 11/11 | – | – |
| scheimpflug_rig_ref_cam3 | locator | common | 1.649 [1.627, 1.671] | 0/5 (1.618–1.684); views 0/11 | – | – |
| scheimpflug_rig_ref_cam4 | radon | common | 1.604 [1.593, 1.620] | 0/5 (1.590–1.641); views 0/9 | – | – |
| scheimpflug_rig_ref_cam4 | saddle:r2 | common | 0.889 [0.874, 0.906] | 5/5 (0.863–0.911); views 9/9 | – | – |
| scheimpflug_rig_ref_cam4 | saddle:r3 | common | 0.781 [0.758, 0.807] | 5/5 (0.741–0.819); views 9/9 | – | – |
| scheimpflug_rig_ref_cam4 | saddle:r4 | common | 0.809 [0.780, 0.842] | 5/5 (0.755–0.860); views 9/9 | – | – |
| scheimpflug_rig_ref_cam4 | locator | common | 1.604 [1.593, 1.620] | 0/5 (1.590–1.641); views 0/9 | – | – |
| scheimpflug_rig_ref_cam5 | radon | common | 1.604 [1.574, 1.645] | 0/2 (1.574–1.645); views 0/2 | – | – |
| scheimpflug_rig_ref_cam5 | saddle:r2 | common | 0.938 [0.907, 0.959] | 2/2 (0.907–0.959); views 2/2 | – | – |
| scheimpflug_rig_ref_cam5 | saddle:r3 | common | 0.849 [0.835, 0.858] | 2/2 (0.835–0.858); views 2/2 | – | – |
| scheimpflug_rig_ref_cam5 | saddle:r4 | common | 0.834 [0.821, 0.844] | 2/2 (0.821–0.844); views 2/2 | – | – |
| scheimpflug_rig_ref_cam5 | locator | common | 1.604 [1.574, 1.645] | 0/2 (1.574–1.645); views 0/2 | – | – |
| rtv3s_pb_a | radon | common | 0.985 [0.954, 1.016] | 2/5 (0.934–1.032); views 3/8 | 0.995 [0.987, 1.000] | 3/5 (0.981–1.006); views 6/8 |
| rtv3s_pb_a | saddle:r2 | common | 0.925 [0.897, 0.948] | 5/5 (0.885–0.958); views 8/8 | 1.000 [0.999, 1.001] | 4/5 (0.998–1.004); views 6/8 |
| rtv3s_pb_a | saddle:r3 | common | 0.981 [0.950, 1.006] | 4/5 (0.938–1.014); views 4/8 | 1.008 [1.005, 1.012] | 0/5 (1.003–1.017); views 0/8 |
| rtv3s_pb_a | saddle:r4 | common | 1.173 [1.129, 1.233] | 0/5 (1.114–1.356); views 0/8 | 1.023 [1.016, 1.037] | 0/5 (1.014–1.043); views 0/8 |
| rtv3s_pb_a | locator | common | 0.985 [0.954, 1.016] | 2/5 (0.934–1.032); views 3/8 | 0.995 [0.987, 1.000] | 3/5 (0.981–1.006); views 6/8 |
| rtv3s_pb_b | radon | common | 1.008 [0.988, 1.023] | 1/5 (0.975–1.033); views 2/8 | 0.992 [0.983, 1.003] | 3/5 (0.978–1.005); views 6/8 |
| rtv3s_pb_b | saddle:r2 | common | 0.954 [0.937, 0.970] | 5/5 (0.931–0.981); views 8/8 | 0.992 [0.983, 1.001] | 4/5 (0.974–1.003); views 6/8 |
| rtv3s_pb_b | saddle:r3 | common | 1.005 [0.995, 1.016] | 2/5 (0.991–1.020); views 3/8 | 0.993 [0.978, 1.007] | 2/5 (0.957–1.009); views 3/8 |
| rtv3s_pb_b | saddle:r4 | common | 1.188 [1.148, 1.265] | 0/5 (1.110–1.432); views 0/8 | 1.001 [0.984, 1.022] | 2/5 (0.964–1.034); views 2/8 |
| rtv3s_pb_b | locator | common | 1.008 [0.988, 1.023] | 1/5 (0.975–1.033); views 2/8 | 0.992 [0.983, 1.003] | 3/5 (0.978–1.005); views 6/8 |
| imx226_pb | saddle:r2 | common | 0.854 [0.837, 0.865] | 5/5 (0.826–0.865); views 8/8 | 0.926 [0.849, 1.095] | 3/5 (0.776–1.115); views 5/8 |
| imx226_pb | saddle:r3 | common | 0.771 [0.752, 0.793] | 5/5 (0.743–0.815); views 8/8 | 0.918 [0.838, 1.099] | 3/5 (0.722–1.108); views 6/8 |
| imx226_pb | saddle:r4 | common | 0.744 [0.725, 0.762] | 5/5 (0.698–0.788); views 8/8 | 0.914 [0.841, 1.087] | 3/5 (0.731–1.106); views 6/8 |
| imx226_pb | locator | common | 1.957 [1.923, 2.000] | 0/5 (1.900–2.033); views 0/8 | 1.021 [0.966, 1.162] | 1/5 (0.953–1.588); views 1/8 |

| dataset | localizer | pixel lock (own) | ½-px lock | within 0.1 px | epipolar mean px | board length mean % | split σ fx | split σ cx | split σ cy | split hand-eye mdeg / ‰ |
|---|---|---|---|---|---|---|---|---|---|---|
| scheimpflug_rig_ref_cam0 | chess | +0.026 ± 0.009 | -0.023 ± 0.009 | 0.200 | – | – | 6.76 | 3.15 | 0.60 | – |
| scheimpflug_rig_ref_cam0 | saddle:r2 | +0.010 ± 0.009 | -0.012 ± 0.009 | 0.197 | – | – | 4.03 | 1.70 | 0.41 | – |
| scheimpflug_rig_ref_cam0 | saddle:r3 | +0.013 ± 0.009 | -0.007 ± 0.009 | 0.207 | – | – | 3.96 | 1.64 | 0.39 | – |
| scheimpflug_rig_ref_cam0 | saddle:r4 | +0.012 ± 0.009 | +0.001 ± 0.009 | 0.203 | – | – | 3.36 | 1.45 | 0.37 | – |
| scheimpflug_rig_ref_cam1 | chess | +0.006 ± 0.008 | +0.003 ± 0.008 | 0.204 | – | – | 3.07 | 1.02 | 0.49 | – |
| scheimpflug_rig_ref_cam1 | saddle:r2 | +0.006 ± 0.008 | +0.013 ± 0.008 | 0.206 | – | – | 3.54 | 0.95 | 0.52 | – |
| scheimpflug_rig_ref_cam1 | saddle:r3 | +0.003 ± 0.008 | +0.001 ± 0.008 | 0.196 | – | – | 3.91 | 1.30 | 0.50 | – |
| scheimpflug_rig_ref_cam1 | saddle:r4 | +0.001 ± 0.008 | +0.006 ± 0.008 | 0.204 | – | – | 4.36 | 1.57 | 0.50 | – |
| scheimpflug_rig_ref_cam2 | chess | +0.002 ± 0.009 | -0.011 ± 0.009 | 0.197 | – | – | 9.14 | 2.30 | 0.69 | – |
| scheimpflug_rig_ref_cam2 | saddle:r2 | -0.002 ± 0.009 | -0.003 ± 0.009 | 0.199 | – | – | 13.85 | 2.60 | 0.68 | – |
| scheimpflug_rig_ref_cam2 | saddle:r3 | +0.000 ± 0.009 | -0.005 ± 0.009 | 0.193 | – | – | 11.96 | 2.42 | 0.63 | – |
| scheimpflug_rig_ref_cam2 | saddle:r4 | +0.002 ± 0.009 | -0.002 ± 0.009 | 0.194 | – | – | 10.03 | 2.25 | 0.63 | – |
| scheimpflug_rig_ref_cam3 | chess | +0.029 ± 0.010 | -0.012 ± 0.010 | 0.203 | – | – | 4.64 | 1.98 | 0.64 | – |
| scheimpflug_rig_ref_cam3 | saddle:r2 | +0.008 ± 0.010 | -0.001 ± 0.010 | 0.203 | – | – | 4.17 | 1.81 | 0.35 | – |
| scheimpflug_rig_ref_cam3 | saddle:r3 | +0.003 ± 0.010 | -0.013 ± 0.010 | 0.198 | – | – | 3.42 | 1.59 | 0.34 | – |
| scheimpflug_rig_ref_cam3 | saddle:r4 | -0.003 ± 0.010 | -0.005 ± 0.010 | 0.194 | – | – | 2.61 | 1.51 | 0.35 | – |
| scheimpflug_rig_ref_cam4 | chess | -0.003 ± 0.009 | -0.015 ± 0.009 | 0.196 | – | – | 3.44 | 2.75 | 0.91 | – |
| scheimpflug_rig_ref_cam4 | radon | -0.092 ± 0.018 | +0.043 ± 0.018 | 0.186 | – | – | 5.10 | 4.35 | 0.98 | – |
| scheimpflug_rig_ref_cam4 | saddle:r2 | +0.007 ± 0.009 | +0.005 ± 0.009 | 0.202 | – | – | 2.47 | 2.56 | 0.74 | – |
| scheimpflug_rig_ref_cam4 | saddle:r3 | +0.019 ± 0.009 | +0.022 ± 0.009 | 0.216 | – | – | 1.99 | 2.16 | 0.44 | – |
| scheimpflug_rig_ref_cam4 | saddle:r4 | +0.020 ± 0.009 | +0.003 ± 0.009 | 0.208 | – | – | 1.77 | 2.21 | 0.35 | – |
| scheimpflug_rig_ref_cam5 | chess | +0.016 ± 0.009 | -0.003 ± 0.009 | 0.208 | – | – | – | – | – | – |
| scheimpflug_rig_ref_cam5 | radon | -0.099 ± 0.028 | -0.010 ± 0.028 | 0.161 | – | – | – | – | – | – |
| scheimpflug_rig_ref_cam5 | saddle:r2 | +0.005 ± 0.009 | +0.017 ± 0.009 | 0.204 | – | – | – | – | – | – |
| scheimpflug_rig_ref_cam5 | saddle:r3 | +0.012 ± 0.009 | +0.023 ± 0.009 | 0.212 | – | – | – | – | – | – |
| scheimpflug_rig_ref_cam5 | saddle:r4 | +0.014 ± 0.009 | +0.019 ± 0.009 | 0.210 | – | – | – | – | – | – |
| rtv3s_pb_a | chess | +0.014 ± 0.005 | -0.065 ± 0.005 | 0.185 | +0.005 ± 0.007 | -0.009 ± 0.070 | 3.14 | 1.14 | 0.70 | 212.7 / 1.22 |
| rtv3s_pb_a | radon | -0.038 ± 0.006 | -0.011 ± 0.006 | 0.189 | +0.006 ± 0.007 | -0.004 ± 0.067 | 3.16 | 1.20 | 0.71 | 213.4 / 1.22 |
| rtv3s_pb_a | saddle:r2 | +0.008 ± 0.005 | +0.006 ± 0.005 | 0.204 | +0.004 ± 0.006 | -0.012 ± 0.070 | 3.12 | 1.16 | 0.70 | 214.1 / 1.23 |
| rtv3s_pb_a | saddle:r3 | +0.005 ± 0.005 | +0.005 ± 0.005 | 0.202 | +0.004 ± 0.006 | -0.010 ± 0.072 | 3.14 | 1.16 | 0.71 | 218.8 / 1.24 |
| rtv3s_pb_a | saddle:r4 | +0.003 ± 0.005 | +0.004 ± 0.005 | 0.202 | +0.003 ± 0.005 | -0.008 ± 0.073 | 3.16 | 1.15 | 0.71 | 226.1 / 1.30 |
| rtv3s_pb_b | chess | +0.012 ± 0.005 | -0.056 ± 0.005 | 0.189 | +0.005 ± 0.008 | -0.013 ± 0.067 | 2.66 | 1.10 | 0.66 | 187.7 / 1.07 |
| rtv3s_pb_b | radon | -0.042 ± 0.006 | -0.004 ± 0.006 | 0.191 | +0.006 ± 0.007 | -0.019 ± 0.069 | 2.76 | 1.14 | 0.67 | 191.8 / 1.03 |
| rtv3s_pb_b | saddle:r2 | +0.006 ± 0.005 | +0.008 ± 0.005 | 0.204 | +0.006 ± 0.007 | -0.018 ± 0.067 | 2.72 | 1.09 | 0.66 | 192.5 / 1.11 |
| rtv3s_pb_b | saddle:r3 | +0.005 ± 0.005 | +0.007 ± 0.005 | 0.204 | +0.006 ± 0.007 | -0.019 ± 0.066 | 2.74 | 1.14 | 0.68 | 199.4 / 1.15 |
| rtv3s_pb_b | saddle:r4 | +0.006 ± 0.005 | +0.006 ± 0.005 | 0.203 | +0.006 ± 0.007 | -0.015 ± 0.066 | 2.80 | 1.32 | 0.69 | 212.1 / 1.22 |
| imx226_pb | chess | +0.021 ± 0.010 | -0.013 ± 0.010 | 0.202 | – | – | 108.24 | 12.88 | 47.42 | 259.8 / 11.85 |
| imx226_pb | saddle:r2 | +0.001 ± 0.010 | +0.009 ± 0.010 | 0.202 | – | – | 39.22 | 10.53 | 10.81 | 129.9 / 4.55 |
| imx226_pb | saddle:r3 | +0.002 ± 0.010 | +0.005 ± 0.010 | 0.208 | – | – | 27.25 | 11.61 | 8.07 | 146.5 / 3.78 |
| imx226_pb | saddle:r4 | -0.004 ± 0.010 | +0.011 ± 0.010 | 0.201 | – | – | 30.58 | 12.40 | 7.72 | 153.2 / 4.08 |

| dataset | localizer | views | corners own / common | refit own / common | rig refit | robot-predicted | epipolar RMS | board length RMS % | split σ fx |
|---|---|---|---|---|---|---|---|---|---|
| scheimpflug_rig_ref_cam0 | chess | 18/20 | 3196 / 1852 | 0.360 / 0.285 | – | – | – | – | 6.76 |
| scheimpflug_rig_ref_cam0 | radon | no board | | | | | | | |
| scheimpflug_rig_ref_cam0 | saddle:r2 | 18/20 | 3185 / 1852 | 0.328 / 0.240 | – | – | – | – | 4.03 |
| scheimpflug_rig_ref_cam0 | saddle:r3 | 18/20 | 3176 / 1852 | 0.287 / 0.200 | – | – | – | – | 3.96 |
| scheimpflug_rig_ref_cam0 | saddle:r4 | 18/20 | 3165 / 1852 | 0.260 / 0.190 | – | – | – | – | 3.36 |
| scheimpflug_rig_ref_cam0 | locator | 11/20 | 1856 / 1852 | 0.423 / 0.423 | – | – | – | – | 7.91 |
| scheimpflug_rig_ref_cam0 | locator:keep | 18/20 | 3196 / 1852 | 0.430 / 0.423 | – | – | – | – | 7.91 |
| scheimpflug_rig_ref_cam1 | chess | 20/20 | 3535 / 1818 | 0.282 / 0.177 | – | – | – | – | 3.07 |
| scheimpflug_rig_ref_cam1 | radon | no board | | | | | | | |
| scheimpflug_rig_ref_cam1 | saddle:r2 | 20/20 | 3517 / 1818 | 0.245 / 0.152 | – | – | – | – | 3.54 |
| scheimpflug_rig_ref_cam1 | saddle:r3 | 20/20 | 3502 / 1818 | 0.224 / 0.143 | – | – | – | – | 3.91 |
| scheimpflug_rig_ref_cam1 | saddle:r4 | 20/20 | 3490 / 1818 | 0.223 / 0.148 | – | – | – | – | 4.36 |
| scheimpflug_rig_ref_cam1 | locator | 15/20 | 1836 / 1818 | 0.341 / 0.342 | – | – | – | – | 9.75 |
| scheimpflug_rig_ref_cam1 | locator:keep | 20/20 | 3535 / 1818 | 0.358 / 0.342 | – | – | – | – | 9.75 |
| scheimpflug_rig_ref_cam2 | chess | 20/20 | 3150 / 1424 | 0.275 / 0.182 | – | – | – | – | 9.14 |
| scheimpflug_rig_ref_cam2 | radon | no board | | | | | | | |
| scheimpflug_rig_ref_cam2 | saddle:r2 | 20/20 | 3140 / 1424 | 0.240 / 0.154 | – | – | – | – | 13.85 |
| scheimpflug_rig_ref_cam2 | saddle:r3 | 20/20 | 3134 / 1424 | 0.220 / 0.137 | – | – | – | – | 11.96 |
| scheimpflug_rig_ref_cam2 | saddle:r4 | 20/20 | 3123 / 1424 | 0.214 / 0.135 | – | – | – | – | 10.03 |
| scheimpflug_rig_ref_cam2 | locator | 11/20 | 1432 / 1424 | 0.356 / 0.357 | – | – | – | – | 23.16 |
| scheimpflug_rig_ref_cam2 | locator:keep | 20/20 | 3150 / 1424 | 0.350 / 0.357 | – | – | – | – | 23.16 |
| scheimpflug_rig_ref_cam3 | chess | 15/20 | 2628 / 1853 | 0.309 / 0.248 | – | – | – | – | 4.64 |
| scheimpflug_rig_ref_cam3 | radon | no board | | | | | | | |
| scheimpflug_rig_ref_cam3 | saddle:r2 | 15/20 | 2614 / 1853 | 0.268 / 0.202 | – | – | – | – | 4.17 |
| scheimpflug_rig_ref_cam3 | saddle:r3 | 15/20 | 2606 / 1853 | 0.223 / 0.165 | – | – | – | – | 3.42 |
| scheimpflug_rig_ref_cam3 | saddle:r4 | 15/20 | 2598 / 1853 | 0.205 / 0.160 | – | – | – | – | 2.61 |
| scheimpflug_rig_ref_cam3 | locator | 11/20 | 1863 / 1853 | 0.410 / 0.410 | – | – | – | – | 5.18 |
| scheimpflug_rig_ref_cam3 | locator:keep | 15/20 | 2628 / 1853 | 0.417 / 0.410 | – | – | – | – | 5.18 |
| scheimpflug_rig_ref_cam4 | chess | 20/20 | 3041 / 797 | 0.354 / 0.170 | – | – | – | – | 3.44 |
| scheimpflug_rig_ref_cam4 | radon | 9/20 | 799 / 797 | 0.272 / 0.272 | – | – | – | – | 5.10 |
| scheimpflug_rig_ref_cam4 | saddle:r2 | 20/20 | 3033 / 797 | 0.332 / 0.151 | – | – | – | – | 2.47 |
| scheimpflug_rig_ref_cam4 | saddle:r3 | 20/20 | 3014 / 797 | 0.276 / 0.132 | – | – | – | – | 1.99 |
| scheimpflug_rig_ref_cam4 | saddle:r4 | 20/20 | 3010 / 797 | 0.247 / 0.137 | – | – | – | – | 1.77 |
| scheimpflug_rig_ref_cam4 | locator | 12/20 | 1717 / 797 | 0.472 / 0.272 | – | – | – | – | 5.10 |
| scheimpflug_rig_ref_cam4 | locator:keep | 20/20 | 3042 / 797 | 0.454 / 0.272 | – | – | – | – | 5.10 |
| scheimpflug_rig_ref_cam5 | chess | 19/20 | 3297 / 300 | 0.321 / 0.179 | – | – | – | – | – |
| scheimpflug_rig_ref_cam5 | radon | 4/20 | 301 / 300 | 0.292 / 0.288 | – | – | – | – | – |
| scheimpflug_rig_ref_cam5 | saddle:r2 | 19/20 | 3278 / 300 | 0.303 / 0.168 | – | – | – | – | – |
| scheimpflug_rig_ref_cam5 | saddle:r3 | 19/20 | 3266 / 300 | 0.261 / 0.152 | – | – | – | – | – |
| scheimpflug_rig_ref_cam5 | saddle:r4 | 19/20 | 3257 / 300 | 0.238 / 0.150 | – | – | – | – | – |
| scheimpflug_rig_ref_cam5 | locator | 16/20 | 1871 / 300 | 0.415 / 0.288 | – | – | – | – | – |
| scheimpflug_rig_ref_cam5 | locator:keep | 19/20 | 3297 / 300 | 0.402 / 0.288 | – | – | – | – | – |
| rtv3s_pb_a | chess | 8/8 | 9191 / 7594 | 0.112 / 0.102 | 0.127 | 0.498 | 0.107 | 0.57 | 3.14 |
| rtv3s_pb_a | radon | 8/8 | 7714 / 7594 | 0.102 / 0.101 | 0.125 | 0.503 | 0.103 | 0.51 | 3.16 |
| rtv3s_pb_a | saddle:r2 | 8/8 | 9107 / 7594 | 0.105 / 0.095 | 0.120 | 0.498 | 0.095 | 0.44 | 3.12 |
| rtv3s_pb_a | saddle:r3 | 8/8 | 9044 / 7594 | 0.111 / 0.100 | 0.125 | 0.502 | 0.098 | 0.47 | 3.14 |
| rtv3s_pb_a | saddle:r4 | 8/8 | 8992 / 7594 | 0.133 / 0.120 | 0.142 | 0.510 | 0.115 | 0.65 | 3.16 |
| rtv3s_pb_a | locator | 8/8 | 9142 / 7594 | 0.111 / 0.101 | 0.125 | 0.494 | 0.103 | 0.51 | 3.16 |
| rtv3s_pb_a | locator:keep | 8/8 | 9191 / 7594 | 0.112 / 0.101 | 0.125 | 0.495 | 0.103 | 0.51 | 3.16 |
| rtv3s_pb_b | chess | 8/8 | 9333 / 7637 | 0.126 / 0.115 | 0.137 | 0.488 | 0.107 | 0.64 | 2.66 |
| rtv3s_pb_b | radon | 8/8 | 7783 / 7637 | 0.117 / 0.116 | 0.137 | 0.488 | 0.104 | 0.61 | 2.76 |
| rtv3s_pb_b | saddle:r2 | 8/8 | 9263 / 7637 | 0.122 / 0.110 | 0.132 | 0.485 | 0.096 | 0.54 | 2.72 |
| rtv3s_pb_b | saddle:r3 | 8/8 | 9176 / 7637 | 0.129 / 0.116 | 0.137 | 0.487 | 0.099 | 0.57 | 2.74 |
| rtv3s_pb_b | saddle:r4 | 8/8 | 9105 / 7637 | 0.153 / 0.137 | 0.156 | 0.491 | 0.122 | 0.77 | 2.80 |
| rtv3s_pb_b | locator | 8/8 | 9264 / 7637 | 0.128 / 0.116 | 0.137 | 0.483 | 0.104 | 0.61 | 2.76 |
| rtv3s_pb_b | locator:keep | 8/8 | 9333 / 7637 | 0.129 / 0.116 | 0.137 | 0.483 | 0.104 | 0.61 | 2.76 |
| imx226_pb | chess | 8/8 | 2420 / 1901 | 0.215 / 0.197 | – | 1.481 | – | – | 108.24 |
| imx226_pb | radon | no board | | | | | | | |
| imx226_pb | saddle:r2 | 8/8 | 2420 / 1901 | 0.188 / 0.168 | – | 1.418 | – | – | 39.22 |
| imx226_pb | saddle:r3 | 8/8 | 2420 / 1901 | 0.165 / 0.152 | – | 1.378 | – | – | 27.25 |
| imx226_pb | saddle:r4 | 8/8 | 2420 / 1901 | 0.158 / 0.146 | – | 1.397 | – | – | 30.58 |
| imx226_pb | locator | 8/8 | 1901 / 1901 | 0.385 / 0.385 | – | 1.340 | – | – | 69.93 |
| imx226_pb | locator:keep | 8/8 | 2420 / 1901 | 0.410 / 0.385 | – | 1.453 | – | – | 69.93 |

Against image scale and blur (medians over the held-out corners; ratios to `chess`, common corners):

| dataset | square px | blur σ px | radon refit / robot | saddle:r2 refit / robot | saddle:r3 refit / robot | saddle:r4 refit / robot | locator refit / robot | locator:keep refit / robot |
|---|---|---|---|---|---|---|---|---|
| scheimpflug_rig_ref_cam0 | 29.5 | 1.26 | – | 0.841 / – | 0.704 / – | 0.666 / – | 1.484 / – | 1.484 / – |
| scheimpflug_rig_ref_cam1 | 30.1 | 1.13 | – | 0.859 / – | 0.808 / – | 0.836 / – | 1.928 / – | 1.928 / – |
| scheimpflug_rig_ref_cam2 | 29.9 | 1.08 | – | 0.846 / – | 0.754 / – | 0.743 / – | 1.964 / – | 1.964 / – |
| scheimpflug_rig_ref_cam3 | 29.6 | 1.25 | – | 0.813 / – | 0.665 / – | 0.646 / – | 1.649 / – | 1.649 / – |
| scheimpflug_rig_ref_cam4 | 29.3 | 0.96 | 1.604 / – | 0.889 / – | 0.781 / – | 0.809 / – | 1.604 / – | 1.604 / – |
| scheimpflug_rig_ref_cam5 | 29.8 | 0.89 | 1.604 / – | 0.938 / – | 0.849 / – | 0.834 / – | 1.604 / – | 1.604 / – |
| rtv3s_pb_a | 18.7 | 0.50 | 0.985 / 0.995 | 0.925 / 1.000 | 0.981 / 1.008 | 1.173 / 1.023 | 0.985 / 0.995 | 0.985 / 0.995 |
| rtv3s_pb_b | 18.5 | 0.54 | 1.008 / 0.992 | 0.954 / 0.992 | 1.005 / 0.993 | 1.188 / 1.001 | 1.008 / 0.992 | 1.008 / 0.992 |
| imx226_pb | 48.7 | 2.46 | – | 0.854 / 0.926 | 0.771 / 0.918 | 0.744 / 0.914 | 1.957 / 1.021 | 1.957 / 1.021 |

## Residual structure

Refit RMS px pooled over the datasets of a kind, on the common corners
(from the first run of this study; Radon's PuzzleBoard bins are over the
datasets where it finds the board, so they are not comparable). Blur is
ChESS's own measure at the corner; ChArUco has no blur pass.

| kind | bin | corners | chess | radon | saddle:r2 | saddle:r4 |
|---|---|---|---|---|---|---|
| chessboard | blur 0–1 px | 26679 | 0.183 | 0.155 | 0.138 | 0.140 |
| chessboard | blur 1–2 px | 1077 | 0.192 | 0.189 | 0.167 | 0.168 |
| PuzzleBoard | blur 0–1 px | 18184 | 0.127 | (0.115) | 0.116 | 0.132 |
| PuzzleBoard | blur 1–2 px | 4199 | 0.212 | (0.321) | 0.175 | 0.157 |
| PuzzleBoard | blur 2–3 px | 2327 | 0.258 | lost | 0.220 | 0.164 |
| chessboard | 10–20 px/square | 4256 | 0.257 | 0.111 | 0.102 | 0.114 |
| chessboard | 20–40 px/square | 23823 | 0.171 | 0.160 | 0.143 | 0.145 |
| chessboard | ≥ 40 px/square | 3418 | 0.269 | 0.177 | 0.173 | 0.172 |
| PuzzleBoard | 10–20 px/square | 12986 | 0.104 | (0.103) | 0.097 | 0.125 |
| PuzzleBoard | 20–40 px/square | 9874 | 0.206 | (0.188) | 0.176 | 0.155 |
| chessboard | obliquity 35–50° | 271 | 0.269 | 0.217 | 0.211 | 0.204 |
| ChArUco | obliquity ≥ 50° | 1189 | 0.342 | 0.321 | 0.309 | 0.309 |

- The saddle point's refit residual is lower than ChESS's in every blur,
  scale, obliquity and radial bin with more than 100 corners, for every
  kind. On the PuzzleBoards radius 4 overtakes radius 2 above 1 px of blur
  and loses below it and on small squares.
- No localizer shows a radial trend: the mean signed radial residual is
  within ±0.04 px in every radial quarter of every dataset, the same for
  ChESS and the saddle point.

## Cost

Detection, median ms per image over 6 images and 2 interleaved rounds, no
cache (`diagnose localizer-timing`). The machine was shared and heavily
loaded; read ratios, not absolute times.

| dataset | chess | radon | saddle:r2 | saddle:r4 | locator |
|---|---|---|---|---|---|
| `kuka_1` | 298 | 747 | 274 | 243 | 863 |
| `stereo_rig` | 59 | 166 | 30 | 42 | 175 |
| DS8 | 47 | 210 | 32 | 54 | 254 |
| `opencv_stereo` | 7 | 71 | 17 | 15 | 66 |
| `stereo_charuco` | 217 | 935 | 144 | 148 | 806 |
| `scheimpflug_rig` | 52 | 137 | 44 | 57 | 172 |
| `scheimpflug_rig_ref_cam0` | 83 | 109 | 82 | 61 | 218 |
| `rtv3s_pb_a` | 48 | 81 | 49 | 38 | 169 |
| `imx226_pb` | 627 | 2390 | 635 | 632 | 3818 |

The saddle point is within the noise of ChESS (it fits a 5 × 5 patch per
corner; the 640 × 480 `opencv_stereo` shows the fixed cost, +10 ms). Radon
costs 1.3–10×, the locator 2.6–9× (it runs both detections).

## Robustness

- **Lost boards**: the saddle point never loses a view or a board (it
  keeps ChESS's position where it rejects). On `opencv_stereo` it gains one
  view: the right image of view 7 had its board labelled one cell off with
  ChESS's positions (36 corners inside the declared board, 19 outside) and
  was dropped; with the saddle point's positions all 54 label inside it.
  The refiner adds no corner, but a detection can appear on a view that had
  none. Radon loses 2 of 13 views on `opencv_stereo`, every board on
  `scheimpflug_rig`, and the PuzzleBoard on `scheimpflug_rig_ref_cam0`–`3`
  and `imx226_pb`. The locator (`drop`) loses 23–61 % of the ChArUco and
  21–55 % of the low-resolution PuzzleBoard corners.
- **Radius sensitivity**: radius 2 is within 1 % of ChESS or better on
  every dataset's refit, and better by 4–38 % on every chessboard and
  PuzzleBoard; radius 4 is worse than ChESS on both sharp PuzzleBoard rigs.

## Synthetic, with truth (supporting only)

`diagnose localizer-synthetic` renders a 7 × 9 inner-corner chessboard
(4 × 4 supersampling, Gaussian blur, gray 40/210, noise σ 2 grey levels),
6 images per cell, and scores each corner against its exact position (RMS
about the image's mean offset, px; found share when under 95 %). Rendered
images do not carry a real lens's PSF, sensor or demosaicking: these numbers
show what a localizer can do, not which wins on a camera.

| square px | blur σ px | chess | radon | saddle:r2 | saddle:r3 | saddle:r4 |
|---|---|---|---|---|---|---|
| 6 | 0.5 | 0.082 | 0.051 | 0.018 | 0.017 | 0.030 |
| 6 | 2 | 0.165 | 0.198 | 0.067 | 0.132 | 0.363 |
| 9 | 1 | 0.124 | 0.047 | 0.021 | 0.018 | 0.017 |
| 9 | 3 | 0.106 | 0.597 | 0.082 | 0.076 | 0.117 |
| 14 | 2 | 0.053 | 0.202 | 0.037 | 0.027 | 0.023 |
| 24 | 0.5 | 0.142 | 0.051 | 0.018 | 0.017 | 0.016 |
| 24 | 3 | 0.054 | 0.683 | 0.068 | 0.041 | 0.029 |
| 14, tilt 50° | 1 | 0.110 | 0.081 | 0.027 | 0.021 | 0.037 |
| 24, tilt 50° | 3 | 0.055 | 0.722 (90 %) | 0.070 | 0.044 | 0.037 |

Sharp: the saddle point 0.02 px, Radon 0.05, ChESS 0.08–0.14. Blurred
(σ 2–3 px): Radon degrades to 0.2–0.7 px, the saddle point to 0.04–0.17 at
radius 2; radius 4 wins on large squares and fails at 6 px squares. The
locator follows Radon. Synthetic boards say nothing about a real detector's
bias; they show the same ordering as the real data's noise measures.

## Decision (2026-12-13)

The owner decided to apply the new default in 1.x ("override the project
rule. Stay on 1.x and apply new defaults"), for chessboards and, the same
day, for PuzzleBoards ("switch puzzleboard to saddle point default"). It
ships in the 1.4.0 minor as an owner-approved exception to AGENTS.md §8,
which makes a default that moves numbers a major; §8 itself is unchanged.
The PR carries the `semver-break-accepted` label and the CHANGELOG lists
the change under "Changed defaults (results move)".

This is a decision, not a conclusion of the study. The study supports the
saddle point as a less noisy corner estimate without the centre of mass's
pixel locking, at the same cost and robustness; it does not show that the
calibrated parameters are more accurate, and its one external judge (a
robot's prediction of held-out views) is neutral to slightly negative on
chessboards. The open evidence item stays open (backlog
DETECT-CORNER-DEFAULT).

- **Chessboard and PuzzleBoard, ChESS strategy**: an omitted `refiner` is
  `{ saddle_point = {} }` at its default tuning (radius 2); for a
  PuzzleBoard it is scaled for the 2× upscaled copy
  (`saddle_point_for_upscale`) exactly as an explicit one. The chessboard
  detector's output revision goes 2 → 3 and the PuzzleBoard's 1 → 2, so
  detection caches re-key themselves.
- **Opt-out**: `refiner = { center_of_mass = {} }` (refused under the Radon
  strategy). On `kuka_1` it reproduces the 14,280 corners frozen before the
  change bit for bit; a unit test pins it to `detect_chessboard` with no
  refiner.
- **Unchanged**: ChArUco (no basis: one rig gains, one is neutral), the
  Radon strategy, ring grids.

### Re-freeze: the public suite (chessboards)

Old → new, from `calib-bench suite freeze` + `bless`. Before the bless,
`suite check` put every change within 1.7 σ of the old reference; the
intrinsics move within 1.4 σ.

| entry | features | mean reprojection px | fx per camera, px: change (σ of old) |
|---|---|---|---|
| `kuka_1` | 14280 → 14280 | 0.1347 → 0.1237 (−8 %) | +0.11 (+0.2σ) |
| `stereo_left` | 1540 → 1540 | 0.2339 → 0.1408 (−40 %) | +3.13 (+0.4σ) |
| `stereo_right` | 1540 → 1540 | 0.2442 → 0.1413 (−42 %) | −4.90 (−0.6σ) |
| `stereo_rig` | 3080 → 3080 | 0.2461 → 0.1510 (−39 %) | −0.34 (−0.1σ), −1.14 (−0.3σ) |
| `ds8` | 13440 → 13440 | 0.2581 → 0.2024 (−22 %) | −0.02, +0.29, −0.55 (all ≤ 0.1σ) |
| `opencv_stereo` | 1350 → 1404 | 0.2031 → 0.1703 (−16 %) | −0.47 (−0.6σ), −0.49 (−0.6σ) |

cx and cy move by at most 1.33 px (`stereo_left`, +0.8σ) and 1.35σ
(`kuka_1` cx, −0.53 px). The lower reprojection error is the lower corner
scatter, not evidence of better parameters. The suite's `view_scatter`
(how many times the parameters' variance across views, by leaving one out,
exceeds what the residual noise predicts) rises as the per-corner noise
falls (`stereo_left` 3.8 → 8.3, `stereo_right` 4.9 → 10.6, `stereo_rig`
3.7 → 7.7, DS8 37 → 53, `kuka_1` 2.8 → 3.2) while the stated σ, which it
scales, barely moves: the view-correlated error that limits the
parameters is unchanged; only the noise under it fell.

- **The 4.9 px fx move is `stereo_right`** (724.77 → 719.87 px): one camera
  calibrated alone from 20 views with little perspective, whose fx has
  σ = 8.5 px, so the move is 0.6 σ; in the jointly calibrated
  `stereo_rig`, the same images move that camera's fx by −1.14 px. It is
  noise in a poorly determined parameter, neither an improvement nor a
  warning.
- **`opencv_stereo` gains 54 features: one whole view.** View 7's right
  image (`right07.jpg`) had no board with ChESS's centre of mass: the
  board was labelled one cell off (36 corners inside the declared 6 × 9
  board, 19 outside). The board assembler works on the refined positions,
  and with the saddle point all 54 corners label inside the board. A plain
  chessboard view enters a calibration only when it spans the whole board,
  so the 36-corner detection was dropped and the 54-corner one is kept.
  The refiner adds no corner; a detection can appear on a view that had
  none.

### Re-freeze: PuzzleBoards (private, aggregates)

`calib-bench diagnose localizer --variants chess,default --splits 4
--no-blur --no-common` on every PuzzleBoard entry (`chess` = the old
default, `default` = the new): corner counts, the in-sample and the 5-fold
refit RMS, and each camera's intrinsics move in px and in σ of the old
estimate (the calibration's reported covariance). The committed baselines
`rtv3s_pb_a_cam0`–`2` are re-frozen (`calib-bench accept
--freeze-baselines`); the other entries have none.

| entry | features | in-sample RMS px | refit RMS px | Δfx px (σ of old) | Δcx px (σ) | Δcy px (σ) |
|---|---|---|---|---|---|---|
| `rtv3s_pb_a_cam0` | 3343 → 3315 | 0.0667 → 0.0634 (-5 %) | 0.0676 → 0.0641 (-5 %) | -0.02 (-0.0σ) | -0.15 (-0.4σ) | -0.04 (-0.1σ) |
| `rtv3s_pb_a_cam1` | 2863 → 2826 | 0.0618 → 0.0467 (-24 %) | 0.0631 → 0.0482 (-24 %) | -0.04 (-0.1σ) | +0.07 (+0.2σ) | -0.05 (-0.1σ) |
| `rtv3s_pb_a_cam2` | 2985 → 2966 | 0.0691 → 0.0523 (-24 %) | 0.0705 → 0.0541 (-23 %) | -0.14 (-0.2σ) | +0.04 (+0.1σ) | +0.02 (+0.1σ) |
| `rtv3s_pb_b_cam0` | 3376 → 3348 | 0.0878 → 0.0884 (+1 %) | 0.0883 → 0.0890 (+1 %) | +0.01 (+0.0σ) | +0.05 (+0.2σ) | +0.01 (+0.0σ) |
| `rtv3s_pb_b_cam1` | 2878 → 2858 | 0.0773 → 0.0687 (-11 %) | 0.0781 → 0.0694 (-11 %) | -0.01 (-0.0σ) | -0.01 (-0.0σ) | +0.03 (+0.1σ) |
| `rtv3s_pb_b_cam2` | 3079 → 3057 | 0.0924 → 0.0806 (-13 %) | 0.0944 → 0.0827 (-12 %) | +0.05 (+0.1σ) | -0.05 (-0.1σ) | -0.21 (-0.3σ) |
| `imx226_pb_cam0` | 2420 → 2420 | 0.2106 → 0.1857 (-12 %) | 0.2161 → 0.1888 (-13 %) | -8.66 (-0.1σ) | -5.27 (-0.4σ) | -17.49 (-0.6σ) |
| `scheimpflug_rig_ref_cam0` | 3196 → 3185 | 0.3588 → 0.3277 (-9 %) | 0.3600 → 0.3282 (-9 %) | -0.53 (-0.2σ) | +0.41 (+0.3σ) | +1.45 (+1.8σ) |
| `scheimpflug_rig_ref_cam1` | 3535 → 3517 | 0.2811 → 0.2439 (-13 %) | 0.2821 → 0.2447 (-13 %) | -0.64 (-0.3σ) | -0.38 (-0.4σ) | -0.35 (-0.5σ) |
| `scheimpflug_rig_ref_cam2` | 3150 → 3140 | 0.2737 → 0.2383 (-13 %) | 0.2748 → 0.2396 (-13 %) | -0.88 (-0.4σ) | -0.75 (-0.7σ) | -0.59 (-1.0σ) |
| `scheimpflug_rig_ref_cam3` | 2628 → 2614 | 0.3086 → 0.2672 (-13 %) | 0.3093 → 0.2678 (-13 %) | -0.81 (-0.4σ) | +0.56 (+0.6σ) | +0.54 (+0.8σ) |
| `scheimpflug_rig_ref_cam4` | 3041 → 3033 | 0.3535 → 0.3310 (-6 %) | 0.3543 → 0.3316 (-6 %) | -1.42 (-0.7σ) | +1.26 (+1.1σ) | +1.13 (+1.8σ) |
| `scheimpflug_rig_ref_cam5` | 3297 → 3278 | 0.3207 → 0.3026 (-6 %) | 0.3213 → 0.3033 (-6 %) | -0.43 (-0.2σ) | +1.07 (+1.0σ) | +0.94 (+1.4σ) |
| `rtv3s_pb_a` | 9191 → 9107 | 0.1091 → 0.1022 (-6 %) | 0.1119 → 0.1049 (-6 %) | -0.18 (-0.2σ), -0.06 (-0.1σ), +0.08 (+0.1σ) | -0.19 (-0.2σ), +0.12 (+0.1σ), +0.02 (+0.0σ) | +0.02 (+0.0σ), +0.02 (+0.0σ), -0.09 (-0.1σ) |
| `rtv3s_pb_b` | 9333 → 9263 | 0.1243 → 0.1196 (-4 %) | 0.1265 → 0.1219 (-4 %) | -0.25 (-0.3σ), -0.04 (-0.0σ), +0.05 (+0.1σ) | +0.06 (+0.1σ), -0.03 (-0.0σ), -0.17 (-0.2σ) | +0.12 (+0.2σ), +0.03 (+0.0σ), -0.18 (-0.3σ) |
| `imx226_pb` | 2420 → 2420 | 0.2106 → 0.1857 (-12 %) | 0.2149 → 0.1879 (-13 %) | -4.56 (-0.2σ) | -4.92 (-0.6σ) | -16.65 (-1.1σ) |

The re-frozen baselines (worst per-camera mean against the 0.12 px gate):

| baseline | residuals | mean px | RMS px | p95 px | max px |
|---|---|---|---|---|---|
| `rtv3s_pb_a_cam0` | 3343 → 3315 | 0.0563 → 0.0544 | 0.0667 → 0.0634 | 0.121 → 0.115 | 0.52 → 0.28 |
| `rtv3s_pb_a_cam1` | 2863 → 2826 | 0.0521 → 0.0398 | 0.0618 → 0.0467 | 0.110 → 0.085 | 0.41 → 0.32 |
| `rtv3s_pb_a_cam2` | 2985 → 2966 | 0.0562 → 0.0444 | 0.0691 → 0.0523 | 0.117 → 0.096 | 0.82 → 0.30 |

- **Worse on a reported metric**: `rtv3s_pb_b_cam0`, in-sample and refit
  RMS +0.7 % (0.0878 → 0.0884, 0.0883 → 0.0890 px). The datasets worse on
  a study measure (split halves, corner counts) are listed in the
  PuzzleBoard section.
- **Fewer corners on every entry but `imx226_pb`**, 0.3–1.3 %. The lost
  corners lie on the edge of the visible board: in four `rtv3s_pb_a_cam0`
  views inspected, 3–8 corners per view, each on the outermost labelled
  row or column or next to it, where the saddle fit's patch (9 × 9 px on
  the upscaled copy) reaches past the decoded squares and the moved corner
  no longer links into the grid. No corner inside the board was lost in
  those views, and no entry loses a view.
- **Largest moves**: `imx226_pb`'s cy by −17 px (−0.6σ as a planar
  calibration, −1.1σ in the hand-eye one); the six Scheimpflug cameras'
  principal points by up to 1.8σ.

## What a default change means for users

**Results move.** Every calibration from images of a target whose default
changes: corner positions by ~0.1 px, the reprojection RMS down, the
intrinsics within their stated uncertainty. Observations given as corners,
not images, do not move.

**Semver.** AGENTS.md §8:

> **SemVer from 1.0** — a release that breaks the public API, a JSON
> schema or the meaning of a result is a major; an additive one a minor; a
> fix a patch.

> **The API is frozen from 1.0.** Design a change to land additively ... A
> design that needs a break (a facade path, a signature, a schema version,
> the meaning of a result, a default that moves numbers) says so first,
> with what the break buys and the additive alternative, and waits for a
> major release.

> Through the rc series a default may still move numbers (the CHANGELOG
> says so); from 1.0.0 that waits for a major.

An absent `refiner` meaning the saddle point instead of ChESS's centre of
mass is a default that moves numbers: a 2.0 change, unless the owner
decides otherwise, which the owner did for chessboards and PuzzleBoards
(Decision, above). What it buys: corners without the centre of mass's
pixel locking, with less scatter, for every user who never sets the
refiner; not, on this evidence, more accurate parameters. The additive
alternative for 1.x:

1. a `center_of_mass` refiner variant (`CornerRefinerSpec` and the
   detector's `CornerRefiner` are `#[non_exhaustive]`, so a minor), so the
   current behaviour can be named explicitly and kept across a flip;
2. the book and the Python docs recommend `refiner = { saddle_point = {} }`
   for real images;
3. the default flips in 2.0, with the CHANGELOG saying results move.

The decision keeps item 1 and applies the flip in 1.4.0 instead of 2.0.

**Caches.** The detection cache key covers the image, the serialized
detector config, the detector crate's release and each detector's output
revision. A default applied inside the detector leaves the serialized
config unchanged, so a flip bumps that detector's output revision: no
entry detected with ChESS's centre of mass is reused.

**Baselines.** The public suite's chessboard observations
(`regression/observations/{kuka_1,ds8,opencv_stereo,stereo_*}.json`) are
frozen from images by `calib-bench suite freeze`, and the weekly image job
flags drift: they and the suite results re-freeze in the same change. Of
the 27 private fit baselines (`crates/vision-calibration-bench/baselines/`)
none is a chessboard; a PuzzleBoard flip re-freezes `rtv3s_pb_a_cam0`–`2`
and a ChArUco flip `stereo_charuco` (`calib-bench accept
--freeze-baselines`, in a reviewed PR). The `semver-rc` CI job needs the
`semver-break-accepted` label.

## What stays when the study ends

AGENTS.md §6 ("Studies end"): the harness is scaffolding. When the default
question is settled (the change that flips a default, or decides not to,
is merged), the PR that closes the study keeps:

- this note;
- the pinned tests: `chessboard::tests::the_centre_of_mass_locks_to_the_pixel_grid_and_the_saddle_point_does_not`
  (the truth-free finding, on a rendered board moved by eighths of a
  pixel) in `vision-calibration-detect`, and the localizer study's unit
  tests of its statistics, which go with the code they test;
- the pixel-lock check, as a statistic of the bench (`localizer::lock`,
  moved out of the study module) that a detector change can be checked
  against without a truth.

and deletes `localizer::{data, eval, fit, geometry, paired, pose, report,
stats, synth, timing, variant}` with their `diagnose localizer*`
subcommands. Until then the harness stays so the numbers above can be
rerun: the open evidence item (a capture with a truth, backlog
DETECT-CORNER-DEFAULT) needs it.

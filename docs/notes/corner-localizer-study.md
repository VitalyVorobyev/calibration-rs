# Corner-localizer default study

Which corner localizer should a chess-corner target (chessboard, ChArUco,
PuzzleBoard) use by default on real images? No dataset here has a ground
truth for corner positions. The study therefore separates what a localizer
does to the corners' noise from what it does to their bias, and lists the
one judge with an external reference (a robot's prediction of held-out
views) on its own. The numbers here are those of the four public chessboard
datasets and of rendered boards. ChArUco and PuzzleBoard were measured on
private captures only; those results are not published and are stated in words.
From 2.0 ChArUco takes the saddle point too, except with `upscale_2x`; the
rendered-board tables behind that are in the book's migration and detection
chapters. Measured 2026-12-13 on calibration-rs 1.3.0, with the study tooling
at the commit that last changes this note.

## Answer

| target | what the saddle point does against ChESS's centre of mass | default from 1.4.0 |
|---|---|---|
| chessboard | removes a measurable pixel lock; corner scatter −27 %; parameter scatter not lower (split σ fx ×1.07); robot judge 1.03 (`kuka_1` worse in every fold, DS8 neutral) | saddle point, radius 2 (owner's decision) |
| PuzzleBoard | removes the lock to the 2× upscale's pixel grid; lowers the corner scatter; robot judge neutral (private captures) | saddle point, radius 2 (owner's decision) |
| ChArUco | little change in the corner scatter; robot judge neutral (private captures) | unchanged: ChESS's centre of mass |

- **Pixel locking: the reason that does not depend on a fit.** ChESS's
  centre of mass pulls corners toward pixel centres. The mean of
  `cos(2π·frac)` over the detected coordinates, which is 0 for an unbiased
  localizer, is +0.078 ± 0.004 on `kuka_1`, +0.119 ± 0.004 on DS8 and
  +0.190 ± 0.009 on `stereo_rig` with ChESS, and +0.007, +0.008 and +0.023
  with the saddle point. On PuzzleBoards, where corners are found on a
  2× upscaled copy, ChESS locks to that copy's pixel grid instead; the
  saddle point does not. A rendered board moved by eighths of a pixel shows
  the same lag (0.025 px RMS for the centre of mass, 0.003 for the saddle
  point), pinned by a unit test.
- **Less noise, which is not accuracy.** On the corners every localizer
  found, the saddle point lowers the chessboards' refit residual (−27 %,
  geometric mean), the epipolar RMS (−27 %) and the RMS of triangulated
  board lengths against the printed square (−41 %). The private ChArUco and
  PuzzleBoard captures move the same way, by less. These fall whenever the
  corners scatter less about *some* model: a bias shared across views is
  absorbed by the camera and the poses and does not show. The refit residual
  equals the in-sample residual to four digits on `kuka_1`; it is a noise
  measure.
- **Bias-sensitive measures barely separate the localizers.** The signed
  epipolar mean is within its standard error of 0 on every public rig for
  every localizer. The signed board-length error is within its standard
  error of 0 except on DS8, where ChESS's triangulated lengths are
  1.72 ± 0.23 % long and the saddle point's 0.49 ± 0.23 % (Radon
  0.55 ± 0.23 %). DS8 is the one dataset where a bias measure separates
  them, and it favours the saddle point.
- **Parameter scatter does not fall on chessboards.** The split-half σ of
  fx is ×1.07 (geometric mean over the four chessboards; `kuka_1`
  0.65 → 0.79 px, DS8 7.17 → 9.56 px), and `kuka_1`'s split hand-eye
  rotation 59.5 → 68.4 mdeg. In the public suite the `view_scatter` factor
  (how many times the parameters' variance across views, by leaving one
  out, exceeds what the residual noise predicts) rises as the per-corner
  noise falls (`stereo_left` 3.8 → 8.3, `stereo_right` 4.9 → 10.6, DS8
  37 → 53, `kuka_1` 2.8 → 3.2), while the stated σ, which it scales,
  barely moves: the view-correlated error that limits the parameters is
  unchanged; only the noise under it fell. On the private PuzzleBoards the
  split σ of fx fell on average, not on every camera.
- **The robot judge is neutral to slightly negative on chessboards.**
  `kuka_1`: robot-predicted views 1.043 [1.030, 1.052] against ChESS, worse
  in all 5 folds (1.017–1.054); every other localizer is also worse there
  (Radon 1.030, radius 4 1.031). DS8: 1.012 [0.997, 1.033], lower in 2 of
  5 folds. The private PuzzleBoards are neutral. The robot's own pose error
  dominates it (2.3–2.8 px against 0.1–0.2 px of corner residual), so it
  resolves a localizer only through what the localizer does to the camera
  and the hand-eye.
- **The Radon strategy** comes close to the saddle point on `stereo_rig`
  and DS8, is worse than ChESS on `kuka_1` and loses 2 of 13 views on
  `opencv_stereo`; it is 2.5–10× slower and degrades fastest with blur. On
  private ChArUco and PuzzleBoard captures it loses many corners and often
  the whole board. **ChESS located by Radon** (`locator`) takes Radon's
  positions, and with `drop` Radon's losses too.
- **Radius**: 2 is the robust choice; no rule for a larger one is shown
  never worse (PuzzleBoard section).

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
   own pose error dominates it, so it resolves a localizer only through what
   the localizer does to the camera and the hand-eye; it is the only judge
   here with an external reference.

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

Public entries: `kuka_1` and `stereo_rig` read their images from `data/`
(fetched as the suite's `fetch` tables say); `opencv_stereo` and DS8 from
`calib-bench suite fetch` into `target/suite-images` (DS8 is the original
TIFF/JPEG capture; the measurements of an earlier draft used a lossless PNG
copy and gave the same corners). An entry of a private registry is named the
same way.

```bash
cb() { cargo run --release -p vision-calibration-bench --features "tier-b laser" \
  --bin calib-bench -- "$@"; }
cb suite fetch --only opencv_stereo,ds8
cb diagnose localizer --splits 16 --dataset kuka_1 --out kuka.json
cb diagnose localizer --splits 8 --dataset stereo_rig --out a.json
cb diagnose localizer --splits 8 --images target/suite-images --dataset opencv_stereo,ds8 --out b.json
cb diagnose localizer-report --md tables.md --input kuka.json,a.json,b.json
cb diagnose localizer-timing --dataset kuka_1,stereo_rig --count 6 --rounds 2
cb diagnose localizer-synthetic --out synth.json
```

The residual structure and cost tables are condensed from the report's
per-entry sections and from `localizer-timing`. Defaults: the seven localizers above but
`default`, `--folds 5 --splits 10 --seed 1`. The machine was heavily loaded
throughout: wall times are only good as ratios.

## Results

`diagnose localizer-report` prints every table below from the rerun's JSON
files. The paired and bias tables omit `locator:keep` where it repeats
`locator`, and the bias table shows ChESS, Radon and radius 2; the report has
every row. All tables are for the four public chessboard datasets.

### Summary: ratio to ChESS, geometric mean over entries

On the common corners, each localizer's own in brackets; corners on its
own. Refit, rig refit, epipolar and board length RMS measure noise and
consistency, not accuracy. `n` entries where it is not all of them.

| localizer | refit | rig refit | epipolar RMS | board length RMS | robot-predicted | split σ fx | corners |
|---|---|---|---|---|---|---|---|
| chess | 1.00 [1.00] | 1.00 (n=3) | 1.00 (n=3) | 1.00 (n=3) [1.00 (n=3)] | 1.00 (n=2) | 1.00 | 1.00 |
| radon | 0.80 [0.80] | 0.81 (n=3) | 0.84 (n=3) | 0.59 (n=3) [0.56 (n=3)] | 1.02 (n=2) | 1.01 | 0.95 |
| saddle:r2 | 0.73 [0.73] | 0.78 (n=3) | 0.73 (n=3) | 0.59 (n=3) [0.61 (n=3)] | 1.03 (n=2) | 1.07 | 1.01 |
| saddle:r3 | 0.74 [0.74] | 0.77 (n=3) | 0.71 (n=3) | 0.58 (n=3) [0.60 (n=3)] | 1.03 (n=2) | 1.08 | 1.00 |
| saddle:r4 | 0.73 [0.73] | 0.77 (n=3) | 0.69 (n=3) | 0.58 (n=3) [0.60 (n=3)] | 1.02 (n=2) | 1.09 | 1.00 |
| locator | 0.80 [0.80] | 0.81 (n=3) | 0.84 (n=3) | 0.59 (n=3) [0.62 (n=3)] | 1.02 (n=2) | 1.01 | 1.01 |
| locator:keep | 0.80 [0.80] | 0.81 (n=3) | 0.84 (n=3) | 0.59 (n=3) [0.62 (n=3)] | 1.02 (n=2) | 1.01 | 1.00 |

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

### Bias-sensitive measures

Pixel lock: mean `cos(2π·frac)` of the detected coordinates (0 unlocked,
> 0 toward pixel centres) ± its standard error. Epipolar and board-length
means: signed, ± a standard error clustered by view, on the common corners.
Split-half σ over the splits, common corners.

| dataset | localizer | pixel lock (own) | epipolar mean px | board length mean % | split σ fx | split σ cx | split σ cy | split hand-eye mdeg / ‰ |
|---|---|---|---|---|---|---|---|---|
| kuka_1 | chess | +0.078 ± 0.004 | – | – | 0.65 | 0.96 | 0.54 | 59.5 / 1.67 |
| kuka_1 | radon | +0.021 ± 0.004 | – | – | 0.69 | 0.99 | 0.54 | 60.9 / 1.47 |
| kuka_1 | saddle:r2 | +0.007 ± 0.004 | – | – | 0.79 | 0.98 | 0.74 | 68.4 / 1.51 |
| stereo_rig | chess | +0.190 ± 0.009 | +0.001 ± 0.008 | +0.011 ± 0.021 | 15.30 | 2.87 | 2.12 | – |
| stereo_rig | radon | -0.007 ± 0.009 | +0.001 ± 0.007 | +0.001 ± 0.016 | 15.27 | 2.55 | 2.07 | – |
| stereo_rig | saddle:r2 | +0.023 ± 0.009 | +0.001 ± 0.007 | +0.002 ± 0.017 | 14.98 | 2.74 | 2.06 | – |
| opencv_stereo | chess | -0.046 ± 0.014 | -0.002 ± 0.017 | +0.051 ± 0.102 | 1.53 | 2.23 | 1.08 | – |
| opencv_stereo | radon | -0.023 ± 0.015 | +0.001 ± 0.016 | +0.018 ± 0.064 | 1.18 | 1.77 | 1.71 | – |
| opencv_stereo | saddle:r2 | -0.002 ± 0.013 | +0.003 ± 0.020 | +0.048 ± 0.099 | 1.26 | 2.00 | 1.13 | – |
| ds8 | chess | +0.119 ± 0.004 | +0.003 ± 0.054 | +1.718 ± 0.225 | 7.17 | 2.53 | 2.39 | 233.9 / 26.87 |
| ds8 | radon | -0.016 ± 0.004 | +0.003 ± 0.054 | +0.554 ± 0.228 | 9.11 | 2.59 | 2.56 | 229.0 / 33.75 |
| ds8 | saddle:r2 | +0.008 ± 0.004 | +0.003 ± 0.054 | +0.489 ± 0.230 | 9.56 | 2.63 | 2.76 | 229.1 / 34.91 |

### Per dataset

Refit RMS px on the localizer's own features / on the common corners; rig
refit, epipolar (px), board length (% of a square) and split-half σ of fx
(px) on the common corners; robot-predicted (px) on its own features. `–`:
not measurable for that entry (one camera, or no robot). DS8 enters with 33
of its 42 views for every localizer.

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

## PuzzleBoard

The detector finds a PuzzleBoard's corners on a 2× upscaled copy and reports
them in the original image; a saddle-point refiner is scaled for the copy
(radius and offset ×2, determinant thresholds ÷16), so radius 2 means 2 px
of the original image. The upscaled copy's pixel centres fall at
original-pixel fractions 0.25 and 0.75, where `cos(4π·frac)` is −1: ChESS's
centre of mass, which locks to the grid it runs on, shows up as a negative
half-pixel term.

Evidence: private captures, not published. Radius 2 removed ChESS's lock to
the upscaled grid, lowered the corner noise and the rigs' epipolar and
board-length RMS, kept every board and nearly all corners, and cost the
same. The lost corners lie on the edge of the visible board, where the fit's
patch reaches past the decoded squares. On the robot-predicted views it was
neutral. No scale or epipolar bias was detectable for either localizer. It
is less noisy and unlocked; it is not shown more accurate.

A larger radius lowered the refit further on large, blurred squares and was
worse than radius 2, and at radius 4 worse than ChESS, on small, sharp ones.
It is a plausible opt-in for large blurred squares, not a default: no rule is
shown never worse than radius 2, so radius 2 stays.

## Residual structure

Refit RMS px pooled over the chessboard datasets, on the common corners
(from the first run of this study). Blur is ChESS's own measure at the
corner.

| bin | corners | chess | radon | saddle:r2 | saddle:r4 |
|---|---|---|---|---|---|
| blur 0–1 px | 26679 | 0.183 | 0.155 | 0.138 | 0.140 |
| blur 1–2 px | 1077 | 0.192 | 0.189 | 0.167 | 0.168 |
| 10–20 px/square | 4256 | 0.257 | 0.111 | 0.102 | 0.114 |
| 20–40 px/square | 23823 | 0.171 | 0.160 | 0.143 | 0.145 |
| ≥ 40 px/square | 3418 | 0.269 | 0.177 | 0.173 | 0.172 |
| obliquity 35–50° | 271 | 0.269 | 0.217 | 0.211 | 0.204 |

- The saddle point's refit residual is lower than ChESS's in every blur,
  scale, obliquity and radial bin with more than 100 corners.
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

The saddle point is within the noise of ChESS (it fits a 5 × 5 patch per
corner; the 640 × 480 `opencv_stereo` shows the fixed cost, +10 ms). Radon
costs 2.5–10×, the locator 2.9–9.4× (it runs both detections).

## Robustness

- **Lost boards**: the saddle point never loses a view or a board (it
  keeps ChESS's position where it rejects). On `opencv_stereo` it gains one
  view: the right image of view 7 had its board labelled one cell off with
  ChESS's positions (36 corners inside the declared board, 19 outside) and
  was dropped; with the saddle point's positions all 54 label inside it.
  The refiner adds no corner, but a detection can appear on a view that had
  none. Radon loses 2 of 13 views on `opencv_stereo`. On private ChArUco and
  low-resolution PuzzleBoard captures Radon lost whole boards, and the
  locator (`drop`) a large share of the corners.
- **Radius sensitivity**: radius 2 is better than ChESS by 9–38 % on every
  chessboard's refit, and radius 3 and 4 are close to it.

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
- **Unchanged**: ChArUco (no basis: the private captures show little or no
  gain), the Radon strategy, ring grids.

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

### Re-freeze: PuzzleBoards

The private PuzzleBoard baselines were re-frozen with the change (`calib-bench
accept --freeze-baselines`). As on the chessboards the reprojection error
fell on most cameras, which is the lower corner scatter. Most entries lose a
few corners on the edge of the visible board, where the saddle fit's patch
(9 × 9 px on the upscaled copy) reaches past the decoded squares and the
moved corner no longer links into the grid; no entry loses a view.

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
flags drift: they and the suite results re-freeze in the same change. A
PuzzleBoard or ChArUco flip re-freezes the private fit baselines of those
targets (`calib-bench accept --freeze-baselines`, in a reviewed PR). The
`semver-rc` CI job needs the `semver-break-accepted` label.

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

## ChArUco: the gap between a corner and the markers

With `upscale_2x` the default stays the centre of mass. The reason is the table
of the book's detection chapter, by the white gap between a corner and the
nearest marker. Its views: 960 × 720 px, a board of 14 × 10 squares,
`DICT_4X4_100` with markers of 0.75 of the square and `DICT_5X5_250`
with 0.8, in equal parts. Squares of 12, 14, 16, 18, 20, 24, 28, 32 and 40 px at
the board's centre, blur σ 0.4, 0.7, 1.0 and 1.5 px, and five conditions
(frontal within 7°, tilted by 34 to 57°, an illumination falling to a fifth
across the image, noise of 8 grey levels, a contrast of 40 levels), eight views
each: 1440. Black is 30 and white 210, the noise elsewhere is 1.5 levels. The
gap of a corner is `(1 − marker / square) / 2` times the smallest singular value
of the board-to-image map's derivative there.

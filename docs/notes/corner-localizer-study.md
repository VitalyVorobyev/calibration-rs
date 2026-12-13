# Corner-localizer default study

Which corner localizer should a chess-corner target (chessboard, ChArUco,
PuzzleBoard) use by default on real images? No dataset here has a ground
truth for corner positions, so the study judges each localizer by tests it
cannot pass by fitting its own bias, on every bench dataset with these
targets. Measured 2026-12-13 on calibration-rs 1.3.0 (study tooling at the
commit that adds this note).

## Answer

| target | proposed default | confidence |
|---|---|---|
| chessboard | ChESS + saddle point, default tuning: `refiner = { saddle_point = {} }` (radius 2 px, `max_offset` 1.5 px, `det_margin` 1e-3, `min_abs_det` 1e-4) | medium-high |
| PuzzleBoard | the same (the detector scales radius and offset ×2 and the determinant thresholds ÷16 for its 2× upscale) | medium-high (private data only) |
| ChArUco | the same | medium-low (one rig gains, the other is neutral) |

- **Saddle point beats ChESS's centre of mass on every judge that does not
  involve a robot**: held-out views −27 % (chessboard), −12 % (PuzzleBoard),
  −3 % (ChArUco) on the corners every localizer found; held-out epipolar
  distance −27 %, −11 %, −23 %; triangulated board lengths against the
  declared square −41 %, −19 %, −6 % (geometric means of the ratio; the
  ChArUco gains all come from `stereo_charuco`, `scheimpflug_rig` is
  within 1 %). It keeps ChESS's corners (±1 %), costs about the same
  time, and never lost a board.
- **The Radon strategy** comes close to the saddle point on `stereo_rig`
  and DS8, is worse than ChESS on `kuka_1`, loses 2 of 13 views on
  `opencv_stereo`, 42 % of the ChArUco corners on one rig and the whole
  board on the other, finds no PuzzleBoard on five of the nine PuzzleBoard
  datasets and 16 % fewer corners on two more; it is 1.3–10× slower and
  degrades fastest with blur. **ChESS located by Radon** (`radon_locator`)
  takes Radon's positions, and with `drop` Radon's losses too (21–61 % of
  the corners on the low-resolution PuzzleBoards and ChArUco); it is worse
  than ChESS there, and better than the saddle point only on `stereo_rig`
  (held-out 0.168 against 0.171 px, board lengths 0.31 against 0.34 %),
  as Radon is.
- **Against it**: on `kuka_1` the robot-predicted views are 4 % worse with
  the saddle point (3–4 % with every other localizer; outside the bootstrap
  interval over the 30 views, which does not include the hand-eye's own
  scatter), and the split-half scatter of fx is larger on the two robot
  chessboards (8–16 pairs, the same sign for Radon). On DS8 and on the three
  robot PuzzleBoards the robot-predicted residual is unchanged or up to 4 %
  lower. The robot judges are dominated by the robot's own pose error
  (0.5–2.8 px against 0.1–0.2 px of corner residual), so they resolve a
  localizer only through what it does to the hand-eye estimate.
- **Radius**: 2 is the robust choice. 3–4 help on blurred, low-resolution
  images (held-out about −25 % against ChESS on the six 720 × 540
  Scheimpflug cameras and on `imx226_pb`, where radius 2 gives −6…−13 %)
  and hurt on sharp high-resolution ones (radius 4: +19…+21 % against
  ChESS on `rtv3s_pb_a/b`, board lengths +17 %); on rendered boards radius
  4 fails at 6 px squares with blur.

**What would change my mind**: a capture with a truth (a measured rig, a
calibrated robot, or a reference calibration) where ChESS's centre of mass
predicts better; more robot datasets where every localizer but ChESS
predicts the robot's views worse, as on `kuka_1`; for ChArUco, a rig where
the saddle fit on marker-adjacent corners measurably moves the extrinsics.

## Method

`calib-bench diagnose localizer` (crate `vision-calibration-bench`, feature
`tier-b`; `laser` too for a registry with laser entries) detects an entry
once per localizer through the detection cache, then calibrates it the way
`calib-bench run` does (the entry's config, seed and solver) and judges:

1. **Held-out views** — 5-fold over views (a view's fold is its key modulo
   5; keys are numbered by image path, so every localizer gets the same
   folds). Each fold calibrates the other views; its views are predicted:
   - *pose*: each camera's pose fitted to that camera's corners alone, the
     camera held fixed (Levenberg–Marquardt on 6 parameters);
   - *rig*: one rig pose for all cameras, through the fold's extrinsics;
   - *robot-predicted*: placed by the gripper pose and the fold's hand-eye,
     no per-view fit at all.
2. **A rig's cameras** — per held-out view, matched corners' distance from
   the other camera's epipolar line (px, fold calibration); the corners
   triangulated (midpoint of the two rays) and every two on one row or
   column 1–7 squares apart measured against the declared square size (RMS,
   % of a square: the only judge anchored to a known length); and the
   per-view pose of each camera pair against the calibrated one.
3. **Split halves** — 8 random half-splits of the views (16 in the
   `kuka_1` rerun that gives its paired numbers);
   the standard deviation of one half's fx, fy, cx, cy, k1, extrinsics and
   hand-eye, `sqrt(mean((a − b)²) / 2)`.
4. **Residual structure** — the held-out pose residual by distance from the
   principal point (with its mean signed radial component), by the board's
   obliquity to the ray, by the projected square size, and by the blur σ
   the detector measures at the corner (one extra ChESS pass with
   `measure_blur`).
5. **Equal features** — every judge on each localizer's own features and on
   the corners every localizer found in the same view and camera (views
   and cameras every localizer has, at least 8 common corners each).

Rerun (the private registry and datasets copied into the worktree; DS8 from
its PNG copy through a one-entry registry with the manifest's image
patterns changed to `*.png`; `opencv_stereo` from `suite fetch`):

```bash
cb() { cargo run --release -p vision-calibration-bench --features "tier-b laser" \
  --bin calib-bench -- "$@"; }
cb suite fetch --only opencv_stereo
cb diagnose localizer --splits 8 --dataset kuka_1,stereo_rig,stereo_charuco --out a.json --md a.md
cb diagnose localizer --splits 8 --images target/suite-images --dataset opencv_stereo --out b.json
cb diagnose localizer --splits 8 --registry ds8_png.json --dataset ds8_png --out c.json
cb diagnose localizer --splits 8 --out d.json --dataset scheimpflug_rig,\
scheimpflug_rig_ref_cam0,scheimpflug_rig_ref_cam1,scheimpflug_rig_ref_cam2,\
scheimpflug_rig_ref_cam3,scheimpflug_rig_ref_cam4,scheimpflug_rig_ref_cam5,\
rtv3s_pb_a,rtv3s_pb_b,imx226_pb
cb diagnose localizer --splits 16 --no-blur --no-common --dataset kuka_1 \
  --variants chess,saddle:r2,saddle:r3,saddle:r4,radon --out k.json
cb diagnose localizer-timing --dataset kuka_1,stereo_rig,stereo_charuco --count 6 --rounds 2
cb diagnose localizer-synthetic --out synth.json
```

Defaults: the seven localizers below, `--folds 5 --splits 10`. The per-view held-out residuals in the JSON give the
paired comparisons below (bootstrap over views, 2000 draws). The machine was
heavily loaded throughout: wall times are only good as ratios.

Localizers: `chess` (today's default); `radon` (the Radon strategy);
`saddle:rN` (ChESS + saddle point, radius N, other tuning default);
`locator` and `locator:keep` (ChESS located by Radon, `on_unmatched =
"drop"` / `"keep_chess"`).

## Results

### Summary: ratio to ChESS, geometric mean over datasets

Held-out pose, rig, epipolar and board length on the common corners (own
features in brackets for pose and board); robot-predicted and corners on
each localizer's own. `n` datasets in brackets where it is not all of them.

Chessboard (`kuka_1`, DS8, `stereo_rig`, `opencv_stereo`):

| localizer | held-out pose | rig | epipolar | board length | robot-predicted | split σ fx | corners |
|---|---|---|---|---|---|---|---|
| chess | 1.00 [1.00] | 1.00 | 1.00 | 1.00 [1.00] | 1.00 | 1.00 | 1.00 |
| radon | 0.80 [0.80] | 0.81 | 0.84 | 0.59 [0.56] | 1.03 | 1.04 | 0.95 |
| saddle:r2 | 0.73 [0.73] | 0.78 | 0.73 | 0.59 [0.61] | 1.02 | 1.08 | 1.01 |
| saddle:r3 | 0.74 [0.74] | 0.77 | 0.71 | 0.58 [0.60] | 1.01 | 1.10 | 1.00 |
| saddle:r4 | 0.73 [0.73] | 0.77 | 0.69 | 0.58 [0.60] | 1.01 | 1.13 | 1.00 |
| locator | 0.80 [0.80] | 0.81 | 0.84 | 0.59 [0.62] | 1.01 | 1.04 | 1.01 |
| locator:keep | 0.80 [0.80] | 0.81 | 0.84 | 0.59 [0.62] | 1.01 | 1.04 | 1.00 |

ChArUco (`stereo_charuco`, `scheimpflug_rig`):

| localizer | held-out pose | rig | epipolar | board length | robot-predicted | split σ fx | corners |
|---|---|---|---|---|---|---|---|
| chess | 1.00 [1.00] | 1.00 | 1.00 | 1.00 [1.00] | 1.00 | 1.00 | 1.00 |
| radon | 0.96 (n=1) [0.85 (n=1)] | 0.96 (n=1) | 0.68 (n=1) | 0.93 (n=1) [0.77 (n=1)] | – | 1.07 (n=1) | 0.58 (n=1) |
| saddle:r2 | 0.97 [0.99] | 0.97 | 0.77 | 0.94 [0.97] | 1.00 | 0.70 | 1.00 |
| saddle:r3 | 0.96 [1.00] | 0.96 | 0.76 | 0.93 [0.96] | 1.00 | 0.77 | 1.00 |
| saddle:r4 | 0.96 [1.01] | 0.96 | 0.76 | 0.93 [0.97] | 1.00 | 0.85 | 1.00 |
| locator | 1.16 [0.75] | 1.11 | 0.88 | 1.20 [0.96] | 1.05 | 1.04 | 0.55 |
| locator:keep | 1.16 [1.01] | 1.12 | 0.88 | 1.20 [1.07] | 1.00 | 1.04 | 1.00 |

PuzzleBoard (`scheimpflug_rig_ref_cam0`…`5`, `rtv3s_pb_a`, `rtv3s_pb_b`, `imx226_pb`):

| localizer | held-out pose | rig | epipolar | board length | robot-predicted | split σ fx | corners |
|---|---|---|---|---|---|---|---|
| chess | 1.00 [1.00] | 1.00 | 1.00 | 1.00 [1.00] | 1.00 | 1.00 (n=8) | 1.00 |
| radon | 1.26 (n=4) [0.88 (n=4)] | 0.99 | 0.97 | 0.92 [0.93] | 1.01 (n=2) | 1.16 (n=3) | 0.36 (n=4) |
| saddle:r2 | 0.88 [0.91] | 0.96 | 0.89 | 0.81 [0.83] | 0.98 | 0.84 (n=8) | 1.00 |
| saddle:r3 | 0.81 [0.83] | 1.00 | 0.92 | 0.86 [0.88] | 0.98 | 0.76 (n=8) | 0.99 |
| saddle:r4 | 0.83 [0.82] | 1.13 | 1.10 | 1.17 [1.20] | 0.99 | 0.71 (n=8) | 0.99 |
| locator | 1.53 [1.25] | 0.99 | 0.97 | 0.92 [0.93] | 0.96 | 1.34 (n=8) | 0.66 |
| locator:keep | 1.53 [1.26] | 0.99 | 0.97 | 0.92 [0.93] | 0.99 | 1.34 (n=8) | 1.00 |

### Paired, on the two robot chessboards

Per held-out view, the ratio of the pooled RMS (`sqrt(Σ ssr / Σ n)` over the
views) to ChESS's, with a 95 % interval from 2000 bootstrap resamplings of
the views, and the views where the localizer is lower. The resampling is
over the held-out views, not over the fits: it does not include the scatter
of the fold's hand-eye.

| dataset | localizer | held-out pose | wins | robot-predicted | wins |
|---|---|---|---|---|---|
| `kuka_1` | radon | 1.063 [1.005, 1.132] | 14/30 | 1.029 [1.013, 1.047] | 8/30 |
| `kuka_1` | saddle:r2 | 0.906 [0.877, 0.938] | 24/30 | 1.042 [1.022, 1.069] | 8/30 |
| `kuka_1` | saddle:r4 | 0.913 [0.884, 0.942] | 25/30 | 1.031 [1.012, 1.054] | 10/30 |
| DS8 | radon | 0.657 [0.644, 0.670] | 33/33 | 1.033 [0.979, 1.090] | 18/33 |
| DS8 | saddle:r2 | 0.630 [0.614, 0.645] | 33/33 | 0.999 [0.993, 1.007] | 22/33 |
| DS8 | saddle:r4 | 0.652 [0.639, 0.664] | 33/33 | 0.994 [0.987, 0.999] | 23/33 |
| DS8 | locator | 0.659 [0.645, 0.672] | 33/33 | 0.995 [0.983, 1.008] | 22/33 |

On the common corners DS8's saddle:r2 robot ratio is 1.009 [0.998, 1.024].

### Per dataset

Held-out pose RMS px on the localizer's own features / on the common
corners; rig, epipolar (px), board length (% of a square) and split-half
σ of fx (px) on the common corners; robot-predicted (px) on its own
features. `–`: not measurable for that entry (one camera, or no robot).
DS8 enters with 33 of its 42 views for every localizer.

#### chessboard

| dataset | localizer | corners | held-out pose | rig | robot-predicted | epipolar | board length % | split σ fx |
|---|---|---|---|---|---|---|---|---|
| kuka_1 | chess | 14280 | 0.152 / 0.152 | – | 2.729 | – | – | 0.59 |
| kuka_1 | radon | 14276 | 0.162 / 0.162 | – | 2.808 | – | – | 0.72 |
| kuka_1 | saddle:r2 | 14280 | 0.138 / 0.138 | – | 2.845 | – | – | 0.76 |
| kuka_1 | saddle:r3 | 14280 | 0.145 / 0.145 | – | 2.829 | – | – | 0.82 |
| kuka_1 | saddle:r4 | 14280 | 0.139 / 0.139 | – | 2.813 | – | – | 0.91 |
| kuka_1 | locator | 14280 | 0.162 / 0.162 | – | 2.811 | – | – | 0.72 |
| ds8 | chess | 13440 | 0.214 / 0.214 | 0.334 | 2.360 | 0.505 | 6.80 | 7.28 |
| ds8 | radon | 13160 | 0.141 / 0.140 | 0.293 | 2.437 | 0.422 | 3.55 | 9.35 |
| ds8 | saddle:r2 | 13440 | 0.135 / 0.134 | 0.289 | 2.359 | 0.419 | 3.38 | 9.65 |
| ds8 | saddle:r3 | 13300 | 0.137 / 0.137 | 0.291 | 2.343 | 0.419 | 3.34 | 9.45 |
| ds8 | saddle:r4 | 13300 | 0.140 / 0.139 | 0.292 | 2.345 | 0.423 | 3.39 | 9.29 |
| ds8 | locator | 13440 | 0.141 / 0.140 | 0.293 | 2.347 | 0.422 | 3.55 | 9.35 |
| stereo_rig | chess | 3080 | 0.275 / 0.275 | 0.284 | – | 0.241 | 0.64 | 15.30 |
| stereo_rig | radon | 3080 | 0.168 / 0.168 | 0.181 | – | 0.164 | 0.31 | 15.27 |
| stereo_rig | saddle:r2 | 3080 | 0.171 / 0.171 | 0.182 | – | 0.149 | 0.34 | 14.98 |
| stereo_rig | saddle:r3 | 3080 | 0.171 / 0.171 | 0.183 | – | 0.152 | 0.34 | 14.91 |
| stereo_rig | saddle:r4 | 3080 | 0.171 / 0.171 | 0.183 | – | 0.149 | 0.34 | 15.03 |
| stereo_rig | locator | 3080 | 0.168 / 0.168 | 0.181 | – | 0.164 | 0.31 | 15.27 |
| opencv_stereo | chess | 1350 | 0.231 / 0.225 | 0.234 | – | 0.169 | 1.14 | 1.53 |
| opencv_stereo | radon | 1123 (11/13 views) | 0.216 / 0.216 | 0.226 | – | 0.173 | 0.93 | 1.18 |
| opencv_stereo | saddle:r2 | 1404 | 0.187 / 0.185 | 0.198 | – | 0.130 | 0.88 | 1.26 |
| opencv_stereo | saddle:r3 | 1350 | 0.182 / 0.180 | 0.192 | – | 0.118 | 0.85 | 1.28 |
| opencv_stereo | saddle:r4 | 1350 | 0.179 / 0.178 | 0.189 | – | 0.109 | 0.85 | 1.27 |
| opencv_stereo | locator | 1402 | 0.219 / 0.216 | 0.226 | – | 0.173 | 0.93 | 1.18 |

#### charuco

| dataset | localizer | corners | held-out pose | rig | robot-predicted | epipolar | board length % | split σ fx |
|---|---|---|---|---|---|---|---|---|
| stereo_charuco | chess | 17897 | 0.450 / 0.399 | 0.405 | – | 0.185 | 0.42 | 51.11 |
| stereo_charuco | radon | 10429 | 0.384 / 0.382 | 0.389 | – | 0.125 | 0.39 | 54.57 |
| stereo_charuco | saddle:r2 | 17894 | 0.454 / 0.377 | 0.383 | – | 0.108 | 0.38 | 54.00 |
| stereo_charuco | saddle:r3 | 17880 | 0.443 / 0.377 | 0.383 | – | 0.109 | 0.38 | 55.12 |
| stereo_charuco | saddle:r4 | 17856 | 0.438 / 0.377 | 0.383 | – | 0.110 | 0.38 | 55.32 |
| stereo_charuco | locator | 13826 | 0.444 / 0.382 | 0.389 | – | 0.125 | 0.39 | 54.57 |
| scheimpflug_rig | chess | 5911 | 0.972 / 0.388 | 0.486 | 15.314 | 0.584 | 0.62 | 50.03 |
| scheimpflug_rig | radon | no board | | | | | | |
| scheimpflug_rig | saddle:r2 | 5918 | 0.948 / 0.390 | 0.485 | 15.310 | 0.589 | 0.61 | 23.24 |
| scheimpflug_rig | saddle:r3 | 5903 | 0.987 / 0.378 | 0.474 | 15.352 | 0.578 | 0.59 | 27.24 |
| scheimpflug_rig | saddle:r4 | 5879 | 1.024 / 0.377 | 0.472 | 15.359 | 0.569 | 0.60 | 33.69 |
| scheimpflug_rig | locator | 2315 | 0.550 / 0.550 | 0.630 | 16.153 | 0.669 | 0.95 | 50.90 |

#### puzzleboard

| dataset | localizer | corners | held-out pose | rig | robot-predicted | epipolar | board length % | split σ fx |
|---|---|---|---|---|---|---|---|---|
| rtv3s_pb_a | chess | 9191 | 0.112 / 0.102 | 0.127 | 0.498 | 0.107 | 0.57 | 3.14 |
| rtv3s_pb_a | radon | 7714 | 0.102 / 0.101 | 0.125 | 0.503 | 0.103 | 0.51 | 3.16 |
| rtv3s_pb_a | saddle:r2 | 9107 | 0.105 / 0.095 | 0.120 | 0.498 | 0.095 | 0.44 | 3.12 |
| rtv3s_pb_a | saddle:r3 | 9044 | 0.111 / 0.100 | 0.125 | 0.502 | 0.098 | 0.47 | 3.14 |
| rtv3s_pb_a | saddle:r4 | 8992 | 0.133 / 0.120 | 0.142 | 0.510 | 0.115 | 0.65 | 3.16 |
| rtv3s_pb_a | locator | 9142 | 0.111 / 0.101 | 0.125 | 0.494 | 0.103 | 0.51 | 3.16 |
| rtv3s_pb_b | chess | 9333 | 0.126 / 0.115 | 0.137 | 0.488 | 0.107 | 0.64 | 2.66 |
| rtv3s_pb_b | radon | 7783 | 0.117 / 0.116 | 0.137 | 0.488 | 0.104 | 0.61 | 2.76 |
| rtv3s_pb_b | saddle:r2 | 9263 | 0.122 / 0.110 | 0.132 | 0.485 | 0.096 | 0.54 | 2.72 |
| rtv3s_pb_b | saddle:r3 | 9176 | 0.129 / 0.116 | 0.137 | 0.487 | 0.099 | 0.57 | 2.74 |
| rtv3s_pb_b | saddle:r4 | 9105 | 0.153 / 0.137 | 0.156 | 0.491 | 0.122 | 0.77 | 2.80 |
| rtv3s_pb_b | locator | 9264 | 0.128 / 0.116 | 0.137 | 0.483 | 0.104 | 0.61 | 2.76 |
| imx226_pb | chess | 2420 | 0.215 / 0.197 | – | 1.481 | – | – | 108.24 |
| imx226_pb | radon | no board | | | | | | |
| imx226_pb | saddle:r2 | 2420 | 0.188 / 0.168 | – | 1.418 | – | – | 39.22 |
| imx226_pb | saddle:r3 | 2420 | 0.165 / 0.152 | – | 1.378 | – | – | 27.25 |
| imx226_pb | saddle:r4 | 2420 | 0.158 / 0.146 | – | 1.397 | – | – | 30.58 |
| imx226_pb | locator | 1901 | 0.385 / 0.385 | – | 1.340 | – | – | 69.93 |

`scheimpflug_rig_ref_cam0`…`cam5` (six 720 × 540 Scheimpflug cameras, planar intrinsics): range over the cameras, and the geometric mean of the ratio to ChESS.

| localizer | cameras with a board | held-out pose own (ratio) | held-out pose common (ratio) | split σ fx ratio |
|---|---|---|---|---|
| chess | 6/6 | 0.275–0.360 (1.000) | 0.170–0.285 (1.000) | 1.000 |
| radon | 2/6 | 0.272–0.292 (0.835) | 0.272–0.288 (1.604) | 1.481 |
| saddle:r2 | 6/6 | 0.240–0.332 (0.899) | 0.151–0.240 (0.863) | 0.923 |
| saddle:r3 | 6/6 | 0.220–0.287 (0.784) | 0.132–0.200 (0.757) | 0.839 |
| saddle:r4 | 6/6 | 0.205–0.260 (0.731) | 0.135–0.190 (0.752) | 0.741 |
| locator | 6/6 | 0.341–0.472 (1.270) | 0.272–0.423 (1.696) | 1.731 |

`scheimpflug_rig` is a refined-robot-pose dataset: its robot-predicted
15 px measures the robot poses, not the localizer. Its split-half σ of fx
(tens of px) says the planar-pose intrinsics are poorly determined there.

### Residual structure

Held-out pose RMS px pooled over the datasets of a kind, on the common
corners (Radon's PuzzleBoard bins are over the datasets where it finds the
board, so they are not comparable). Blur is ChESS's own measure at the
corner; ChArUco has no blur pass.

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

- The saddle point is lower than ChESS in every blur, scale, obliquity and
  radial bin with more than 100 corners, for every kind. On the
  PuzzleBoards radius 4 overtakes radius 2 above 1 px of blur and loses
  below it and on small squares.
- No localizer shows a radial trend: the mean signed radial residual is
  within ±0.04 px in every radial quarter of every dataset, the same for
  ChESS and the saddle point. Distortion does not absorb a localizer's
  bias differently.

### Cost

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

### Robustness

- **Lost boards**: the saddle point never loses a view or a board (it
  keeps ChESS's position where it rejects), and finds 4 % more corners on
  `opencv_stereo`. Radon loses 2 of 13 views on `opencv_stereo`, every
  board on `scheimpflug_rig`, and the PuzzleBoard on
  `scheimpflug_rig_ref_cam0`–`3` and `imx226_pb`. The locator (`drop`)
  loses 23–61 % of the ChArUco and 21–55 % of the low-resolution
  PuzzleBoard corners.
- **Blur and low resolution**: the six 720 × 540 Scheimpflug cameras and
  `imx226_pb` are the blurred, low-resolution set; there the saddle point
  gains −6…−13 % at radius 2 and about −25 % at radius 3–4.
- **Radius sensitivity**: radius 2 is within 1 % of ChESS or better on
  every dataset's held-out pose, and better by 4–38 % on every chessboard
  and PuzzleBoard; radius 4 is worse than ChESS on both sharp
  high-resolution PuzzleBoard rigs (+19…+21 %) and on their board lengths.
  Radius 3 sits between.

### Synthetic, with truth (supporting only)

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
locator follows Radon. The same ordering as the real data.

## What a default change means for users

**Results move.** Every chessboard (and, if extended, PuzzleBoard and
ChArUco) calibration from images: corner positions by ~0.1 px, focal
lengths by up to 0.12 px (`kuka_1`) and 0.57 px (DS8)
([planar-intrinsics.md](planar-intrinsics.md) § Corner localizer),
reprojection RMS down 9–36 % on the bench's chessboards. Observations given as corners, not images, do not move.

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
decides otherwise. What it buys: the lower held-out error above, for every
user who never sets the refiner. The additive alternative for 1.x:

1. a `center_of_mass` refiner variant (`CornerRefinerSpec` and the
   detector's `CornerRefiner` are `#[non_exhaustive]`, so a minor), so the
   current behaviour can be named explicitly and kept across 2.0;
2. the book and the Python docs recommend `refiner = { saddle_point = {} }`
   for real images;
3. the default flips in 2.0, with the CHANGELOG saying results move.

**Caches.** The detection cache key covers the image, the serialized
detector config, the detector crate's release and each detector's output
revision. A default applied inside the detector leaves the serialized
config unchanged, so the flip bumps the chessboard detector's output
revision (and the release changes with it): no entry detected with ChESS's
centre of mass is reused.

**Baselines.** The public suite's chessboard observations
(`regression/observations/{kuka_1,ds8,opencv_stereo,stereo_*}.json`) are
frozen from images by `calib-bench suite freeze` and the weekly image job
flags drift: they and the suite results re-freeze in the same change. Of the
27 private fit baselines (`crates/vision-calibration-bench/baselines/`)
none is a chessboard; a PuzzleBoard flip re-freezes `rtv3s_pb_a_cam0`–`2`
and a ChArUco flip `stereo_charuco` (`calib-bench accept
--freeze-baselines`, in a reviewed PR). The performance page's data moves
with the suite at its next regeneration.
The `semver-rc` CI job needs the `semver-break-accepted` label.

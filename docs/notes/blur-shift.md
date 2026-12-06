# Blur shift: a feature-centre bias proportional to the feature's blur

Design: [ADR 0037](../adrs/0037-blur-coupled-centre-shift.md). Code:
`core::types::blur_shift` (the value type, spread rule, residual helpers),
`optim::factors::reprojection_model` (`split_blur_shift`, `add_blur_shift`),
`optim::params::blur_shift` (the 2-D block, checks), the per-camera and rig
stages in `pipeline::rig_family::stages`, `pipeline::planar_intrinsics::steps`
(`refine_blur_shift`), the hand-eye stage in `pipeline::rig_family::handeye`.
Tests: `optim/tests/blur_shift.rs`, `pipeline/tests/blur_shift.rs`, the core
unit tests, the Python schema and session tests. Real-data numbers:
the study harness `blur_shift_study` (archived at the git tag
`archive/studies-2026-12`,
`crates/vision-calibration-bench/examples/blur_shift_study.rs`).

Every claim below is marked **measured** (with the test or run) or
**hypothesis** (with what would decide it).

## Model

```text
u_obs = π(θ; T·P) + σ·c + noise
```

`σ = √((ψ_xx + ψ_yy)/2)` is the feature's measured blur width
(`PointBlur::sigma_px`, the ring-grid detector's PSF), `c = (c_u, c_v)` per
camera. The term is evaluated at the model's prediction: `σ` is a covariate
measured with the feature, not a function of the observed pixel; `c` is a
parameter. A point without a blur cannot carry the term (typed error).

## Gauge and observability

- **`σ̄·c` is a principal-point shift** (exact). With `r = std(σ)/σ̄` the
  regressor `σ` and a constant correlate at `1/√(1 + r²)`; the variance of
  `c` is inflated by `1 + 1/r²` over a zero-mean regressor. Rule: estimate
  only at `r ≥ 0.05` (correlation 0.9988, inflation 401); below it
  `Error::BlurShiftUnobservable`, before any work. **Measured** (optim and
  pipeline tests): equal blur on every feature is refused; held at a given
  value it is accepted.
- The rule is a gauge guard, not a usefulness rule; see the negative
  controls below.

## Synthetic evidence (measured, `optim/tests/blur_shift.rs`)

Tilted camera (BC5 `k1 −0.15, k2 0.08`, tilt (0.04, −0.025) rad), 14 views
of a 9 × 7 board turned up to ±0.5 rad, 0.45–0.6 m; `σ = 0.6 + 8·|z −
0.52|/0.52` px (defocus), 0.1 px noise.

- **Recovery, both backends.** Injected `c = (0.12, −0.20)`: estimated
  (0.150 ± 0.023, −0.242 ± 0.024); the principal point and tilt within 1.7 σ
  of the truth; tiny-solver and factrs agree to < 1e-6 in `c` and to 0.1 %
  in σ(c).
- **No gain.** On data without a shift, both backends: `c = (−0.008 ±
  0.023, −0.027 ± 0.024)`; camera moved −0.01, 0.11, −0.25, 0.10, 0.01 σ
  (cx, cy, fx, tilt_x, tilt_y); held-out RMS 0.1381 → 0.1384 px (2-D, so
  √2·0.1 = 0.141 is the noise floor).
- **Bias without the term**, noiseless data: cx −0.29 px, cy −1.20 px,
  tilt_x −0.053°, tilt_y −0.005°, against σ at 0.1 px of 1.23 px, 1.01 px,
  0.034°, 0.039° (tilt_x 1.5 σ, cy 1.2 σ). With the term every offset is
  < 5e-6. The bias is independent of noise and view count; σ shrinks with
  more data.
- **Monte-Carlo** (200 draws, `#[ignore]`d gate, 1.5 s on 12 cores):
  scatter/stated 0.944 (u) and 0.976 (v), mean unbiased.
- **Rig and hand-eye**: two cameras with different shifts, each recovered
  within 3 σ, with and without a given 1.5 mm cover, on both backends;
  held shifts fit noiseless data exactly and are listed as fixed. In the
  hand-eye BA with exact robot poses σ(c) drops from 0.016 to 0.007 (one
  target pose per view instead of a pose per camera and view).
- **Pipeline from scratch** (`pipeline/tests/blur_shift.rs`): planar, rig
  extrinsics and rig hand-eye recover three cameras' shifts within 3 σ
  (σ 0.004–0.007); missing and equal blur refused at the first step with
  the camera named; the joint laser config refuses the shift.

## Real data (measured by the archived harness `blur_shift_study`)

5-fold by view (`v mod 5`); a held-out view's pose is solved with the
camera and `c` held, from the full fit's pose as a starting value only;
errors are 2-D pixel norms against the model's own prediction; "sharp" is
`σ < 1.5 px`. `c ± σ` is the full fit's stated σ; `(jk)` the fold
jackknife. Δ is the full fit with the term minus without, in σ of the fit
without. Planar route: the seeded tilted route (ADR 0011) for the tilted
cameras, the defaults for the others.

| id | views | σ̄ px | spread | held-out RMS, all | held-out RMS, sharp | c_u ± σ (jk) | c_v ± σ (jk) | Δcx/σ | Δcy/σ | Δtilt_x/σ | Δtilt_y/σ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `tilted_coded_cam0` | 20 | 2.17 | 0.537 | 0.1618 → 0.1440 (−11 %) | 0.1369 → 0.1077 (−21 %) | −0.0243 ± 0.0098 (0.0030) | −0.0816 ± 0.0107 (0.0065) | +1.45 | +1.57 | +1.52 | +1.42 |
| `tilted_coded_cam1` | 20 | 2.23 | 0.559 | 0.1511 → 0.1504 (−0 %) | 0.1142 → 0.1122 (−2 %) | +0.0163 ± 0.0084 (0.0038) | −0.0143 ± 0.0090 (0.0090) | −0.78 | +0.28 | +0.36 | −0.67 |
| `tilted_coded_cam2` | 20 | 2.24 | 0.555 | 0.1887 → 0.1597 (−15 %) | 0.1518 → 0.1173 (−23 %) | −0.0062 ± 0.0094 (0.0053) | −0.1061 ± 0.0101 (0.0095) | +1.09 | +1.92 | +2.24 | +1.14 |
| `tilted_coded_cam3` | 20 | 2.12 | 0.543 | 0.1605 → 0.1445 (−10 %) | 0.1324 → 0.1108 (−16 %) | −0.0158 ± 0.0099 (0.0023) | −0.0849 ± 0.0110 (0.0111) | +0.88 | +1.82 | +2.17 | +0.87 |
| `tilted_coded_cam4` | 20 | 2.17 | 0.541 | 0.1781 → 0.1361 (−24 %) | 0.1699 → 0.1225 (−28 %) | −0.0120 ± 0.0056 (0.0019) | −0.1223 ± 0.0061 (0.0025) | +0.37 | +2.41 | +3.56 | +0.59 |
| `tilted_coded_cam5` | 20 | 2.18 | 0.544 | 0.1461 → 0.1208 (−17 %) | 0.1364 → 0.1065 (−22 %) | −0.0071 ± 0.0070 (0.0015) | −0.0910 ± 0.0075 (0.0039) | −2.04 | +2.49 | +2.13 | −2.20 |
| `tilted_plain_cam0` | 11 | 1.26 | 0.393 | 0.1579 → 0.1225 (−22 %) | 0.1194 → 0.0911 (−24 %) | −0.0556 ± 0.0201 (0.0022) | −0.2259 ± 0.0207 (0.0179) | +0.60 | +0.90 | +1.44 | +0.44 |
| `tilted_plain_cam1` | 16 | 1.29 | 0.418 | 0.0920 → 0.0915 (−1 %) | 0.0734 → 0.0729 (−1 %) | +0.0059 ± 0.0117 (0.0023) | −0.0208 ± 0.0119 (0.0026) | −0.09 | +0.15 | +0.21 | −0.06 |
| `tilted_plain_cam2` | 19 | 1.35 | 0.424 | 0.1291 → 0.1105 (−14 %) | 0.0991 → 0.0827 (−17 %) | +0.0046 ± 0.0115 (0.0014) | −0.1351 ± 0.0117 (0.0027) | −0.13 | +1.09 | +1.51 | +0.13 |
| `tilted_plain_cam3` | 19 | 1.37 | 0.411 | 0.1305 → 0.1115 (−15 %) | 0.1004 → 0.0830 (−17 %) | −0.0110 ± 0.0117 (0.0028) | −0.1415 ± 0.0120 (0.0053) | +0.25 | +1.76 | +1.75 | +0.16 |
| `tilted_plain_cam4` | 17 | 1.32 | 0.400 | 0.1890 → 0.1111 (−41 %) | 0.1494 → 0.0890 (−40 %) | +0.0155 ± 0.0110 (0.0017) | −0.3365 ± 0.0112 (0.0098) | −0.57 | +2.36 | +3.96 | −0.42 |
| `tilted_plain_cam5` | 13 | 1.27 | 0.386 | 0.1488 → 0.0996 (−33 %) | 0.1137 → 0.0776 (−32 %) | −0.0823 ± 0.0150 (0.0059) | −0.2436 ± 0.0153 (0.0123) | +0.43 | +2.18 | +2.18 | −0.27 |
| `rtv3s_rg_small_cam0` | 8 | 0.54 | 0.056 | 0.0426 → 0.0424 (−0 %) | (all sharp) | −0.2806 ± 0.2126 (0.1152) | −0.1537 ± 0.2095 (0.0463) | +0.90 | +0.69 | – | – |
| `rtv3s_rg_small_cam1` | 8 | 0.51 | 0.075 | 0.0342 → 0.0353 (+3 %) | (all sharp) | −0.0736 ± 0.1429 (0.1093) | −0.0945 ± 0.1398 (0.2234) | −0.09 | −0.14 | – | – |
| `rtv3s_rg_small_cam2` | 8 | 0.64 | 0.125 | 0.0323 → 0.0299 (−7 %) | (all sharp) | +0.2315 ± 0.2166 (0.1628) | +0.6273 ± 0.1613 (0.1048) | −2.05 | −6.82 | – | – |
| `rtv3s_rg_large_cam0` | 8 | 0.57 | 0.125 | 0.0480 → 0.0470 (−2 %) | (all sharp) | −0.1040 ± 0.0655 (0.0304) | −0.2234 ± 0.0640 (0.1492) | −0.10 | +0.55 | – | – |
| `rtv3s_rg_large_cam1` | 8 | 0.55 | 0.125 | 0.0382 → 0.0379 (−1 %) | (all sharp) | +0.0494 ± 0.0455 (0.0274) | −0.0978 ± 0.0450 (0.0645) | +0.14 | −0.16 | – | – |
| `rtv3s_rg_large_cam2` | 8 | 0.65 | 0.125 | 0.0338 → 0.0339 (+0 %) | (all sharp) | −0.0101 ± 0.0785 (0.0507) | +0.1034 ± 0.0735 (0.0942) | +0.08 | −1.01 | – | – |
| `ipgs_cam1` | 28 | 2.18 | 0.662 | 0.0503 → 0.0471 (−6 %) | 0.0399 → 0.0373 (−7 %) | −0.0226 ± 0.0019 (0.0024) | −0.0078 ± 0.0021 (0.0073) | +7.07 | −2.13 | – | – |
| `ipgs_cam2` | 28 | 2.17 | 0.681 | 0.0458 → 0.0400 (−13 %) | 0.0378 → 0.0344 (−9 %) | +0.0136 ± 0.0020 (0.0054) | −0.0271 ± 0.0022 (0.0035) | +2.43 | +5.39 | – | – |

Rig stage (rig hand-eye entries, per-camera stage then rig BA; held-out
views with the rig pose solved and everything else held; pooled RMS over
the six cameras, all / sharp):

| id | none | cover given 1.5 mm | term | both | term, `c` held in the BA | both, `c` held |
|---|---|---|---|---|---|---|
| `tilted_coded_he_eih` | 0.2490 / 0.2113 | 0.1858 / 0.1543 | 0.2421 / 0.1997 | 0.1737 / 0.1341 | 0.2447 / 0.2003 | 0.1763 / 0.1347 |
| `tilted_plain_he_eih` | 0.1980 / 0.1664 | 0.1544 / 0.1208 | 0.1761 / 0.1504 | 0.1231 / 0.0956 | 0.1763 / 0.1504 | 0.1231 / 0.0956 |

Rig BA `c` with both terms (stated σ, jk): coded `c_v` −0.055 ± 0.007,
+0.012 ± 0.007, −0.076, −0.053, −0.104, −0.065 (cameras 0–5, σ ≈ 0.007, jk
0.003–0.008); plain −0.225, −0.013, −0.130, −0.135, −0.332, −0.239 (σ
0.011–0.016, jk 0.002–0.030). `c_u` within ±0.09 everywhere, mostly within
2 σ of zero.

What the numbers say:

- **Tilted cameras: a clear held-out gain** where `c` is significant: −10 to
  −41 % all points, −16 to −40 % sharp points, on 10 of 12 cameras.
  Measured.
- **The same camera is null on both targets** (`cam1`: `c` within 2 σ of
  zero, no gain on either), and `c_v < 0` on the other five on both. The
  shift follows the camera's optics. Measured.
- **`c` is not a camera property.** The plain target (smaller rings, σ̄ 1.3
  px) gives a `c_v` 1.3–2.8× the coded target's (σ̄ 2.2 px) on the same
  cameras. Measured; it is why `c` lives outside `CameraParams`.
- **The camera moves**: tilt_x by 1.4–4.0 σ and cy by 0.9–2.5 σ on the
  cameras with a gain. Measured.
- **Rig stage**: the term composes with the cover and adds most when the
  cover is modelled: both −6.5 % (coded) and −20 % (plain) against the
  cover alone; the term alone −3 % and −11 % against none. Measured.
- **Hold or refine `c` in the rig BA**: refining is 1.0–1.5 % better on the
  coded rig and identical on the plain rig. Measured; the default refines
  with the intrinsics.
- **Negative controls are not null.**
  - Untilted ring grids (`rtv3s_rg_*`, all features sharp, spread
    0.06–0.13): `c` within 2 σ of zero on 5 of 6 cameras, held-out −7 … +3
    %. One camera (`rtv3s_rg_small_cam2`) has `c_v` 3.9 σ from zero with a
    7 % gain, and its cy moves 6.8 σ of the fit without the term (σ(cy)
    grows ~8× with the term, so it is within the fit's own σ). Measured.
  - Machined plate (`ipgs_cam1..2`, untilted, spread 0.66–0.68): small but
    significant `c` (|c| 0.014–0.027, 6–12 σ), held-out −6 and −13 %, and
    the principal point moves 2–7 σ (its σ is 4–5 px there). Measured.
  - Hypothesis: the photometric ring centre has a blur-proportional bias
    on any optics, largest behind a tilted sensor; on the plate the term
    may also take up a field error correlated with blur. Decide with a
    synthetic render of rings through the detector at controlled blur and
    perspective, and with a plate capture at deliberately varied focus.
- **σ(c)**: on the tilted captures the stated σ is 2–5× the fold jackknife
  (a reproducible residual inflates the residual-scaled σ, and the
  jackknife cannot see it); on the plate the jackknife is up to 3.5× the
  stated σ. Neither is a repeatability; hypothesis, decided by a repeat
  capture split in halves.

## Ruled out before this term (not re-run)

Extra lens terms; tilt or principal-point substitution; a free residual
field at the observed pixels (the observation-evaluated field trap); a
blur-gradient centre correction; structured high-order σ fields; the
38-parameter field; detector-side fixes. A quadratic term in σ added
nothing over the linear one.

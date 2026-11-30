# The performance page

`.github/pages/performance/` is the Performance page of the project site:
a static `index.html` that renders a committed snapshot, `data.json`, and
the overlay images in `img/`. CI only deploys it; the snapshot is written by
hand, on a quiet machine, and committed.

## Regenerating the snapshot

From the repository root:

```bash
# The overlay view's images (Apache-2.0, OpenCV's stereo sample), checksum-
# verified into the suite image cache. `suite fetch` needs the tier-b
# feature; any download that matches regression/fetch/opencv_stereo.sha256
# into target/suite-images/opencv_stereo/ works as well.
cargo run --release -p vision-calibration-bench --features tier-b --bin calib-bench -- \
    suite fetch --only opencv_stereo

cargo run --release -p vision-calibration-bench --bin calib-bench -- \
    suite pages-perf --out .github/pages/performance/data.json \
    --images target/suite-images --overlay opencv_stereo:0:left01.jpg,right01.jpg
```

Options: `--repeats` (timed calibrations per entry and backend, default 5),
`--replicates` (Monte-Carlo redraws per synthetic entry, default 40; 0 drops
the section), `--backends` (default `tiny_solver,factrs`; the first produces
every non-timing number), `--only` to restrict the entries. The full run
takes about 20–30 minutes on a laptop; most of it is the factrs timings of
the hand-eye entries and the Monte-Carlo redraws of the joint rig entry.

## What it measures

Everything comes from the public regression suite (`regression/suite.toml`);
nothing from the private bench registry. The code is
`crates/vision-calibration-bench/src/suite/pages.rs`.

- **Accuracy** — each synthetic entry calibrated from its frozen
  observations and compared with `regression/truth/<id>.json`, per
  parameter, as error and error over the result's stated σ (the same
  numbers `suite check` gates at 5σ).
- **Real datasets** — each image entry's fit (views, corners, mean and RMS
  reprojection error, σ̂), the quality verdict of `analysis::assess` with
  default thresholds, and for a `measure_board` entry the held-out board
  measurement (`suite::measure`, the same as the stored reference's).
- **Uncertainty** — each synthetic entry's benchmark scene with its pixel
  noise redrawn (`Scene::build_with_noise_draw`: the same geometry and
  truth, fresh noise of the same level), calibrated, and the RMS of error over stated σ pooled per
  parameter group.
- **Speed** — the wall-clock of `ProblemInput::calibrate` (config merge,
  full calibration, covariance, export) per entry and backend, median of
  the repeats, and the largest parameter difference between the backends in
  units of the first one's σ.

All but the timings and the machine description (`meta`: CPU, cores, OS,
rustc, git commit, date, load average) is deterministic. The load average
is recorded because timings from a busy machine are slower; the page flags
it when it exceeds half the cores.

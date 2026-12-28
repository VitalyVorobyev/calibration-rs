# The performance page

`.github/pages/performance/` is the Performance page of the project site:
a static `index.html` that renders two committed files, the measured snapshot
`data.json` and the comparison with OpenCV `opencv.json`, and the overlay
images in `img/`. CI only deploys it. The snapshot is written by hand, on a
quiet machine, and committed; the comparison follows from committed result
files, on any machine.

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

The same command also writes `opencv.json`.

## Regenerating the comparison with OpenCV

```bash
cargo run -p vision-calibration-bench --bin calib-bench -- \
    suite pages-perf --opencv-only --out .github/pages/performance/data.json
```

This leaves `data.json` as it is. The comparison reads
`regression/results/<id>/{calibration-rs,opencv}.json`
(`crates/vision-calibration-bench/src/suite/opencv_page.rs`), so run it after
`suite bless` or after the harness. A unit test of the bench fails while
`opencv.json` does not follow from the results.

An entry is left out, with the reason on the page, when it has no OpenCV
result, or when `results/<id>/opencv.sha256` does not name the entry's current
observations: OpenCV then calibrated other corners. Run the harness after
`suite freeze`:

```bash
uv run --project tools/compare/opencv tools/compare/opencv/compare.py --only <id>
```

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

## Timing against Ceres Solver

`calib-bench ceres` times the library's bundle adjustment and Ceres Solver's
on the same problems. It needs CMake and an installed Ceres (2.1 or later;
`brew install ceres-solver`, `apt install libceres-dev`), builds
`tools/compare/ceres` itself, and takes about three minutes:

```bash
cargo run --release -p vision-calibration-bench --bin calib-bench -- \
    ceres --out target/ceres/ceres.json
```

It prints a Markdown table and writes every number behind it. With `--readme
README.md` it also replaces the table between `<!-- ceres table -->` and
`<!-- end of ceres table -->` there; the text around it states the range of the
ratios and the distances from the minimum, so read it again after a new run.
Run it twice on a quiet machine and publish only if both agree. It is not part
of CI, and nothing depends on Ceres.

- **Problems**: four suite entries, each from where the calibration workflow
  starts its last solve, and a synthetic six-camera rig with tilted sensors
  (fixed seed, 108,000 corners). Plain least squares, no bounds; the free
  parameters are the library's defaults. For the hand-eye entries the robot
  poses are taken as exact.
- **The same problem**: the bench writes the observations and the initial
  values to `target/ceres/problem.txt`, and the record holds the evidence:
  both costs at the start, both final costs, the distance of each solution
  from the minimum and the largest difference of a camera parameter, in σ.
- **The time** runs from the observations in memory to the solution, with the
  problem's setup and without reading files or a covariance, on one thread
  and on all cores; the two libraries take turns, and the median and
  quartiles are recorded.
- **Each library its own way**: Ceres has one static automatically
  differentiated cost per corner, quaternion manifolds, its default
  tolerances and the fastest of its direct linear solvers on that problem and
  thread count. The library has its default settings and stops within 0.01 σ
  of the minimum, closer than Ceres' defaults do, usually one linearization
  later. The record has the number of linearizations.
- **Build**: the Ceres program is built with `-O3`, the library with Cargo's
  default release profile, as an application gets it.

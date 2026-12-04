#!/usr/bin/env python3
"""Run the release-only gates: the parameter-uncertainty Monte-Carlo gates
and the other tests ``#[ignore]``d in the debug test run.

Builds every gate's test binary once (``cargo test --release --no-run``),
then runs the binaries directly, in parallel, each with ``--ignored``. A
line per gate is printed as it finishes and the full outputs follow, in
order; the exit status is non-zero if any gate fails.

    python3 scripts/uncertainty_gates.py               # every gate
    python3 scripts/uncertainty_gates.py focus laser   # gates whose line matches
    python3 scripts/uncertainty_gates.py --jobs 2      # at most two at a time
    python3 scripts/uncertainty_gates.py --list        # print the gates
    python3 scripts/uncertainty_gates.py --shard 2/8   # the 2nd of 8 equal-time shards
    python3 scripts/uncertainty_gates.py --tier quick  # all but the long gates

CI runs the shards on runners of their own, in parallel: on one 4-core
runner the whole set takes well over an hour. Pull requests run the quick
tier; the long gates (``LONG_SECONDS`` or more each) run in the Full CI
workflow, on every push to main and on a pull request labelled
``full-ci``.

Running the binaries directly (not one ``cargo test -p …`` per gate) keeps
the one build: cargo resolves features per invocation, and a single-package
invocation would rebuild what the joint build already compiled.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# (package, test target or "lib", test-name filters, seconds). Each gate runs
# that target's ignored tests, narrowed by the filters when there are any.
# The seconds are the gate's share of a 4-core CI runner (from the shards'
# logs: its time scaled by the share of the shard's gates it ran beside): they balance the CI
# shards (`--shard`), and the pool starts the longest first so they do not
# start last. Give a new gate its measured time; split a test target whose
# gates take over ~10 min between filters, so no shard waits on one gate.
Gate = tuple[str, str, tuple[str, ...], int]

# A gate this long or longer is in the long tier (see the module docstring).
LONG_SECONDS = 300

GATES: list[Gate] = [
    # 200 joint rig laser solves each, on every core.
    ("vision-calibration-bench", "rig_handeye_laserline_sigma", ("fisheye",), 1460),
    ("vision-calibration-bench", "rig_handeye_laserline_sigma", ("pinhole",), 830),
    # The compare_runs tests' Monte-Carlo gates, each on every core.
    ("vision-calibration-pipeline", "compare_runs_gates", ("rig_pose",), 430),
    (
        "vision-calibration-pipeline",
        "compare_runs_gates",
        ("independent_captures", "nested_runs"),
        415,
    ),
    ("vision-calibration-pipeline", "compare_runs_gates", ("sweep_over",), 350),
    # Measured 36 s locally beside 114 s for `sweep_over` (350 here): ~110.
    ("vision-calibration-pipeline", "compare_runs_gates", ("nested_small",), 110),
    ("vision-calibration", "rig_extrinsics_scheimpflug", (), 370),
    # 200 rig hand-eye solves each, on every core.
    ("vision-calibration-bench", "rig_handeye_sigma", ("_pinhole",), 360),
    ("vision-calibration-bench", "rig_handeye_sigma", ("_fisheye",), 360),
    # 50 paired solves under robot error.
    ("vision-calibration-bench", "rig_handeye_sigma", ("freed_extrinsics",), 120),
    # 36 captures on their own threads.
    (
        "vision-calibration-pipeline",
        "lib",
        ("analysis::residual_map::tests::residual_map_sweep_over_captures",),
        335,
    ),
    ("vision-calibration", "second_order_error", (), 200),
    ("vision-calibration", "rig_laser_uncertainty", (), 195),
    ("vision-calibration-optim", "robot_pose_priors", ("estimated_robot_sigma",), 195),
    ("vision-calibration", "triangulation_uncertainty", (), 165),
    # 200 four-camera rig solves with a cover's thickness free: 252 s on
    # one thread, 201 s on 12 local cores (the solves are mostly serial).
    ("vision-calibration-optim", "target_cover", (), 250),
    ("vision-calibration-optim", "uncertainty", (), 160),
    ("vision-calibration", "pose_uncertainty", (), 140),
    ("vision-calibration-optim", "feature_covariance", (), 120),
    ("vision-calibration-optim", "rig_laser_problem", (), 110),
    ("vision-calibration", "stereo_uncertainty", (), 105),
    ("vision-calibration", "handeye_frame_uncertainty", (), 100),
    (
        "vision-calibration-pipeline",
        "lib",
        (
            "analysis::residual_map::tests::residual_map_standard_error",
            "analysis::residual_map::tests::residual_map_finds_no_field",
        ),
        90,
    ),
    ("vision-calibration", "bundle_adjust_uncertainty", (), 75),
    ("vision-calibration", "metrology_uncertainty", (), 55),
    # 500 weighted and uniform planar calibrations through the dataset
    # runner: 25 s on 12 local cores (100 s CPU).
    ("vision-calibration-pipeline", "dataset_ringgrid_covariance", (), 60),
    ("vision-calibration-bench", "split_half_honesty", (), 45),
    ("vision-calibration-pipeline", "lib", ("analysis::next_view",), 45),
    ("vision-calibration", "compose_pipeline", (), 40),
    ("vision-calibration-pipeline", "lib", ("dataset_runner::seed",), 35),
    ("vision-calibration", "custom_residual", (), 30),
    ("vision-calibration", "dense_cloud_uncertainty", (), 30),
    ("vision-calibration", "quality_tilt_conditioning", (), 25),
    ("vision-mvg", "triangulation_cov", (), 20),
    ("vision-calibration-pipeline", "lib", ("analysis::cross_validation",), 20),
    ("vision-calibration-pipeline", "residual_map_end_to_end", (), 10),
    # 200 tilted planar solves with a free blur shift: 1.5 s on 12 local
    # cores (~15 s CPU).
    ("vision-calibration-optim", "blur_shift", (), 5),
    ("vision-calibration-pipeline", "lib", ("analysis::focus",), 5),
]


def label(gate: Gate) -> str:
    package, target, filters, _ = gate
    where = "--lib" if target == "lib" else f"--test {target}"
    return " ".join([f"-p {package}", where, *filters])


def shard(gates: list[Gate], index: int, count: int) -> list[Gate]:
    """The ``index``-th (1-based) of ``count`` shards of about equal time.

    Longest first, each gate goes to the shard with the least time so far: a
    deterministic split, so the shards of one run cover every gate once.
    """
    loads = [0] * count
    mine: list[Gate] = []
    for gate in sorted(gates, key=lambda g: -g[3]):
        lightest = loads.index(min(loads))
        loads[lightest] += gate[3]
        if lightest == index - 1:
            mine.append(gate)
    return mine


def build(gates: list[Gate]) -> dict[tuple[str, str], tuple[str, Path]]:
    """Build the gates' test binaries; map (package, target) to (executable, package dir)."""
    cmd = ["cargo", "test", "--release", "--locked", "--no-run", "--message-format=json-render-diagnostics"]
    for package in sorted({g[0] for g in gates}):
        cmd += ["-p", package]
    for target in sorted({g[1] for g in gates if g[1] != "lib"}):
        cmd += ["--test", target]
    if any(g[1] == "lib" for g in gates):
        cmd.append("--lib")
    print("+", " ".join(cmd), flush=True)
    out = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, text=True)
    if out.returncode != 0:
        sys.exit(out.returncode)
    found: dict[tuple[str, str], tuple[str, Path]] = {}
    for line in out.stdout.splitlines():
        msg = json.loads(line)
        if msg.get("reason") != "compiler-artifact" or not msg.get("executable"):
            continue
        if not msg.get("profile", {}).get("test"):
            continue
        target = msg["target"]
        # Every workspace crate lives in `crates/<package name>/`.
        pkg_dir = Path(msg["manifest_path"]).parent
        kind = "lib" if "lib" in target["kind"] else target["name"]
        found[(pkg_dir.name, kind)] = (msg["executable"], pkg_dir)
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("match", nargs="*", help="run only gates whose label contains one of these")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    parser.add_argument("--list", action="store_true", help="print the gates and exit")
    parser.add_argument(
        "--tier", choices=("quick", "long"),
        help=f"only the gates under {LONG_SECONDS} s (quick) or the others (long)",
    )
    parser.add_argument(
        "--shard", metavar="K/N",
        help="run only the K-th of N shards of about equal time (CI runs each on its own runner)",
    )
    args = parser.parse_args()

    gates = [g for g in GATES if not args.match or any(m in label(g) for m in args.match)]
    if args.tier:
        gates = [g for g in gates if (g[3] >= LONG_SECONDS) == (args.tier == "long")]
    if args.shard:
        try:
            index, count = (int(x) for x in args.shard.split("/"))
            if not 1 <= index <= count:
                raise ValueError
        except ValueError:
            parser.error(f"--shard takes K/N with 1 <= K <= N, not {args.shard!r}")
        gates = shard(gates, index, count)
    # The longest start first, so they do not start last.
    gates.sort(key=lambda g: -g[3])
    if args.list:
        print("\n".join(label(g) for g in gates))
        return 0
    if not gates:
        print(f"no gate matches {args.match}", file=sys.stderr)
        return 2

    binaries = build(gates)
    missing = [label(g) for g in gates if (g[0], g[1]) not in binaries]
    if missing:
        print("no test binary for: " + "; ".join(missing), file=sys.stderr)
        return 2

    def run(gate: Gate) -> tuple[int, float, str]:
        exe, pkg_dir = binaries[(gate[0], gate[1])]
        env = dict(os.environ, CARGO_MANIFEST_DIR=str(pkg_dir))
        start = time.monotonic()
        # cargo runs a test binary from its package directory; so do we.
        done = subprocess.run(
            [exe, "--ignored", *gate[2]], cwd=pkg_dir, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        return done.returncode, time.monotonic() - start, done.stdout

    results: dict[int, tuple[int, float, str]] = {}
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        futures = {pool.submit(run, g): i for i, g in enumerate(gates)}
        for future in as_completed(futures):
            i = futures[future]
            results[i] = future.result()
            code, took, _ = results[i]
            print(f"{'PASS' if code == 0 else 'FAIL'} {took:6.1f} s  {label(gates[i])}", flush=True)

    in_ci = bool(os.environ.get("GITHUB_ACTIONS"))
    for i, gate in enumerate(gates):
        code, took, output = results[i]
        title = f"{'PASS' if code == 0 else 'FAIL'} {took:.1f} s  {label(gate)}"
        print(f"::group::{title}" if in_ci else f"\n===== {title}")
        print(output, end="")
        if in_ci:
            print("::endgroup::")

    failed = [label(g) for i, g in enumerate(gates) if results[i][0] != 0]
    print(f"\n{len(gates) - len(failed)}/{len(gates)} gates passed")
    for name in failed:
        print(f"FAILED: {name}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

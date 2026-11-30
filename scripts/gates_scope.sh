#!/usr/bin/env bash
# Does the change reach the uncertainty gates? Writes `run=true` or
# `run=false` to $GITHUB_OUTPUT (stdout when unset).
#
#   BASE=<sha> scripts/gates_scope.sh
#
# BASE is the pull request's base or, on a push, the previous tip. The gates
# run for a change to the library crates (not the Python bindings or the CLI,
# which no gate uses), the Cargo manifests, the data, the gate scripts or the
# CI workflows; with no base to compare with, they run.
set -euo pipefail

out="${GITHUB_OUTPUT:-/dev/stdout}"
if [ -z "${BASE:-}" ] || [ "$BASE" = 0000000000000000000000000000000000000000 ] \
   || ! git fetch --no-tags --depth=1 origin "$BASE"; then
  echo "No base to compare with: the gates run."
  echo "run=true" >> "$out"
  exit 0
fi
changed=$(git diff --name-only "$BASE" HEAD)
relevant=$(grep -E '^(crates/|Cargo\.(toml|lock)$|data/|scripts/(uncertainty_gates\.py|gates_scope\.sh)$|\.github/workflows/ci(-full)?\.yml$|rust-toolchain|\.cargo/)' <<<"$changed" \
  | grep -vE '^crates/vision-calibration-(py|cli)/' || true)
if [ -n "$relevant" ]; then
  echo "The gates run for:"; echo "$relevant" | head -20
  echo "run=true" >> "$out"
else
  echo "No change reaches the gates: skipped."
  echo "run=false" >> "$out"
fi

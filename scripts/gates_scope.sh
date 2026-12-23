#!/usr/bin/env bash
# Does the change reach the uncertainty gates? Writes `run=true` or
# `run=false` to $GITHUB_OUTPUT (stdout when unset).
#
#   BASE=<sha> scripts/gates_scope.sh                        # a pull request
#   WORKFLOW=<file.yml> GATES=<name> scripts/gates_scope.sh  # a push to main
#
# A pull request is compared with its base. A push is compared with the last
# commit on main whose gates were in order in a push run of WORKFLOW; GATES
# is the name of the gate job there, without the shard. The previous tip
# would not do: its gates may have failed, or its run may have been replaced
# by a newer one while it waited. The other jobs of the run do not matter.
#
# The gates run for a change to the library crates (not the Python or
# JavaScript bindings or the CLI, which no gate uses), the Cargo manifests,
# the data, the gate scripts or the CI workflows. They also run whenever
# there is nothing to compare with: no run in order among the last 20, a
# failed API call, a commit that cannot be fetched, or a manual run.
#
# Needs `jq`, and `gh` with a token that has `actions: read` for a push.
# Test: python3 scripts/test_gates_scope.py
set -euo pipefail

# The gates of a run are in order when
# - the one job with the step "Decide on the uncertainty gates" succeeded, and
# - every shard k/N of the gate job succeeded, or all were skipped and the
#   step "No gates needed" says that this was the decision. That run was
#   itself compared with a commit in order.
# Runs without these steps, or with other job names, are not in order.
in_order='
  [ .jobs[] | select(.conclusion == "success")
    | [ .steps[]? | select(.conclusion == "success") | .name ]
    | select(index("Decide on the uncertainty gates")) ] as $decided
  | [ .jobs[] | select(.name | startswith($gates + " (")) ] as $shards
  | ($shards | length) as $n
  | ($decided | length) == 1 and $n > 0
    and if $decided[0] | index("No gates needed")
        then all($shards[]; .conclusion == "skipped")
        else ([ $shards[] | select(.conclusion == "success") | .name ] | sort)
             == ([ range(1; $n + 1) | "\($gates) (\(.)/\($n))" ] | sort)
        end'

# Prints the last commit on main with its gates in order; fails if there is
# none or a call fails.
last_in_order() {
  local api="repos/$GITHUB_REPOSITORY/actions" runs id sha jobs
  runs=$(gh api "$api/workflows/$WORKFLOW/runs?branch=main&event=push&per_page=20") || return 1
  runs=$(jq -r '.workflow_runs[] | "\(.id) \(.head_sha)"' <<<"$runs") || return 1
  while read -r id sha; do
    [ -n "$id" ] || return 1
    jobs=$(gh api "$api/runs/$id/jobs?per_page=100" < /dev/null) || return 1
    if jq -e --arg gates "$GATES" "$in_order" <<<"$jobs" > /dev/null; then
      echo "$sha"
      return
    fi
  done <<<"$runs"
  return 1
}

out="${GITHUB_OUTPUT:-/dev/stdout}"
base="${BASE:-}"
if [ -z "$base" ] && [ -n "${WORKFLOW:-}" ]; then
  base=$(last_in_order) || base=""
fi
if ! [[ "$base" =~ ^[0-9a-f]{40}$ ]] || ! git fetch --no-tags --depth=1 origin "$base"; then
  echo "No base to compare with: the gates run."
  echo "run=true" >> "$out"
  exit 0
fi
echo "Compared with $base."
# Without --no-renames, a file moved out of a crate is listed under its new
# path only.
changed=$(git diff --name-only --no-renames "$base" HEAD)
relevant=$(grep -E '^(crates/|Cargo\.(toml|lock)$|data/|scripts/(uncertainty_gates\.py|gates_scope\.sh)$|\.github/workflows/ci(-full)?\.yml$|rust-toolchain|\.cargo/)' <<<"$changed" \
  | grep -vE '^crates/vision-calibration-(py|cli|wasm)/' || true)
if [ -n "$relevant" ]; then
  echo "The gates run for:"; head -20 <<<"$relevant"
  echo "run=true" >> "$out"
else
  echo "No change reaches the gates: skipped."
  echo "run=false" >> "$out"
fi

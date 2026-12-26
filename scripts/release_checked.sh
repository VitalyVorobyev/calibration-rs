#!/usr/bin/env bash
# May the commit $GITHUB_SHA, checked out here, be released? Succeeds when CI
# and Full CI have both passed on its files. Each has passed when
#
# - a push run of the workflow succeeded on this very commit, or
# - a successful run of it, for a pull request from a branch of this
#   repository, tested a merge commit with the same tree and ran its
#   uncertainty gates, all of them successfully. Such a run leaves an artifact
#   `checked-tree-<tree>` (CI) or `full-checked-tree-<tree>` (Full CI, label
#   `full-ci`) for three days. A pull request compares its gates only with its
#   base, so a skipped gate says nothing about the release.
#
# Whatever is missing, unclear or fails, the answer is no.
#
# Needs `jq`, and `gh` with a token that has `actions: read`.
# Test: python3 scripts/test_release_checked.py
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/pr_run.sh"

# Prints the address of a successful push run of the workflow file $1 on the
# commit.
push_run() {
  local runs
  runs=$(gh api "$api/workflows/$1/runs?head_sha=$GITHUB_SHA&event=push&status=success&per_page=20") || return 1
  jq -er --arg sha "$GITHUB_SHA" --arg path ".github/workflows/$1" 'first(.workflow_runs[]
    | select(.head_sha == $sha and .event == "push" and .path == $path
      and .conclusion == "success")) | .html_url' <<<"$runs"
}

# Succeeds when the run $1 has gate jobs, named `$gates (k/n)`, and every one
# succeeded.
# shellcheck disable=SC2329 # called by pr_run
gates_passed() {
  local jobs
  jobs=$(gh api "$api/runs/$1/jobs?per_page=100") || return 1
  jq -e --arg gates "$gates" '[.jobs[] | select(.name | startswith($gates + " ("))]
    | length > 0 and all(.[]; .conclusion == "success")' <<<"$jobs" > /dev/null
}

# accept <workflow file> <name> <artifact prefix> <name of the gate jobs>
accept() {
  local url gates=$4
  if url=$(push_run "$1"); then
    echo "$2 passed on the push of this commit: $url"
  elif url=$(pr_run "$3$tree" "$1" gates_passed); then
    echo "$2 passed on a pull request with the same files: $url"
  else
    echo "::error::$2 has not passed on $GITHUB_SHA, neither on its push nor on a pull request with the same files and all gates run; tag a commit of main once both workflows are green"
    return 1
  fi
}

head=$(git rev-parse HEAD)
if [ "$head" != "$GITHUB_SHA" ]; then
  echo "::error::the checkout is at $head, not at the tagged commit $GITHUB_SHA"
  exit 1
fi
tree=$(git rev-parse 'HEAD^{tree}')

# Both are checked, so that both errors show.
status=0
accept ci.yml CI checked-tree- "Uncertainty gates" || status=1
accept ci-full.yml "Full CI" full-checked-tree- "Long uncertainty gates" || status=1
exit "$status"

#!/usr/bin/env bash
# Has a pull request already checked the files of this push to main? Writes
# `checked=true` or `checked=false` to $GITHUB_OUTPUT (stdout when unset).
#
# It has when a successful run of ci.yml, for a pull request from a branch of
# this repository, tested a merge commit with the same tree. Such a run leaves
# an artifact `checked-tree-<tree>` for three days, unless the change was only
# documentation. The workflow files are part of the tree, so that run had the
# jobs and commands of this push.
#
# Only main saves the caches that pull requests restore. The answer is
# therefore `false` unless a push has run every job in the last three days and
# no file that decides a cache key has changed since.
#
# Whatever is missing, unclear or fails, the answer is `false`.
#
# Needs `jq`, and `gh` with a token that has `actions: read`.
# Test: python3 scripts/test_checked_tree.py
set -euo pipefail

api="repos/$GITHUB_REPOSITORY/actions"
cache_files=(':(glob)**/Cargo.toml' ':(glob)**/Cargo.lock' ':(glob)**/bun.lock'
  ':(glob)rust-toolchain*' .cargo regression/fetch regression/suite.toml .github/workflows/ci.yml)
# A run of every job. The names are those of ci.yml.
ran_every_job='[.jobs[] | select(.name == "Changed paths" and .conclusion == "success")]
  | length == 1 and all(.[].steps[]; .name != "A pull request checked this tree" or .conclusion == "skipped")'

# Prints the address of a pull request run that checked the tree $1.
checked_by() {
  local found id run
  found=$(gh api "$api/artifacts?name=checked-tree-$1&per_page=20") || return 1
  found=$(jq -r '.artifacts[] | select(.expired == false) | .workflow_run
    | select(.head_repository_id == .repository_id) | .id' <<<"$found") || return 1
  for id in $found; do
    run=$(gh api "$api/runs/$id") || return 1
    jq -er 'select(.event == "pull_request" and .path == ".github/workflows/ci.yml"
      and .conclusion == "success") | .html_url' <<<"$run" && return
  done
  return 1
}

# Succeeds when a recent push has saved the caches that this commit would save.
caches_are_current() {
  local since runs id sha jobs
  since=$(jq -rn 'now - 3 * 86400 | todate') || return 1
  runs=$(gh api "$api/workflows/ci.yml/runs?branch=main&event=push&status=success&created=%3E$since&per_page=50") || return 1
  runs=$(jq -r '.workflow_runs[] | "\(.id) \(.head_sha)"' <<<"$runs") || return 1
  while read -r id sha; do
    [ -n "$id" ] || return 1
    jobs=$(gh api "$api/runs/$id/jobs?per_page=100") || return 1
    if jq -e "$ran_every_job" <<<"$jobs" > /dev/null; then
      git fetch --quiet --no-tags --depth=1 origin "$sha" || return 1
      git diff --quiet "$sha" HEAD -- "${cache_files[@]}"
      return
    fi
  done <<<"$runs"
  return 1
}

checked=false
if ! run=$(checked_by "$(git rev-parse 'HEAD^{tree}')"); then
  echo "No pull request run has checked this tree: every job runs."
elif ! caches_are_current; then
  echo "$run checked this tree, but the caches of main are due: every job runs."
else
  echo "$run checked this tree."
  checked=true
fi
echo "checked=$checked" >> "${GITHUB_OUTPUT:-/dev/stdout}"

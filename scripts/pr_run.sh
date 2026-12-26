# Sourced by `checked_tree.sh` and `release_checked.sh`: the lookup of a pull
# request run by the artifact it left.
#
# Needs `jq`, and `gh` with a token that has `actions: read`.

api="repos/$GITHUB_REPOSITORY/actions"

# pr_run <artifact> <workflow file> <check>
#
# Prints the address of a successful pull request run of the workflow, from a
# branch of this repository, that left the artifact and passes
# `<check> <run id>`; fails if there is none or a request fails. It is called
# in conditions, where `set -e` is off: every failure is handled here.
pr_run() {
  local found id run url
  found=$(gh api "$api/artifacts?name=$1&per_page=20") || return 1
  found=$(jq -r '.artifacts[] | select(.expired == false) | .workflow_run
    | select(.head_repository_id == .repository_id) | .id' <<<"$found") || return 1
  for id in $found; do
    run=$(gh api "$api/runs/$id") || return 1
    url=$(jq -er --arg path ".github/workflows/$2" 'select(.event == "pull_request"
      and .path == $path and .conclusion == "success") | .html_url' <<<"$run") || continue
    "$3" "$id" || continue
    echo "$url"
    return
  done
  return 1
}

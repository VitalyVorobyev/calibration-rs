# Release Runbook

The procedure for cutting a `calibration-rs` release. Which number to bump
is AGENTS.md §8, standard SemVer: a release that breaks the public API, a
JSON schema or the meaning of a result is a major, an additive one a minor,
a fix a patch. Breaking changes are batched into one major rather than
spread across several; through the `1.0.0-rc.*` series there are none,
save those the maintainer took deliberately, each merged with the
`semver-break-accepted` label and listed under `### Breaking` in the
CHANGELOG. 1.0.0 follows an rc that needed none.

## 1. Procedure

### 1.1 Bump the version sources (one commit)

All five move together — a missed one ships a mismatched PyPI wheel, breaks
the private examples or stops the release at its first gate:

1. `Cargo.toml`: `[workspace.package] version`.
2. `Cargo.toml`: every `version = "…"` pin in `[workspace.dependencies]` that
   has a `path = "./crates/…"` (grep for it).
3. `crates/vision-calibration-py/pyproject.toml`: `[project] version`. It is
   not wired to the workspace version; `release-pypi.yml` fails its
   `Verify tag/version sync` job (tag, workspace, py crate and pyproject must
   all match) and no wheel is built if it drifts.
4. `crates/vision-calibration-examples-private/Cargo.toml`: the package
   `version` and every path-dep `version = "…"` pin in it. The crate is
   outside the workspace and CI, so a stale pin breaks only the private
   examples.
5. `apps/studio/Cargo.toml`: `[workspace.package] version`, Calibration
   Studio's, which its installers carry. `release.yml` refuses a tag it does
   not match.

Also move the install snippets. Through the rc series they carry the full
version: `vision-calibration = "1.0.0-rc.N"`, `pip install --pre
vision-calibration` and `cargo install vision-calibration-cli --version
1.0.0-rc.N`. At 1.0.0 they become `vision-calibration = "1"`, plain `pip
install vision-calibration` and plain `cargo install vision-calibration-cli`
(drop the "release candidate" notes beside them), and the pyproject
classifier moves from `Development Status :: 4 - Beta` to
`5 - Production/Stable`. Find them with:

```bash
grep -rnE 'vision-calibration = |pip install|cargo install vision-calibration-cli|1\.0\.0-rc' \
  README.md crates/*/README.md book/src crates/vision-calibration-py/pyproject.toml
```

Then refresh the lockfiles:

```bash
cargo build --workspace
cargo build --manifest-path apps/studio/Cargo.toml --workspace   # committed app Cargo.lock
```

The app's `vision-calibration` path deps (in `crates/studio-core`) carry no
`version` constraint; if one is ever added, bump it in step 2 too.

### 1.2 Update the CHANGELOG

Rename `[Unreleased]` to `[X.Y.Z] - YYYY-MM-DD` and open a fresh empty
`[Unreleased]` above it. Releases older than the previous minor family live
verbatim in `docs/changelog/<version>.md`, one file per release, indexed under
"Older releases" at the bottom of `CHANGELOG.md` with absolute repository
links (`…/blob/main/docs/changelog/<version>.md`), since the CHANGELOG also
renders outside the repository; archive a family there when it leaves the
active window.

### 1.3 Run the checks locally

All must pass before tagging. First the full gate list of AGENTS.md §3,
every line: its doc build is the one `publish-docs.yml` runs after merge,
so a broken intra-doc link shows up here rather than on the live site.
Then:

```bash
# Version sources agree.
grep -RHn 'version = "' Cargo.toml \
    crates/vision-calibration-py/pyproject.toml \
    crates/vision-calibration-examples-private/Cargo.toml \
  | grep -v 'edition\|rust-version'

# Python extension build and tests (release-pypi.yml repeats them).
maturin develop -m crates/vision-calibration-py/Cargo.toml
python -m unittest discover -s crates/vision-calibration-py/tests -p "test_*.py"
python3 scripts/check_pyi_coverage.py --check
python3 scripts/check_binding_parity.py --check

# Acceptance on the private registry (CI checks the public datasets through
# the regression suite). The laser datasets hard-fail without `laser`.
cargo run --release -p vision-calibration-bench --features "tier-b laser" \
  --bin calib-bench -- accept

# Publish dry-run in the §2 order. Read §3 for how to interpret it.
for c in vision-calibration-core vision-geometry vision-calibration-dataset \
         vision-calibration-detect vision-calibration-linear \
         vision-calibration-optim vision-mvg vision-calibration-pipeline \
         vision-calibration vision-calibration-cli; do
  echo "=== $c ==="; cargo publish -p "$c" --dry-run --locked
done
```

Check every published crate against its last release
(`cargo install cargo-semver-checks`). The tool reads the new version from
the manifests and applies SemVer: a reported break in a minor or a patch
means the release must be a major (and none is allowed through the rc
series). Items marked `#[doc(hidden)]` are workspace-internal and
exempt. `release.yml` runs the same command before publishing and stops the
release on a break.

```bash
cargo semver-checks --workspace --exclude vision-calibration-bench \
  --exclude vision-calibration-py --exclude vision-calibration-wasm
```

A crate not yet on crates.io has no baseline; exclude it here and in
`release.yml` until its first release.

**The release check binds only from 1.0.0 on.** cargo-semver-checks takes
as baseline the last crates.io release that is not a pre-release (the
latest 0.x while the rc series runs), and it reads any change from a
pre-release or across a major version as a major release, for which it runs
none of its breaking-change lints. A `1.0.0-rc.N` release therefore passes
this check whatever it breaks (cargo-semver-checks 0.51,
`check_release.rs`: `classify_minimum_semver_version_change`); from 1.0.1
on, it compares with 1.0.0 as a patch or a minor and binds.

What binds through the rc series is the `semver-rc` job of `ci.yml`: on
every pull request it runs the command above with `--baseline-rev` set to
the commit the pull request merges into and `--release-type minor` (stated,
because the versions would make it a major again), so a pull request that
breaks the public API fails. To check a branch locally the same way:

```bash
cargo semver-checks --workspace --baseline-rev origin/main --release-type minor \
  --exclude vision-calibration-bench --exclude vision-calibration-py \
  --exclude vision-calibration-wasm
```

A break the maintainer has decided to take (a one-off before 1.0.0, or the
breaks batched for a major) is merged with the `semver-break-accepted`
label on its pull request: the job is skipped for that pull request (close
and reopen it after adding the label; a re-run sees the labels of the first
run), and the next pull requests compare against a main that already
contains it. Nothing else silences the job. Keep its
excludes in step with the command above.

Also confirm on crates.io, once per crate in §2, that the crate exists and has
a Trusted Publisher entry (§4). There is no CLI for this.

### 1.4 Tag

The tag is `vX.Y.Z` and must equal the workspace and pyproject versions.
Tag a commit of main, or for a patch a commit of a `release/X.Y` branch
(below), on whose files both CI and Full CI (`ci-full.yml`: Windows and the
long uncertainty gates) have passed; `release.yml` refuses any other. For
each of the two workflows, `scripts/release_checked.sh` accepts

- a green run on the push of the tagged commit itself, or
- a green run on a pull request from a branch of this repository that tested
  a merge commit with the same tree and ran its uncertainty gates, all of
  them green. The run leaves its mark for three days; after that only a push
  run counts.

So label the release pull request `full-ci`, merge it once CI and Full CI
are green, and tag the merge commit at once: it need not wait for the runs
on main. The ruleset on main requires `CI passed` and an up-to-date branch,
not Full CI, so wait for that one yourself. A run by hand does not count.

Neither workflow tests on macOS: run `cargo test --workspace --all-features`
on a Mac first. The release's macOS jobs (wheel, installer) may wait for a
runner; `gh run rerun <id> --failed` retries them.

```bash
git tag vX.Y.Z
git push origin vX.Y.Z
```

Do not sign or amend after pushing. If a workflow fails mid-release, fix
forward and re-run it: the crates.io and npm jobs skip versions already
published. The workflows do not wait for each other, so a failure in the npm
one leaves the crates and the wheels alone.

Workflows fired by the tag push:

| Workflow | Produces |
|---|---|
| `release.yml` | CI and Full CI passed on the tagged files, fmt / clippy / test gates, then publishes the §2 crates to crates.io in order, then a GitHub release with generated notes (a pre-release for a tag with a pre-release part, such as `-rc.N`) |
| `release-pypi.yml` | tag/version check, Python runtime tests, wheels (Linux, macOS, Windows; abi3-py310) and sdist, then PyPI upload |
| `release-npm.yml` | tag/version check, CI and Full CI passed on the tagged files, then `@vitavision/calibration` built by `scripts/build_npm.sh`, tested and published to npm (`latest`, or `next` for a pre-release); skipped with a warning while the package is not on npm (§5), and when the version already is |
| `app-bundle.yml` | called by `release.yml` after the GitHub release exists: unsigned Calibration Studio installers for macOS arm64 (`.dmg`), Windows x64 (`.msi`, `-setup.exe`) and Linux x86_64 (`.deb`, `.rpm`, AppImage), and `calibration-studio-server` for x86_64 and aarch64 Linux, attached to the release with a `SHA256SUMS.txt`; by hand, the files stay on the run unless `tag` names an existing release |
| `publish-docs.yml` | rebuilds and deploys the docs site |

None of them push back to `main`.

**A patch from a release branch.** When main already holds work for the
next minor, a patch may be cut from a branch `release/X.Y` instead:

1. The fix is merged to main first, with its tests.
2. Branch from the last tag of the family (`git switch -c release/X.Y
   vX.Y.Z`) and cherry-pick the fix (`git cherry-pick -x`), plus only what
   CI needs to pass. Nothing additive: §1.3's semver check must pass as a
   patch.
3. The branch needs its own runs. It has no pull request, so `release.yml`
   looks for push runs of exactly the tagged commit; a run by hand does not
   count. CI and Full CI start on a push only for the branches in their
   `on.push.branches`, read from the pushed commit, so that list in `ci.yml`
   and `ci-full.yml` must name `release/**` on the branch itself.
4. Bump, changelog and checks as in §1.1 to §1.3 on the branch, then push it
   and tag the pushed commit once both workflows have passed on it. A commit
   added later needs its own runs.
5. The tag deploys the branch's book over main's. When that deployment is
   done, publish main's again: `gh workflow run publish-docs.yml --ref main`.
6. Copy the release's changelog entry to main in a pull request, and take
   what it lists out of main's `[Unreleased]`. Main keeps its own version
   until its next release; the branch is not merged back.

## 2. Publish order

`release.yml` publishes in this order (leaf crates first, facade last):

1. `vision-calibration-core`
2. `vision-geometry` (core)
3. `vision-calibration-dataset`, `vision-calibration-detect` (no workspace deps)
4. `vision-calibration-linear` (core, geometry)
5. `vision-calibration-optim` (core)
6. `vision-mvg` (core, geometry)
7. `vision-calibration-pipeline` (core, linear, optim, geometry, dataset, detect)
8. `vision-calibration` (facade)
9. `vision-calibration-cli` (facade): the `vcal` program

`vision-calibration-py` ships to PyPI through `release-pypi.yml` and
`vision-calibration-wasm` to npm through `release-npm.yml`
(`publish-docs.yml` also builds it into the book); the bench and
examples-private crates are not published. Dev-dependencies do not constrain
the order (`cargo publish` strips them). The job waits 20 s between publishes
for index propagation.

## 3. Reading the dry-run

`cargo publish --dry-run` strips path dependencies and resolves workspace deps
against the crates.io index. On a lockstep bump the new version is not on the
index, so every crate with a workspace dependency fails with
`candidate versions found which didn't match: X.Y.Z, …`. That is expected;
only crates without workspace dependencies (`core`, `dataset`, `detect`) pass.

Any other failure, in particular a compile error such as `E0432`, is a hard
stop: it means a crate uses an item that the registry copy of its dependency
lacks. Do not loosen the `[workspace.dependencies]` pins to the previous
version to silence it.

Adding a public item to a crate at an already-published version causes exactly
this failure for its dependents. Once a crate has a version on crates.io, any
public-surface change must ride a workspace-wide version bump.

## 4. Trusted Publishing (per crate)

crates.io Trusted Publishing (OIDC, no long-lived token) is configured per
crate. Each crate in §2 needs an entry with:

- Repository: `VitalyVorobyev/calibration-rs`
- Workflow: `release.yml`
- Environment: `crates-io`

When a crate joins the publish set:

1. Publish it manually once (`cargo publish -p <crate>` with a real token, or
   ask a crates.io owner). The Trusted Publisher UI exists only for crates
   that already exist. Do it right after the tagged release that published
   its workspace dependencies at the same version: `cargo publish` resolves
   them against crates.io, so before that release it fails on any
   dependency item or feature the registry copy lacks (a crate that needs a
   feature or item its dependency gained in this release cannot publish
   against the previous release).
2. Add the Trusted Publisher entry on its crates.io settings page.
3. The next tagged release then publishes it automatically.

Until then `release.yml` warns and skips a crate whose index lookup returns
404, so the crate sits unpublished across the release without failing it. Add
the new crate to the `crates` array in `release.yml` and to §2 and the dry-run
loop above.

## 5. The npm package

`@vitavision/calibration` is `crates/vision-calibration-wasm` without its
feature `detect`, built by `scripts/build_npm.sh` into the crate's `pkg-npm/`.
Its version is the workspace's: there is no version to bump. After the first
publish, `release-npm.yml` publishes it over npm Trusted Publishing (OIDC, no
token), which also attaches the provenance.

npm adds a trusted publisher only to a package that exists, so the first
version is published by hand, once, by an owner of the `@vitavision` scope.
Until then `release-npm.yml` warns and succeeds. Do it from the tag of the
first release that has the package, after that release's workflows are done:

```bash
git switch --detach vX.Y.Z
scripts/build_npm.sh
WASM_PKG=crates/vision-calibration-wasm/pkg-npm \
  node --test crates/vision-calibration-wasm/tests/package.test.mjs
npm login
npm publish ./crates/vision-calibration-wasm/pkg-npm --access public
npm trust github @vitavision/calibration --file release-npm.yml \
  --repo VitalyVorobyev/calibration-rs --env npm --allow-publish
npm trust list @vitavision/calibration
```

`npm trust` needs npm 11.15 or newer and two-factor authentication; the same
entry can be made on npmjs.com, in the package's settings under Trusted
Publisher (GitHub Actions, workflow `release-npm.yml`, environment `npm`).
This first version has no provenance: npm signs it only in CI. The entry is
first used by the next release; if it is wrong, only the npm job fails, and it
can run again once the entry is right.

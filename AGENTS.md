# AGENTS.md — calibration-rs

The working rules for this repository, for people and agents alike. Design
reasons live in the [ADRs](docs/adrs/README.md), open work in the
[backlog](docs/backlog.md), direction in the [ROADMAP](docs/ROADMAP.md); the
[developer docs map](docs/README.md) lists the rest.

## 1) Project

A Rust workspace for **end-to-end camera calibration**: math primitives and
camera models, closed-form initialization, non-linear refinement with
parameter uncertainty, calibration workflows, multiple-view geometry, a facade
crate, Python and JavaScript bindings and an app, Calibration Studio (desktop
and browser). The published crates, the PyPI package, the npm package
(`vision-calibration-wasm`, published as `@vitavision/calibration`) and the
unpublished tools (`vision-calibration-bench`, `xtask`) are the workspace
members in the root `Cargo.toml`; `vision-calibration-examples-private` lives
outside the workspace and path-pins the published crates.

Priorities, in order: **correctness and numerical stability**, **determinism**
(same inputs + seed → same outputs), **clarity of use**, **performance**, and
**API stability** of the facade and the JSON schemas.

## 2) Layering

The workspace is a strict layered DAG ([ADR 0006](docs/adrs/0006-layered-crate-architecture.md)).

| Crate | May depend on | Holds |
|---|---|---|
| `vision-calibration-core` | — | math aliases, `linalg` numerics, camera models, RANSAC, synthetic generators, calibration value types (`CalibratedRig`, `LaserPlane`) |
| `vision-geometry` | core | deterministic two-view solvers |
| `vision-calibration-linear` | core, geometry | closed-form / linear initialization |
| `vision-calibration-optim` | core | NLLS IR, factors, robust kernels, solver backends, covariance |
| `vision-mvg` | core, geometry, optim | MVG pipelines: robust pose, triangulation, BA, rectification, dense stereo |
| `vision-calibration-dataset` | — | `DatasetSpec` manifest, validator, folder sniffer |
| `vision-calibration-detect` | — | target detectors (`DetectorConfig`), detection cache; plain arrays at its boundary |
| `vision-calibration-pipeline` | core, linear, optim, geometry, dataset, detect | sessions, problem types, `dataset_runner`, analysis |
| `vision-calibration` | all of the above | the facade: re-exports only, no logic |
| `vision-calibration-cli` | the facade | the `vcal` program: a thin command layer over the facade |
| `vision-calibration-py` | the facade, the CLI | PyO3/maturin bindings; the `vcal` console script runs the CLI |
| `vision-calibration-wasm` | the facade | wasm-bindgen bindings for a browser or Node, JSON in and out, no logic; on npm as `@vitavision/calibration`, without target detection; the published book loads the whole module ([ADR 0040](docs/adrs/0040-webassembly.md)) |
| `vision-calibration-bench` | facade, pipeline, core, optim, dataset, linear; detect (feature `tier-b`), `vision-metrology` (feature `laser`) | benchmarks, acceptance, the public regression suite |
| `xtask` | core, optim, dataset, detect, pipeline (their `schemars` features), bench (feature `schema`) | the repository's tasks: `emit-schemas`, `check-docs`, `check-api` |

`linear` and `optim` are peers (no edge either way). The pipeline does not
depend on `vision-mvg`; the facade re-exports it.

**API exposure.** The facade is the compatibility boundary: module-first, each
symbol reachable by one path (not at module, top level and prelude at once).
What workspace crates need from each other but users do not is
`#[doc(hidden)]` and outside the semver promise. Lower crates are sharp tools:
small, documented APIs.

## 3) Quality gates

Run before opening a PR; CI runs the same:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --all-features --no-deps
cargo xtask check-docs                    # user-facing docs (§9)
cargo xtask check-api                     # public types are growable or allowlisted (§4)
cargo xtask emit-schemas --check          # when config, input, export or suite-file types change
python3 -m compileall crates/vision-calibration-py/python/vision_calibration
python3 scripts/check_pyi_coverage.py --check      # when the Python surface changes
python3 scripts/check_binding_parity.py --check    # when a public capability changes
```

CI (`.github/workflows/ci.yml`) runs on every pull request, on Linux, and
also runs heavier jobs; run the ones your change touches locally. Full CI
(`ci-full.yml`) adds the Windows tests and the long uncertainty
gates: it runs on every push to main and on a pull request labelled
`full-ci` (label a platform-specific change, or one that moves a long
gate), and a release refuses a commit unless CI and Full CI have both
passed on it, or on a pull request with the same files.

A pull request merges only with `CI passed` (the last job of `ci.yml`,
which needs all the others) green and up to date with main; the ruleset on
main enforces both. Label the release pull request `full-ci`: then the tag
need not wait for the runs on main
([runbook §1.4](docs/RELEASE-RUNBOOK.md#14-tag)).

No CI job tests on macOS: run `cargo test` there before merging a change
that could behave differently on it.

* MSRV (`--locked` on the `rust-version` toolchain) and `semver-rc` (§8);
* `wasm32-unknown-unknown` ([ADR 0040](docs/adrs/0040-webassembly.md)): core
  and dataset build without a JavaScript host, the facade builds, the
  workflows run under Node (`wasm-pack test --node --release
  crates/vision-calibration-bench --locked --test wasm`), and the JavaScript
  module does what its test says (`wasm-pack build
  crates/vision-calibration-wasm --target web --profile wasm --locked`, then
  `node --test crates/vision-calibration-wasm/tests/package.test.mjs`), and so
  does the npm package, with its TypeScript types (`scripts/build_npm.sh`,
  then the tests in that folder with
  `WASM_PKG=crates/vision-calibration-wasm/pkg-npm`). The types are generated:
  after a change to a planar or interchange schema, `bun run
  generate:wasm-types` in `apps/studio`;
* the KUKA detector tests: `data/kuka_1/01.png` (Git LFS, or the pinned
  download in CI), then `cargo test -p vision-calibration-detect --lib --
  --ignored`;
* the regression suite (`calib-bench suite check` on both backends,
  `suite compare`) and the suite images' checksums;
* the uncertainty gates: `python3 scripts/uncertainty_gates.py` lists the
  release-only `--ignored` tests, builds them once and runs them in
  parallel; a new Monte-Carlo test is `#[ignore]`d and added there with
  its time from a CI log, which balances CI's equal-time shards
  (`--shard K/N`, one runner each); a gate of 3 min or more goes into the
  long tier (`--tier long`, Full CI). They run only when a change reaches
  the library crates, the manifests or the data; on main, a push is
  compared with the last commit whose gates passed, whatever the other
  jobs did (`scripts/gates_scope.sh`);
* the install smoke test (the wheel's examples and `vcal` outside the
  checkout) and the Python runtime tests;
* the app jobs (§12).

**The CI budget.** A pull request's CI finishes within 20 minutes of the
push, 15 when no runner queue intervenes; Full CI within 60. Every job
sets `timeout-minutes` (20 in CI, 60 in Full CI), so an overrun fails
instead of stretching the run. Time is the scarce resource, not runners:
a job or gate that would break the budget is split, sharded or moved to
Full CI, and its test is never weakened to fit (no fewer Monte-Carlo
trials, no looser tolerance). A time that decides where something runs is
measured on a CI runner, from its log, never on a local machine with
three times the cores. A change to the code of a long gate is labelled
`full-ci`.

A push to main skips the CI jobs that a pull request has run on the same
files: a green CI run that tested a merge commit with the same tree, the
workflows included (`scripts/checked_tree.sh`). So a green CI run on main
still means that every check passed on that tree, which the release check
(`scripts/release_checked.sh`) relies on; the step "Has a pull request
checked this tree" names the run. The uncertainty gates and Full CI do not
follow this rule. Every job runs when the pull request was behind main, when
a manifest, a lock file or `ci.yml` changed, and once in three days, because
only main saves the caches.

No new warnings; `#[allow(...)]` only with a stated reason.

## 4) Coding conventions

* **Naming** — problem types `<Name>Problem` with `<Name>Config` /
  `<Name>Export`; steps, options, results and poses follow
  [ADR 0024](docs/adrs/0024-api-vocabulary.md) (`step_<action>`,
  `<Stage><Action>Options`, `Init` never `Initialize`, `<frame>_se3_<frame>`,
  [ADR 0009](docs/adrs/0009-coordinate-and-pose-conventions.md)).
  In Python, a Rust enum with data is a `TypeAlias` union named after the
  enum and one frozen dataclass per variant, named `<Variant><Noun>`: the
  variant's tag in CamelCase, then the noun the union names
  (`BrownConradyDistortion`, `NestedRelation`, `UnavailableCovariance`). A
  variant that wraps a named Rust struct takes the struct's name
  (`HeldOutScore`); the "none" or "not available" variant is `No<Noun>`
  (`NoDistortion`, `NoDifferenceTest`).
* **Public types** — a public struct with public fields, and a public
  enum, is `#[non_exhaustive]` with a constructor, unless its shape is fixed
  by definition; then `xtask/api_exhaustive.toml` names it with the reason.
  Config-field rustdoc gives units, valid range and why the default is what
  it is.
* **Config shape** — grouped by stage, shared stage structs reused, one name
  per concept; field semantics explicit and mode-safe.
* **Numerics** — `vision_calibration_core::Real` (`f64`) throughout;
  normalize where the algorithm requires it (DLT, 8-point); detect degenerate
  configurations and return an error.
* **Errors** — `Result` for user-facing APIs; `assert!` only for internal
  invariants; no panics in pipeline/CLI paths on invalid input. Outside tests,
  an `unwrap()` / `expect()` says why it cannot fail;
  `T::from_f64(c).unwrap()` for factor constants is the exception.
* **Optimization** — residual kernels generic over `T: RealField` for
  autodiff; rotations on Lie-group manifolds; document any finite-difference
  step size.
* **Hot paths** — no per-point heap allocations in tight loops; reuse
  buffers; fixed-size matrices for tiny systems; no repeated `svd`/`sqrt` in
  inner loops. If performance could change meaningfully, add a benchmark or
  state the rationale.
* **Design** — SOLID, one source of truth per concept, the simplest design
  that meets the actual requirement, illegal states unrepresentable
  (enum-with-payload over discriminator + parallel fields).

## 5) Results contract

What every result promises, whichever workflow produced it:

* **Deterministic** — explicit RNG seeds (never `thread_rng` in
  algorithms); deterministic ordering (no `HashMap` iteration order in public
  results); no wall-clock or `Instant` values in results or exports.
* **No silent defaults** — nothing that changes a result's meaning (frame
  and pose conventions, image pairings, model choices) is guessed or
  auto-corrected: ambiguity and unsupported combinations are typed errors,
  raised before any expensive work. Tuning parameters with safe defaults are
  not ambiguity.
* **Uncertainty is part of the result**
  ([ADR 0026](docs/adrs/0026-parameter-uncertainty.md)). A refiner or problem
  type returns the covariance of what it estimates, or a typed reason it is
  unavailable; a quantity derived from a calibration propagates it. A change
  that alters results is measured first and stays opt-in until the evidence
  is in.
* **The export is the wire contract**
  ([ADR 0012](docs/adrs/0012-export-contract.md)): JSON with a published
  schema.

## 6) Testing

Every algorithmic change ships with tests:

* synthetic ground-truth tests for new solvers and refiners (the proof-pack
  standard in [`docs/notes/`](docs/notes/README.md));
* edge cases: noise, partial observations, degenerate configurations;
* Monte-Carlo agreement for every new or changed σ;
* JSON round-trips for new config/input/output structs;
* regression tests for pipeline outputs (within tolerance);
* for a numerical bug fix, a test that fails before the fix and passes after.

Tolerances: ~5 % for linear init, < 1 % after optimization.

**Golden fixtures** (`crates/vision-calibration-bench/tests/golden/`) pin the shape
of every export, session, default config and the manifest: the key paths and
value types, not the numbers. A failing `golden_shapes` test means a wire
format changed. An added optional field (`serde(default)`, skipped when
absent) keeps the version: regenerate the fixtures for it. A removed,
renamed or retyped key needs the bump of the matching version (the export's
`SCHEMA_VERSION`, `ProblemType::schema_version()` for the session, or
`DATASET_SPEC_VERSION`) first. Regenerate with `GOLDEN_BLESS=1 cargo test -p
vision-calibration-bench --test golden_shapes` and commit the fixtures with
the change. Never bless a fixture or a suite baseline only to make a gate
pass.

**Studies end.** A study harness is scaffolding: exploratory code lives in
the bench examples, and each finding that matters is pinned by a small test.
When the study's question is settled, its note in `docs/notes/` and the
pinned tests stay; the harness is deleted in the PR that closes it.

## 7) Dependencies and MSRV

* Core stays lightweight; heavy dependencies elsewhere go behind features.
  New dependencies need a reason and a compatible license.
* **`nalgebra`** is the one public dependency, re-exported as
  `vision_calibration::nalgebra`; `serde` derives appear on every config and
  export type; nothing else reaches a facade signature
  ([ADR 0006](docs/adrs/0006-layered-crate-architecture.md)). optim passes
  nalgebra and faer types to factrs, so `nalgebra`, `faer` and `faer-ext`
  follow what it is built against (the root `Cargo.toml` records the
  versions), a bump waits for it, and it is a major release of ours.
  `tiny-solver`, the reference of optim's tests, is a dev-dependency and stays
  one. 1.0 ships on nalgebra 0.34; the move to
  0.35 is backlog NALGEBRA-035.
* **MSRV** — `rust-version` in the root `Cargo.toml` is the single source;
  the `MSRV` CI job checks every target and feature on it with `--locked`.
  Raise it when a dependency needs a newer toolchain or a stable feature
  simplifies the code, rather than pinning dependencies in `Cargo.lock`. Bump
  `rust-version` and the CI job in the same PR.

## 8) Versioning

All published crates, the PyPI package and the npm package share one version.

* **SemVer from 1.0** — a release that breaks the public API, a JSON schema
  or the meaning of a result is a major; an additive one a minor; a fix a
  patch. The CHANGELOG lists every change, a break with migration notes.
* **The API is frozen from 1.0.** Design a change to land additively: a new
  enum variant or an optional field on a `#[non_exhaustive]` type, an
  optional export field without a schema bump, a residual through
  `optim::problem`. A design that needs a break (a facade path, a
  signature, a schema version, the meaning of a result, a default that
  moves numbers) says so first, with what the break buys and the additive
  alternative, and waits for a major release.
* **The rc series** — no breaking change between `1.0.0-rc.*` releases or
  from the last rc to 1.0.0; the `semver-rc` CI job checks every PR against
  the commit it merges into, as a minor release, and a break the maintainer
  accepts is merged with the `semver-break-accepted` label (RELEASE-RUNBOOK
  §1.3). Through the rc series a default may still
  move numbers (the CHANGELOG says so); from 1.0.0 that waits for a major.
* `cargo semver-checks` runs before every tag (the release workflow enforces
  it; against a pre-release baseline it reads every change as major, so it
  binds from the first release after 1.0.0 and the PR job carries the rc
  series). Items under `#[doc(hidden)]` are exempt.
* The procedure is [`docs/RELEASE-RUNBOOK.md`](docs/RELEASE-RUNBOOK.md); read
  it before touching any version string.

## 9) Documentation

* When public types, config parameters or algorithm behavior change, update
  the rustdoc, the README and/or the book, a minimal usage example, and for
  Python `python/vision_calibration/types.py` and `__init__.pyi`.
* **Rust, Python and the book move together.** A new public capability lands
  with its Python binding and its book coverage in the same PR. A capability
  that is deliberately Rust-only is recorded in the binding parity check, with
  the reason.
* **The book compiles.** Every ```` ```rust ```` block of `book/src` is a
  doctest of the facade crate (`crates/vision-calibration/src/book_doctests.rs`
  includes each chapter), so it uses `vision_calibration::…` only. Complete a
  block with hidden `# ` lines; `no_run` when it needs images or a network;
  `ignore` only for a type or signature excerpt that is not a program; a
  diagram or output is ```` ```text ````. `cargo xtask check-docs` fails on a
  chapter missing from the include list and on a bare fence.
* **The book has one bibliography.** `book/src/references.md` lists every
  work the book cites, once, each entry under a key
  (`<a id="author-year"></a>`). A chapter cites by a link to that entry
  (`[Zhang (2000)](references.md#zhang-2000)`) and carries no bibliographic
  entry of its own. A chapter that introduces a published method or dataset
  adds its entry in the same PR; check the title, authors and venue against
  the source, not from memory. `cargo xtask check-docs` fails on a link
  without an entry, an entry no chapter cites, and an entry outside the
  bibliography.
* **User-facing docs never cite internal material.** The READMEs, `book/src`,
  the CHANGELOG, published rustdoc and the Python package do not mention ADRs,
  `docs/` paths, backlog IDs, PR numbers, private datasets or agent files, and
  state the current design without narrating history. `cargo xtask
  check-docs` enforces the mechanical part. Dev-facing docs (this file,
  `.claude/`, `docs/`, `apps/studio/DEVELOPING.md`) may cite anything.

## 10) Extension recipes

* **A problem type** — [ADR 0007](docs/adrs/0007-session-framework.md) and
  the book's "Adding a New Pipeline Problem Type": a module
  `vision-calibration-pipeline/src/<name>/` (`mod.rs`, `problem.rs`,
  `state.rs`, `steps.rs`) implementing `ProblemType`, step functions plus a
  `run_calibration` wrapper, a facade re-export, and a Python binding. Its
  camera comes from `camera: CameraConfig` (a rig adds `camera_overrides`),
  is packed through optim's `params::camera`, evaluated through
  `CameraBlocks`, and exported as `CameraParams`, so every camera model works
  without model-specific code.
* **A camera model** — [ADR 0005](docs/adrs/0005-composable-camera-model.md)
  and [ADR 0013](docs/adrs/0013-sensor-variants.md): a variant of the
  projection, distortion or sensor kind in core with its parameter slots; it
  then reaches every workflow. It ships with a math note, a synthetic matrix
  test across every problem type, the Python class and a book chapter.
* **A residual (factor)** — a `FactorKind` variant in optim, its generic
  residual, its arm in the shared kernel set (`backend/kernels.rs`), its
  variable layout in the factrs adapter, and the covariance family map; the
  book's "Adding a New Optimization Problem" chapter walks through it. A
  residual a user needs is not a variant: it comes through the public
  `optim::problem` builder ([ADR 0027](docs/adrs/0027-public-optimization-extension.md),
  the book's "Your Own Residual").
* **An MVG pipeline** — `vision-mvg`, within the scope ceiling of ADR 0006
  (geometry over calibrated rigs, no SfM).

## 11) PRs, commits and the backlog

* One focused change per PR: summary, tests run, perf notes. Behavior
  changes are stated explicitly, with a config/flag or migration notes. When
  trade-offs conflict, preserve correctness.
* Commit prefixes: `feat:`, `fix:`, `refactor:`, `perf:`, `docs:`, `test:`,
  `chore:`; a backlog task is `feat(backlog): <task-id> <short description>`
  (likewise `fix(backlog)`, `docs(backlog)`).
* **The backlog** (`docs/backlog.md`) holds only open (`[ ]`) and parked
  (`[~]`) work; a parked entry states why and what would reopen it. One task
  per commit, unless two cannot build alone (say so in the message).
  Completing a task means, in the same commit: delete its entry (and an empty
  track heading), add the user-visible change to `CHANGELOG.md` under
  `[Unreleased]`, and update the docs next to the code (rustdoc, ADRs, the
  book). No per-task report files; the commit and PR carry the rest.
* **Private data.** `privatedata/` (git-ignored), the untracked
  `crates/vision-calibration-bench/registry/` and the
  `crates/vision-calibration-bench/baselines/` made from it never reach a
  commit. Committed text, code, PRs, issues and reports state no measurement
  and no property of a private dataset or its device: no numbers (residuals,
  dimensions, counts, camera layouts, resolutions), no dataset, device or
  customer names, and no images. A finding is stated in words, and pinned by a
  synthetic or public-data test; its numbers stay in
  `privatedata/reports/`.
* **Worktrees and builds.** Never share a `CARGO_TARGET_DIR` between
  worktrees (cargo reuses stale artifacts across bases); build with
  `CARGO_INCREMENTAL=0`.
* The sibling crates `../calib-targets-rs` and `../vision-metrology` are
  separate repositories: an edit there is its own commit in that repo, called
  out as a cross-repo change.

## 12) Desktop app (`apps/studio/`)

Calibration Studio, Tauri 2 + React 19 + TypeScript; the developer guide is
[`apps/studio/DEVELOPING.md`](apps/studio/DEVELOPING.md), the design
[ADR 0014](docs/adrs/0014-desktop-app.md).

* **Always `bun`**, never `npm`/`pnpm`/`yarn`; `bun run tauri dev` launches
  the desktop app, `bun run serve -- --root DIR` the browser one
  (`calibration-studio-server`; `bun run dev` alone is Vite proxying `/api`
  to a running server).
* `apps/studio` is its **own cargo workspace** (`crates/studio-core`, the
  back end with no Tauri and no HTTP in it; `crates/studio-server`, the axum
  server; `src-tauri`, the desktop shell), **excluded from the root
  workspace** (`exclude = ["apps"]`) with its own `apps/studio/Cargo.lock`;
  root `cargo test --workspace` does not cover it.
* Both shells carry one command table; every path goes through the back
  end's root folders, and the server's security rules (token, Host/Origin,
  no CORS, limits) are in `apps/studio/DEVELOPING.md` ("The server"): a
  route or command added outside them is a bug.
* UI comes from the `@vitavision/*` packages (`ui`, `workbench`, `forms`,
  `charts`, `overlays`, `three(-react)`); no app-local component kit, colour
  only from design tokens. No `apps/studio/src` module over ~400 lines (generated files
  excepted). Images and dense results are resources loaded by URL (the
  `studio:` scheme on the desktop, `/api/r/…` in the browser), never IPC
  replies.
* Gates, as CI runs them. From `apps/studio/`: `bun run lint` (oxlint, zero
  warnings), `bun run format:check`, `bun run typecheck`, `bun run test`
  (Vitest), `bun run test:e2e:smoke` (Playwright, no back end), and
  `bun run generate:api:ts` leaving `src/api/generated` unchanged; with
  cargo, `bun run build` then `bun run test:e2e` (Playwright against the real
  server, the `studio-e2e` job). From `apps/studio/`:
  `cargo fmt --all --check`, `cargo clippy --workspace --all-targets
  --all-features -- -D warnings`, `cargo test --workspace`, and `cargo run
  -p studio-core --bin studio-schema -- --check`. `bun run generate:api`
  regenerates both stages. The bundle workflow (`app-bundle.yml`, called by
  the release workflow or run by hand) builds the unsigned installers for
  macOS, Windows and Linux and the server for x86_64 and aarch64 Linux, and
  attaches them to the release; a release build of the server needs `bun run
  build` first. The app's version is the library's (`[workspace.package]` in
  `apps/studio/Cargo.toml`), and a release refuses a tag it does not match.

# ADR 0040: A WebAssembly Build Has the factrs Backend Only

## Context

The library should run in a browser: `wasm32-unknown-unknown` with a
JavaScript host. `vision-calibration-core` and `-dataset` already built for
it; the facade did not.

- **tiny-solver does not build.** It needs faer with its `rayon` feature,
  which pulls `atomic-wait`, a crate without a wasm implementation. Its
  symbolic structure also reads `std::time::Instant`, which panics on this
  target. factrs 0.3 uses faer without default features and reads no clock.
- **The standard library builds and then panics** for `Instant::now`,
  `SystemTime::now` and `process::id`. The pipeline used all three.
- **ringgrid pulls `rand` with the operating system's entropy**, a compile
  error on this target until a build selects `getrandom`'s JavaScript
  backend. It reads the clock through `web-time`, so it needs that host
  already.

factrs does not run a residual from outside the optimization crate
(ADR 0008), and a laser line on a covered target with refined robot poses
exceeds its variable limit.

## Decision

- **tiny-solver is a dependency of native targets only**
  (`cfg(not(target_family = "wasm"))`), and so are faer's default features.
  Native builds keep the same dependencies and features.
- **`SolverBackend` keeps both variants on every target**, so a config or an
  export means the same everywhere. `SolverBackend::default()` is `Factrs` on
  wasm and `TinySolver` natively. The default names the engine the build has,
  and the config and the export record it.
- **An explicit `tiny_solver` is a typed error on wasm**, from the config's
  validation and again in every solve, and never replaced by factrs. This
  includes a config saved by a native build, which records its backend: its
  reader changes one field knowingly.
- **What only tiny-solver solves is a typed error before any work**: a user's
  `Residual`, `Use::Prior`, `Scale::Distance`, `refine_homography` and the
  relative-pose estimates. A result without its refinement would be another
  estimate under the same name.
- **The covariance's second-order prediction has its own retraction**
  (`backend/probe.rs`), bit-equal to tiny-solver's, which a test pins. The
  factrs exponential map differs from it at second order, the order the
  prediction measures, so the engine's own would give another number.
- **The host's clock** comes from `web-time`, already in the tree, behind
  `pipeline/src/host.rs`, the one place that asks for time or a process id.
- **`vision-calibration-detect`'s `ringgrid` feature selects `getrandom`'s
  JavaScript backend** on this target. A user adds nothing. Core and dataset
  stay free of a JavaScript host, and CI builds them on their own.
- **CI runs the workflows as WebAssembly**
  (`crates/vision-calibration-bench/tests/wasm.rs`, under Node), because the
  panics above do not show in a build.
- **`crates/vision-calibration-wasm` binds the facade for JavaScript**, with
  no logic of its own. Values cross as JSON strings in the library's own
  serde shapes: a manifest's `target` and `detector`, a workflow's input,
  config and export, the interchange files. The default config is a call,
  because its backend is the build's and a config is read whole. The published
  book ships the module, built with the `wasm` cargo profile, and one page
  calibrates with it.
- **It is on npm as `@vitavision/calibration`, without target detection**, at
  the workspace's version and from the same tag. A page that finds targets
  loads a detector (`@vitavision/calib-targets`, `@vitavision/ringgrid`), and
  a second one inside this module would be 28 % of its download. The crate's
  feature `detect`, on by default, holds `detectTarget`; the npm build turns
  it off, the book's does not.
- **The package's TypeScript types are generated from `schemas/`**, like the
  Python package's, and a test compiles the module's real output against them.
- **The npm release is a workflow of its own**, so that it cannot stop the
  crates or the wheels. It skips a package that npm does not have yet,
  whose first version is published by hand, and a version that it has.

## Evidence

Measured on nine synthetic scenes (the seven workflows, a tilted sensor, a
fisheye; 0.5 px noise), WebAssembly under Node on an arm64 Mac:

- against native factrs: parameters within 2e-12σ, σ within 2e-9 relative;
- against native tiny-solver: parameters within 3e-4σ, σ within 3e-6
  relative. The largest is the tilted sensor, where native factrs differs
  from tiny-solver by the same amount.

The public regression suite's native results are bit-identical before and
after the change. Planar intrinsics on 20 views took about 95 ms on wasm, 57 ms
on native factrs and 44 ms on tiny-solver, the whole calibration.

## Consequences

- The module is 7.2 MB (2.1 MB gzipped), and 5.8 MB (1.5 MB) without target
  detection; in the `release` profile the first is about 16 MB (4.6 MB). The
  factrs residuals, compiled once per number of
  derivatives, are most of it, and every workflow's are linked because the
  solver chooses them at run time. The size profile costs 2.3 times the solve
  time.
- A wasm solve is single-threaded: rayon falls back to the calling thread.
- There is no filesystem: projects, dataset runs from a folder and the
  detection cache return I/O errors; detection takes an image in memory.
- `getrandom` in `vision-calibration-detect` must stay on the version `rand`
  resolves; otherwise the wasm build fails in CI.
- The facade's `fetch` feature does not build on wasm: its HTTPS client has
  no implementation there, and it writes files.
- When a tiny-solver release builds for wasm (backlog WASM-OWN-RESIDUALS),
  the cfgs go and the errors with them. Moving the wasm default to
  tiny-solver then follows the rule for defaults (AGENTS.md §8).

## Alternatives rejected

- **A cargo feature per backend**: a new default feature takes the backend
  from users of `default-features = false`, a break; an opt-out feature is
  not additive.
- **Patching `atomic-wait`** in this workspace: `[patch]` does not reach a
  user's build.
- **`TinySolver` as the default, an error everywhere on wasm**: the library
  would reject its own default config.
- **Mapping `TinySolver` to factrs**: an export would record a backend that
  did not run.
- **A third engine of ours for user residuals**: one more linearization to
  validate, for functions no planned page uses.
- **Leaving `getrandom` to the user**, or behind a facade feature: every wasm
  user needs it, and the failure is a compile error in a crate they do not
  know.
- **Detection in the npm package**, or a second package with it: the first
  costs every page the download, the second is a second release for a
  function the detector packages have.
- **Hand-written TypeScript types**: they drift from the Rust types unseen.
- **A detector config as the argument of `detectTarget`**: `DetectorConfig`
  is written as JSON but not read. The manifest's sections are read, and
  Python's `detect_target` takes them too.
- **A timestamp of zero on wasm**: a made-up value in a record, when the host
  has a clock.

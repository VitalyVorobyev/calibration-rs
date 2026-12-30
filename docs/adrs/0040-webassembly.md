# ADR 0040: A WebAssembly Build Runs Both Backends, factrs by Default

## Context

The library should run in a browser: `wasm32-unknown-unknown` with a
JavaScript host. `vision-calibration-core` and `-dataset` already built for
it; the facade did not.

- **faer's `rayon` feature does not build**: it pulls `atomic-wait`, a crate
  without a wasm implementation. factrs 0.3 uses faer without default features
  and reads no clock.
- **The standard library builds and then panics** for `Instant::now`,
  `SystemTime::now` and `process::id`. The pipeline used all three.
- **ringgrid pulls `rand` with the operating system's entropy**, a compile
  error on this target until a build selects `getrandom`'s JavaScript
  backend. It reads the clock through `web-time`, so it needs that host
  already.

The default backend ran on the tiny-solver crate, which does not build for
the target, so the first WebAssembly release had factrs alone. Since the
backend is the library's own code (ADR 0008), nothing stops it. factrs does
not run a residual from outside the optimization crate, and a laser line on a
covered target with refined robot poses exceeds its variable limit.

## Decision

- **Both backends are compiled on every target.** Only faer's `rayon` feature
  is on natively alone.
- **`SolverBackend::default()` is `Factrs` on wasm and `TinySolver`
  natively.** The default stays what it was there, because another one moves
  results (AGENTS.md §8). The config and the export record the backend, and a
  config saved by a native build runs unchanged.
- **What only `TinySolver` solves asks for it by name.** The estimates of
  `vision-mvg` with a residual of their own (`Scale::Distance`,
  `refine_homography`, the relative-pose estimates) or a calibration as a
  prior (`Use::Prior`) take no backend from the caller, so they set it. Its
  other estimates run on the target's default. A problem of the user's names
  the backend itself: factrs refuses it with a typed error, on wasm as
  natively, and is never replaced.
- **The covariance's second-order prediction uses the default native
  backend's linearization and retraction**, whichever backend solved. The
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
- against the native default backend: parameters within 3e-4σ, σ within 3e-6
  relative. The largest is the tilted sensor, where native factrs differs
  from it by the same amount.

With both backends compiled, the factrs results on wasm keep their parameters
and covariances to the last bit (13 scenes, with and without a robust loss);
the second-order prediction, which the default native backend now linearizes,
moves by at most 5e-7 relative. `TinySolver` on wasm passes the same truth and
native-reference tests.

The public regression suite's native results are bit-identical before and
after the change. Planar intrinsics on 20 views took about 95 ms on wasm, 57 ms
on native factrs and 44 ms on the default backend, the whole calibration.

## Consequences

- The module is 7.5 MB (2.2 MB gzipped), and 6.1 MB (1.6 MB) without target
  detection; the second backend is 2 % of it. In the `release` profile the first is about 16 MB (4.6 MB). The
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
- Moving the wasm default to `TinySolver` would let factrs go (backlog
  API-2-BREAKS). It moves results within 3e-4σ and follows the rule for
  defaults (AGENTS.md §8).

## Alternatives rejected

- **A cargo feature per backend**: a new default feature takes the backend
  from users of `default-features = false`, a break; an opt-out feature is
  not additive.
- **Patching `atomic-wait`** in this workspace: `[patch]` does not reach a
  user's build.
- **Mapping one backend to the other** where the asked one cannot solve: an
  export would record a backend that did not run.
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

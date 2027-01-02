# ADR 0040: WebAssembly Runs the Native Solver

## Context

The library should run in a browser: `wasm32-unknown-unknown` with a
JavaScript host. `vision-calibration-core` and `-dataset` already built for
it; the facade did not.

- **faer's `rayon` feature does not build**: it pulls `atomic-wait`, a crate
  without a wasm implementation.
- **The standard library builds and then panics** for `Instant::now`,
  `SystemTime::now` and `process::id`. The pipeline used all three.
- **ringgrid pulls `rand` with the operating system's entropy**, a compile
  error on this target until a build selects `getrandom`'s JavaScript
  backend. It reads the clock through `web-time`, so it needs that host
  already.

## Decision

- **The solver is the same on every target** (ADR 0008). Only faer's `rayon`
  feature is on natively alone.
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
  because a config is read whole. The published
  book ships the module, built with the `wasm` cargo profile, and one page
  calibrates with it.
- **It is on npm as `@vitavision/calibration`, without target detection**, at
  the workspace's version and from the same tag. A page that finds targets
  loads a detector (`@vitavision/calib-targets`, `@vitavision/ringgrid`), and
  a second one inside this module would more than double its download. The crate's
  feature `detect`, on by default, holds `detectTarget`; the npm build turns
  it off, the book's does not.
- **The package's TypeScript types are generated from `schemas/`**, like the
  Python package's, and a test compiles the module's real output against them.
- **The npm release is a workflow of its own**, so that it cannot stop the
  crates or the wheels. It skips a package that npm does not have yet,
  whose first version is published by hand, and a version that it has.

## Evidence

On 13 synthetic scenes (every workflow, a tilted sensor, a fisheye, with and
without a robust loss; 0.5 px noise), WebAssembly under Node on an arm64 Mac:
against factrs, the default there in 1.x, no parameter moves by more than
3e-5σ. On 54 planar scenes with outliers, strong distortion or few views, 11
move by more than 1e-4σ, the most by 0.005σ (15 % outliers, no robust loss).
CI compares a planar result on wasm with the native reference.

## Consequences

- The module is 2.4 MB (0.94 MB gzipped), and 1.1 MB (0.43 MB) without target
  detection. Every workflow is in it. In the
  `release` profile the first is 4.2 MB (1.6 MB), and a planar calibration
  takes a fifth of the time.
- A wasm solve is single-threaded: rayon falls back to the calling thread.
- There is no filesystem: projects, dataset runs from a folder and the
  detection cache return I/O errors; detection takes an image in memory.
- `getrandom` in `vision-calibration-detect` must stay on the version `rand`
  resolves; otherwise the wasm build fails in CI.
- The facade's `fetch` feature does not build on wasm: its HTTPS client has
  no implementation there, and it writes files.

## Alternatives rejected

- **Patching `atomic-wait`** in this workspace: `[patch]` does not reach a
  user's build.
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

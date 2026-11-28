# ADR 0014: Desktop App

## Context

Calibration failures are diagnosed visually. A residual vector field over
the source images shows a wrong distortion model (a radial pattern), a wrong
camera model (systematic asymmetry) or wrong target parameters. The library
alone gives numbers, not that view. Running a dataset end to end from a
terminal (manifest, detection, every config knob, the result) is also slow
to iterate.

The same work happens where the camera is: a calibration cell or an embedded
device with no display, reached from a laptop on the LAN. And the images of
a private rig must not leave the folders the user chose.

## Decision

**Calibration Studio is Tauri 2 + React + TypeScript, its own cargo
workspace.**
- The webview only renders. All calibration logic runs in Rust through the
  `vision-calibration` facade, and every viewer is built on the export
  contract (ADR 0012).
- `apps/studio` is its own cargo workspace with its own lockfile, so the
  Tauri build tree never slows the library build. Three crates:
  `crates/studio-core` (the back end, with no Tauri and no HTTP in it),
  `crates/studio-server` (axum: the embedded frontend and the full command
  table over HTTP) and `src-tauri` (the desktop shell).
- The frame is the shared `@vitavision/workbench` shell; components and the
  3D scene come from the `@vitavision/*` packages. The app keeps no component
  kit of its own.
- The rail is seven screens in workflow order: Library, Dataset, Detect,
  Calibrate, Inspect, Compare, Device.

**One command table, two shells.**
- The back end is one table in `studio-core`: each command a typed function,
  listed once, of three kinds (plain, job, resource), with one error
  envelope. The Tauri shell dispatches it over IPC and the `studio:` URI
  scheme, the server over `POST /api/cmd/<name>`, `GET /api/events` and
  `GET /api/r/<name>`. Both shells offer every command.
- The frontend reaches it only through `src/api/`: a client generated from
  the table, over a transport (Tauri or HTTP). A test keeps every Tauri
  import, transport call and `/api/` URL inside `src/api/`.

**Images and dense results are resources, loaded by URL.**
- A command never returns bytes. A source frame, an undistorted frame, a
  value plane, a point cloud or a run's report is a resource the page loads
  by URL: the `studio:` scheme on the desktop, `/api/r/…` in the browser.
  The bytes never pass through an IPC reply or JSON.
- Every path goes through the back end's root folders (`RootScope`),
  judged after canonicalising, so `..` and symbolic links cannot leave them.
  Paths a project or manifest names are judged before the library follows
  them. Opening a folder never grants it; only adding a root does.

**The browser mode is the full app.**
- `calibration-studio-server` serves the same frontend and the same table,
  projects, runs and calibration included, to browsers on the LAN.
- It is behind a token: a session cookie derived from it, or a bearer
  header. It answers only its own `Host` (no DNS rebinding), refuses a
  foreign `Origin` on any request with an effect, sends no CORS headers and
  limits bodies, queries and event streams. TLS is a reverse proxy's. The
  rules are `apps/studio/DEVELOPING.md` ("The server").

**Forms come from the library.**
- The back end serves the forms: `config_form` (a workflow's config schema
  and default) and `dataset_form` (the manifest's), and the library's diff
  and merge of a configuration. One schema-driven form renders every config,
  so a new config field appears without frontend code, and the frontend
  holds no copy of a Rust default.
- A studio-core test checks the served schemas and defaults against the
  repository's `schemas/`; the command wire types are generated, and CI
  fails when they drift.

**Projects and runs are the library's**
([ADR 0033](0033-projects-and-runs.md)): the app has no project format,
runner or run writer of its own. Every command names a project by its folder
and a run by its folder and id; the back end keeps nothing open.

How the shell, stores, commands and tests are built is in
`apps/studio/DEVELOPING.md`.

## Consequences

- The app cannot drift silently from the library's configs, exports or
  projects: a config change costs no UI work, and a run the app makes is a
  run `vcal` reads.
- Configs stay free of foreign types (no `nalgebra` in a config tree), so
  their schemas need no shims.
- A new command is one function and one line of the table, which both
  shells and the generated client pick up.
- An image outside the roots fails to load; it is never read on the page's
  behalf. A project whose data folder lies outside the roots does not open
  (`forbidden_path`).
- The server needs the frontend built before a release build
  (`bun run build`); it ships as one binary, built for Linux on x86_64 and
  aarch64.

## Alternatives rejected

- **rerun.io.** A developer-tool UI with a second transport (gRPC).
- **egui.** Less leverage for a polished production UI.
- **Hand-written forms and TypeScript mirrors.** They drift on every config
  change.
- **Schema emission in `build.rs`.** It slows clean builds and hides schema
  diffs from review.
- **Images over IPC** (base64 or binary replies). Every frame pays an
  encode and a copy through the bridge, and a reply has no HTTP caching or
  ranges.
- **An app-local shell.** It would drift from the studio layout the other
  lab apps share.
- **A second, static report viewer** (a generated HTML page beside the run).
  It would re-implement the residual overlay, the matrix, the 3D scene and
  the epipolar view, and drift from the app's; undistortion, epipolar lines
  and projection uncertainty need the Rust camera models at view time.
- **A small synchronous HTTP server** (`tiny_http` on a few threads). The
  browser mode on an embedded device is the app for several clients at once:
  server-sent events held open per client, long commands beside them under a
  time limit, a token, a guard and limits on every request. That is a real
  server, and axum gives it with the async runtime it needs.

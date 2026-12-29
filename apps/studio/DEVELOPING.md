# Developing Calibration Studio

Tauri 2 + React 19 + TypeScript over a Rust back end that calls the
`vision-calibration` facade by path. The rules every change follows (bun,
the separate cargo workspace, the packages, module size, the gates) are
AGENTS.md §12; the design is [ADR 0014](../../docs/adrs/0014-desktop-app.md),
projects and runs are [ADR 0033](../../docs/adrs/0033-projects-and-runs.md).

## Commands

```bash
bun install                    # first time, and after package.json changes
bun run tauri dev              # the desktop app
bun run serve -- --root <dir>  # the app in a browser (builds dist/ when stale)
bun run dev                    # Vite on :1420, /api proxied to a running server
bun run generate:api           # the API schema, TS wire types and client
bun run test                   # Vitest
bun run test:e2e               # Playwright against the real server
bun run test:screens           # screenshots of every screen vs. a local baseline
bun run figures                # the book's screenshots, from the demo build
```

For hot reload run `bun run serve -- --root DIR` beside `bun run dev`
(`CALIBRATION_STUDIO_URL` overrides the proxy's target) and log in once with
the printed token. The repository's datasets are projects (`data/kuka_1`,
`data/DS8`, `data/opencv_stereo`, `data/stereo/{left,right,rig}`):
`bun run serve -- ../../data/kuka_1 --open` serves one, and its runs go to
the git-ignored `data/kuka_1/runs/`.

## Layout

- **Frontend** (`src/`): `shell/` (the frame), `screens/<screen>/`,
  `workspaces/` (the Scene, Frames, Epipolar and Depth viewers Inspect
  mounts; Frames is `DiagnoseWorkspace/`; the Scene's laser points are
  `Viewer3DWorkspace/laser/`), `session/` (the shared stores),
  `project/` (the open project, its unsaved edits, the working
  configuration, their pure rules), `store/` (the run the viewers show,
  `index.ts`; the export discriminator `exportKind.ts`), `components/`
  (`PathPicker/`, `ViewMatrix/`, `FrameCanvas`), `lib/` (pure helpers;
  `format.ts` writes every number), `hooks/`, `api/` (the client, its
  transports, resources and jobs), `test/` (kits and fixtures).
- **Back end** (`crates/studio-core/src/`): `api/` (`table.rs`, `mod.rs` with
  `Ctx` and `Setup`, `error.rs`, `jobs.rs`, `events.rs`, `resource.rs`,
  `schema.rs`; `commands/` the command functions and their tests),
  `scope.rs` (`RootScope`, `UserPath`), `settings.rs`, `runs.rs` (`RunRef`,
  `RunCache`), `images.rs`, `blobs.rs`, `planes.rs`, `maps.rs`,
  `detections.rs`, `seeds.rs` (the paths a `[seed]` names, judged before the
  library follows them), `pose_values.rs` (a run's poses and laser planes
  with their σ), `uncertainty.rs`, `epipolar.rs`, `disparity.rs`, `laser.rs`
  (the library's extractor trait over `line_finder/`),
  `bin/studio_schema.rs`. Projects and runs are the library's: the app has
  no project format, runner or run writer of its own.
- **Server** (`crates/studio-server/src/`): see "The server". **Desktop
  shell** (`src-tauri/src/`): `commands.rs` (the table over Tauri IPC),
  `scheme.rs` (the `studio:` scheme).

## The back end and its client

Every command is one line of `table()` (`crates/studio-core/src/api/table.rs`)
over one typed function, of three kinds: **plain** (arguments → reply),
**job** (arguments → events → output, on a lane, cancellable) and
**resource** (query → bytes behind a URL). Both shells dispatch through it:
the Tauri shell over `studio_invoke`, `studio_subscribe`,
`studio_unsubscribe` and the `studio:` scheme, the server over its HTTP
routes. A shell builds the API from a `Setup`: its folders (`Dirs`: cache,
state, samples) and, on the server, its fixed roots. Every command runs
against a `Ctx` (the scope, the settings, the run cache, the image cache,
the blob store, the jobs, the event bus).

Every failure is one `StudioError { kind, message, path?, field?,
suggestions? }`. Each library error maps to its own kind, with the path it
names and the dotted field (`device.id`, `exclude.images[0]`) its `field()`
names; the server turns a kind into a status (`changed_on_disk` is 409).

**Adding a command.** Write `fn(&Ctx, Args) -> Result<Reply, StudioError>` in
`api/commands/`, with an argument struct that derives `Deserialize` and
`JsonSchema` and denies unknown fields (its rustdoc is the command's
documentation in the client); add its line to `table()`; run
`bun run generate:api` and commit the results. Both transports offer it at
once. A table test refuses a path-named argument (`path`, `dir`, `*_path`,
`*_dir`, …) that is not a `UserPath`, an argument object that accepts
unknown fields and a name that is not snake_case.

**The client is generated** in two stages: `generate:api:schema` (cargo: the
table → `schema/studio-api.json`, including the wire types no command names,
such as the exports) and `generate:api:ts` (bun: →
`src/api/generated/{types,client}.ts`). `createClient` has one typed function
per command (`api.openProject({ dir })`), job (`api.jobs.calibrate(…)`) and
resource URL (`api.urls.image(…)`). Nothing outside `src/api/` imports
Tauri, calls a transport or writes an `/api/` URL (`src/api/seam.test.ts`).
A command's arguments and reply are documented there, not here.

**Forms.** The back end serves the forms: `config_form { topology }` (the
workflow's config schema and the library's default) and `dataset_form` (the
manifest schema, its ChArUco `dictionary` closed to the detector's ArUco
dictionaries, and the values the detector uses for the `detector` options a
manifest leaves out); `config_patch` and `resolve_config` are the library's
diff and merge, so the frontend holds no copy of a Rust default. A
studio-core test (`forms.rs`) compares them with the repository's `schemas/`
and pins the defaults against the detector and the runner.

## Paths, roots and the session

The roots are the only folders the back end reads and writes. A path
argument is a `UserPath`, which only the `RootScope` turns into a path:
canonicalised and judged against the roots, so `..`, symbolic links out of a
root, sibling-prefix names and relative paths are `forbidden_path`. Opening
something never grants it. Paths a file names are judged before the library
follows them: a project's data folder and referenced manifest on every open,
every file its manifest names before its dataset is shown, saved or run, a
`[seed]`'s paths (`seeds.rs`), an imported export's images. The desktop's
roots start empty, live in `<config>/calibration-studio/settings.json` and
change through `add_root`/`remove_root` (the one native dialog, "Add
folder…"); the server's are fixed. Every other path question opens
`components/PathPicker/` over `list_dir`. `session/session.ts` starts once:
it takes the start-up fragment (`#token=…&project=…`, captured by
`shell/captureStart.ts` before the router reads it), logs in, asks
`server_info` and opens the fragment's project.

## Resources

Commands never return bytes. The frontend asks `api.urls.<resource>(query)`
for a URL and loads it in an `<img>`, a `fetch` or `fetchPlane`
(`src/api/resources.ts`). Four resources:

- `image { path, max? }`: a source frame. Formats a browser shows are the
  file itself; the others become an 8-bit PNG, reduced from 16 bits as the
  detectors reduce it. With `max`, a JPEG thumbnail (160, 320, 640 or 1280).
- `undistorted_image`: a frame in a run's camera's undistorted pixels (PNG).
- `blob { id }`: bytes a command made, by its `BlobRef`: a `VAM1` value
  plane, a point cloud (raw little-endian `f32`), a PNG.
- `report { run }`: the run's `report.html`, under its own
  `Content-Security-Policy: sandbox allow-scripts …`, so its scripts run in
  an opaque origin with no access to the app, its cookie or its API.

`VAM1` (`planes.rs`): the magic, `u32` LE width, height, stride and
channels, 4 reserved bytes, then `f32` LE values, plane-major
(`src/api/__fixtures__/golden.vam1` is pinned on both sides). `ImageCache`
keeps derived images on disk (1 GiB, least recently used pruned),
`BlobStore` blobs in memory (256 MiB, content-addressed, so a repeat is
memoized); `api/resource.rs` holds the HTTP semantics (ranges, `ETag`/304,
`no-cache` on images, `immutable` on blobs).

In the browser a resource is `GET /api/r/<name>?q=<query JSON>`; on the
desktop it is `studio://localhost/r%2F<name>%3Fq%3D<json>`
(`http://studio.localhost/…` on Windows), answered by the same
`Api::resource`. That scheme is another origin, so its replies name the
app's origin in `Access-Control-Allow-Origin` and `hooks/useImageData.ts`
loads with `crossOrigin` (the canvas stays untainted). The desktop CSP
(`tauri.conf.json`, built app only) allows `studio:` and
`http://studio.localhost`; `dangerousDisableAssetCspModification` keeps the
`'unsafe-inline'` that React's `style` attributes need.

## Jobs

Starting a job answers its `JobInfo` at once; its states (`queued` with a
position, `running`, `done`, `failed`, `cancelled`) and progress go out on
the event stream. Each lane has one worker and a FIFO queue of 8 (`busy`
beyond): `Heavy` runs `calibrate`, `detect_all` and `disparity`, `Light`
runs `fetch_sample`, so a download never waits behind a calibration. The
newest 32 finished jobs are kept for an hour (`list_jobs`, `job_status`).
`cancel_job` trips the job's `CancelToken`: the library stops at its next
image or solver iteration and a cancelled calibration writes nothing.
`calibrate`'s events are the library's `Progress` (iterations at most one per
50 ms), which `screens/calibrate/stages.ts` reads as its checklist. A change
to a project publishes `project_changed { dir }`; `src/api/jobs.ts` follows
every job over the one standing subscription.

## The shell

`shell/Shell.tsx` is `@vitavision/workbench`'s `AppShell`. The rail
(`ScreenRail`) holds the seven screens of `shell/screens.ts`, `⌘1`…`⌘7`; a
screen that needs a project is disabled without one and says why. The
context bar (`ContextBar`) holds the breadcrumb (device and project; the
project is the menu that opens, creates and reopens projects), the
`RunSelector` (pills from `runPills.ts`), the job indicator, shortcuts, theme
and Settings; under it `ConnectionStrip` says when no back end answers or
the event stream is down (writes are disabled through `useReadOnly`).
`RunList` is the left panel of Calibrate, Inspect and Compare; `JobTray` the
bottom panel (stage, bar, Cancel, the solver's cost); `StatusLine` the foot.
While the server wants its token the page is `LoginPanel` alone.

**The address** is `#/<screen>[/<tab>]?project=<dir>&run=<id>` (`parsePlace`,
`placePath`). `useUrlSync` keeps it and the open project and run in step
both ways, and keeps every query parameter it does not own, so a screen's
own state (Compare's `runs`, Device's `device`) survives a project change.
The addresses of the old workspaces (`#/diagnose`, `#/run`, …) redirect
(`router.tsx`).

**Keys** are pure rules in `keymap.ts` carried out by `useShellKeys`: `⌘1`…`⌘7`,
`⌘K` (the palette), `⌘S`, `[` `]` views, `,` `.` cameras, `⇧[` `⇧]` runs,
`Esc`, `?`. A bare key never fires while a text field has focus, and nothing
but `⌘K` while a dialog is open.

**The stores** (`src/session/`): `session.ts` (the back end), `selection.ts`
(`{ camera, view, feature }` and a hover; `startSelectionBridge` keeps the
export store's slots in step), `jobs.ts` (the jobs and the connection, from
the standing event stream; `list_jobs` fills in what ran before or while it
was down), `sync.ts` (on `project_changed` it marks cached answers stale and
re-reads the open project; after a drop everything is read again),
`query.ts` (answers cached by command and arguments, stale rather than
dropped), `compareSet.ts`, `ui.ts`.

## The screens

**Library** (`screens/library/`): `libraryModel.ts` groups a scan as
`product → device → project`; `libraryUrl.ts` keeps search, filters and the
selected node in the address. The project dialogs are mounted by
`shell/ProjectDialogs.tsx` and opened through `project/dialogs.ts`: New
project (`newProject/`, five steps over `useNewProject`, rules in
`newProjectModel.ts`), Import export, Set device and Calibrate lasers
(`LasersDialog.tsx`, rules in `lasersModel.ts`; opened from a rig hand-eye
run's menu in the run list). New project writes
nothing until its last step: the layout preview asks `project_views` for the
draft spec, what the sniffer left in `_unresolved` is asked one field at a
time, and a folder that reads more than one way is a choice among
`sniff_folder`'s readings. Quick Start cards are `server_info.samples`;
`fetch_sample` downloads one into the samples folder and makes it a project.
Calibrate lasers edits the answer of `draft_laser_project`, which writes
nothing: the second-stage project (`rig_laserline_device`) from the run's
recorded inputs, with the laser images `laser_images.rs` finds by the name
and folder of the target images, counted live by `project_views`; the
existing `create_project` checks and writes it.

**Dataset** (`screens/dataset/`) edits the manifest as an explicit draft
(`draftStore.ts`; a change on disk under edits offers rebase, keep or
revert). `useProjectViews` asks `project_views` for the draft 400 ms after
the last edit; `datasetModel.placeMessages` puts the library's messages on
the fields they name, and `⌘S` is refused while there are errors. The detector settings are not
on this screen but on Detect's Detector tab: the Target tab counts and lists
the library's messages about `detector` and links there (`DetectorLink.tsx`,
which opens the tab through `detect/inspectorTab.ts`). A camera's image is split into tiles
by `TileSplit.tsx` (rules in `tilesModel.ts`), shared with New project's
Layout step. The camera
× view matrix is `components/ViewMatrix/`, shared with Detect and New
project (thumbnails at most six at a time, `lib/thumbQueue.ts`).

**Detect** (`screens/detect/`) reads the detection cache and writes the
project's `[exclude]`. Reads are `useDetectData.ts`; `detect_preview` is
never cached. An image with no cached detection is detected only when the
user asks. Exclusions name features by `world_xyz`, never an index; each is
one `save_project` (`useExclusions.ts`, with undo; on `changed_on_disk` it
reloads and retries once). Overlay ids: a feature is its index, a marker
`m<n>`, an edge bit `e<n>`, a rejected candidate `r<n>`, a rejected marker
`x<n>`. `PickSurface` is the one press target. The Detector tab edits the
manifest's `detector` section (`dataset/detectorUi.ts`: the groups of the
target's family) and refuses while the Dataset draft has edits or the
manifest is a file of its own. The Features histogram's rule is the
detector's floor (`scoreModel.ts`): the corner strength floor of a
chessboard or ChArUco board, the centre confidence floor of a ring grid.

**Calibrate** (`screens/calibrate/`): the editor (`ParameterEditor`) and
"This run" (`RunPanel`, with `SeedRow`: the project's `[seed]`, chosen among
its runs or cleared). `project/runEditor.ts` holds the edits; a run takes
`patchOver(edits, projectConfig)` as its one-off `config_patch`, and
`saveAsDefault` is the only write of the project's configuration.
Validation (`useEditorCheck.ts`) runs `config_patch` then `resolve_config`
300 ms after the last edit; `configCheck.ts` maps a message that starts with
its field to that field. `curate.ts` groups fields by the schema's
structure, never by topology, and a test checks every default field of all
seven workflows lands in a group. `runRows.ts` reads a run's record into a
row; the lowest RMS is a mark, the star is the person's acceptance.

**Inspect** (`screens/inspect/`): the tabs of `tabs.ts` (a tab a run cannot
have is absent). Scene, Frames, Epipolar and Depth are the viewers of
`workspaces/`; every per-camera tab is a `CameraFrame`. `maps/MapViewer.tsx`
is the one viewer of every map (Inspect's and Compare's), its rules in
`mapModel.ts`, `viewerModel.ts` and `mapText.ts`; `maps/useMaps.ts` decodes a
plane once per blob id. A significance test the plane lacks disables the
fade instead of calling nodes not significant. Parameters are
`parameterModel.ts` (value ± σ, radians as degrees, the reason there is no
σ); a pose's σ is of its perturbation, not of its components.

**Compare** (`screens/compare/`): the set is `session/compareSet.ts` (ticks
in the run list; the first is the reference), the address
`#/compare[?tab=fit|maps]&runs=a,b,c`. `compareModel.ts` never says "best":
a cell is `null` where a run lacks a parameter, a change matters when a test
rejects at `ALPHA` or, with no test, at `MATERIAL_SIGMA` reference σ (a
materiality, not a test), and the lowest RMS is named only among runs that
do not fail, saying so when the RMS does not compare. `NO_TEST`
(`compareWords.ts`) is a `Record` over the generated `NoTest`, so a new
reason fails `tsc` until it has words. `TestCell` is the one place a test is
written. A difference below `IDENTICAL_PX` is not drawn.

**Device** (`screens/device/`): the address is
`#/device?product=…&device=…[&scope=type][&tab=trends|seed][&starred=1][&x=time]`;
with no device the open project's is shown. `seriesModel.ts` shapes
`device_series` for `LineChart`: a missing point is a `NaN` y (a gap), σ is
the band's half-width, x is the run number or the timestamp. Hover is one run
key shared by the charts and the table. `seedModel.ts` says what a source
choice asks for; an aggregate seed has to be a file before a project can
use it. `SeedActions` asks before replacing a file and shows the library's
refusal of a seed that does not fit.

## Wire conventions

- A residual is `observed − projected`; every displacement is
  `actual − reference` in pixels.
- A camera is named by its index (in the export, or in the manifest's
  `cameras`) in the per-run maps, residuals and detection commands, and by
  its id in the comparison commands, which match cameras by id.
- `NaN` in a plane, or `null` in a reply, is "no value", never a zero or a
  colour.
- `blob_expired`: the store dropped the blob; run the command again, which
  makes the same ids.
- A project is named by its folder (`dir`) and a run by `RunRef { dir, id }`;
  the back end keeps nothing open.

## Design system and 3D

The package rule is AGENTS.md §12. What is the app's own:

- Colour comes from the semantic tokens of `@vitavision/ui/styles.css`
  (utilities like `bg-surface`, or `var(--signal)` in SVG); the values are
  hex, never wrapped in `hsl(...)`. `.oxlintrc.json`'s `vitavision/tokens-only`
  rejects palette classes and hex literals outside the data-colour files it
  lists with their reason. Verdict colours are for verdicts only.
- Theme: system / light / dark under `localStorage` `calib-theme`; the inline
  script in `index.html` paints `.dark` before the first frame, and
  `main.tsx` wraps the app in `TooltipProvider`.
- Density: toolbars and settings are compact. Toolbars (`components/ViewerToolbar.tsx`)
  use icon buttons and icon toggle groups (`IconButton`, `LayerToggles`) named by
  their tooltips, a `ToolbarSelect` for a choice with many values, and no caption
  text beside a control; a label that needs words is a tooltip. A camera is
  chosen with `components/CameraPicker` (one click per camera up to six, the
  other side's camera of a pair swaps the two), never a dropdown of its own. Prose hints go into
  `InfoHint`s and tooltips, never into a permanent line under a field. A settings
  form puts its labels at the side (`labelPlacement="side"`), two columns when it
  has the room; the Calibrate sheet (`screens/calibrate/sheet.ts`) is the model.
- Rhythm in a settings sheet: one row height, one label column, every control on
  the same left edge. Nesting is a small sub-heading over rows on those columns,
  never a border or an indent (a frame per level makes a staircase). No heading
  repeats the tab, the step or the field under it (`UiGroup` without a `title`,
  `FieldUi.frame: false`); a group of one field has no heading.
- State never moves the layout. A changed field is the gutter rule and a reset in
  a slot every row keeps (what it was is the reset's tooltip); a required `*`
  shows only while the field is empty.
- Values in the person's terms: lengths in mm (`FieldUi.scale: 1000`, the
  manifest keeps metres), a closed set as a choice and never free text (a strip
  up to about four values, a select beyond; the back end serves a set the library
  types as a string, as `dataset_form` does the ArUco dictionaries), an option
  whose absence means "the library's default" shows that default
  (`FieldUi.implied`, from `dataset_form`'s `detector_defaults`) instead of
  "none", and choosing a kind starts from a real one (`FieldUi.seeds`, e.g.
  `screens/dataset/targetUi.ts`), never zeros. A layout used on two screens is
  one module (`targetUi.ts`).
- Points in 3D are blobs (`fetchFloats`) drawn with `components/ColouredPoints`
  (Depth and the Scene's laser points); a canvas that draws them passes
  `lib/gizmoLayer.ts`'s `showGizmos` as `onCreated`.
- `components/FrameCanvas.tsx` draws overlays as batched SVG layers (one
  `<path>` per colour, never one element per feature), in the detectors'
  coordinates (the centre of pixel *i* is at *i*).
- The 3D scene (`workspaces/Viewer3DWorkspace/`) takes its primitives from
  `@vitavision/three(-react)`; the packages do no camera math, so
  `useBorderRays` back-projects the image border through `undistort_points`
  (a distorted field of view bows; pinhole `K⁻¹` without a back end, and the
  Scene says so when the back end refuses). The border is the camera's image
  size as the run's record states it, else its region of interest
  (`cameraImageSizes.ts`); a camera with neither is its axes, never a guessed
  size. Board and fan outlines are not pickable; frustums pick through a
  padded hull.

## The server (`calibration-studio-server`)

The same app in a browser: one axum binary (`crates/studio-server`) with the
built frontend embedded (`rust-embed`, feature `embed-dist`; a release build
fails without `dist/assets`, a debug build serves a placeholder and says so)
and the full command table over HTTP.

```text
calibration-studio-server [PROJECT] [--root DIR]... [--bind ADDR:PORT] [--config FILE]
    [--token-file FILE] [--state-dir DIR] [--cache-dir DIR] [--dist DIR]
    [--allowed-host HOST]... [--public-origin URL] [--open]
calibration-studio-server token [--rotate] [--state-dir DIR]
```

- **Routes** (`src/lib.rs`, `src/routes.rs`): `POST /api/login` (the token
  → the session cookie; public), `POST /api/logout`, `GET /api/health`
  (public), `POST /api/cmd/{name}` (a command's JSON reply or the
  `StudioError` envelope with a status from its kind), `GET /api/events`
  (server-sent events, resumed from `Last-Event-ID` or `?after=`,
  `X-Accel-Buffering: no`), `GET /api/r/{name}?q=<query JSON>` (a resource,
  with ranges and revalidation), and the frontend for every other `GET`
  (unknown paths answer `index.html`; hashed `assets/*` are immutable).
  Plain commands run on blocking threads behind a semaphore of the CPU count
  with a 120 s limit; jobs run on studio-core's own workers.
- **Roots** are fixed while it runs: `--root` flags and `roots` in the TOML
  `--config` (flags win, lists add up), plus `<state-dir>/samples`. `PROJECT`
  makes a project folder and its dataset folder the only roots and opens the
  project in the page (`#project=` in the printed address).
  `server_info.roots_editable` is false, `add_root` answers `roots_fixed`.
  Recent projects are the device's, in `<state-dir>/state.json`.
- **Token** (`src/token.rs`, `src/auth.rs`): 32 random bytes, base64url, from
  `--token-file`, `$CALIBRATION_STUDIO_TOKEN`, `token_file` in the config, or
  generated once into `<state-dir>/token` (mode 0600); no flag takes the
  value. A loopback bind needs none unless one is configured; any other bind
  always has one. The start-up line prints `http://<host>:<port>/#token=…`;
  the page reads the fragment (`shell/fragment.ts`, before the hash router
  sees it), posts it to `/api/login` and replaces it with `#/`. The cookie is
  `studio_session=<hex SHA-256("studio-session-v1" ‖ token)>; HttpOnly;
  SameSite=Strict; Path=/` (`Secure` behind an https `--public-origin`): no
  session table, it survives a restart and dies with `token --rotate`.
  `Authorization: Bearer <token>` works too. Comparisons are constant-time;
  a failed login waits 250 ms. Without a session only the page, health and
  login answer; everything else is 401 with nothing about the server in it.
- **Requests** (`src/guard.rs`): the `Host` must be this machine (its bind
  address, `localhost`, an IP literal, its name, an `--allowed-host`), once;
  a non-GET must carry this page's `Origin` (or `--public-origin`) and a
  JSON `Content-Type`; `OPTIONS` is 405 and no `Access-Control-*` header is
  ever sent; bodies are at most 4 MiB, queries 8 KiB, event streams 32.
  Every response carries `nosniff`, `no-referrer`, `same-origin` resource
  policy and a CSP whose `script-src` names the hashes of `index.html`'s
  inline scripts.
- **TLS** is a reverse proxy's: bind `127.0.0.1`, pass `--public-origin
  https://calib.example.lan --allowed-host calib.example.lan`, and do not
  buffer `/api/events` (Caddy: `reverse_proxy 127.0.0.1:8757 {
  flush_interval -1 }`).
- **aarch64 Linux:** `cargo zigbuild --release -p studio-server --target
  aarch64-unknown-linux-gnu.2.28` after `bun run build` (any host with zig
  and cargo-zigbuild). `--no-default-features --features embed-dist` leaves
  the Quick Start samples (and their network access) out;
  `server_info.samples` then says so. The bundle workflow builds both Linux
  targets and attaches them to each release as
  `calibration-studio-server-<version>-linux-<arch>.tar.gz`.

## The read-only demo

`bun run build:demo` (Vite's mode `demo`, relative URLs) writes
`dist-demo/`: the app over a third transport, `src/api/transport/static.ts`,
which answers from `demo-data/` instead of a back end, so any static host
serves it from any sub-path (the router is the hash router). A command is
`demo-data/cmd/<name>/<key>.json`, a resource `demo-data/r/<name>/<key>`,
`<key>` the 64-bit FNV-1a hash of the call's arguments as canonical JSON
(`transport/demoKey.ts`, shared with the recorder). A write, a job and any
call nobody recorded reject with `unknown_command` and say the demo does not
offer it; the event stream is open and silent. `isDemo()` (`src/api`) is the
one flag: `useReadOnly` disables what writes, the shell shows
`DemoBanner`, and the session opens the demo's project. `demo-data/` is
committed and recorded by `bun run record:demo` (`playwright.demo.config.ts`:
`scripts/demo-server.mjs` makes and calibrates the `opencv_stereo` sample
through the server's own commands, then `e2e/demo/record.spec.ts` walks the
screens and files every reply); `demo-data/README.md` says what works.

## Testing

- **Vitest** (`bun run test`): `*.test.ts` pure logic, `*.test.tsx` jsdom
  components over `setTransport(createMockTransport({ commands, jobs }))`
  (`src/api/transport/mock.ts`: handlers typed by the table, jobs that
  announce their states, `emit`, `setConnected`, `setReachable`) and the kits
  of `src/test/`; the transports have contract tests of their own.
- **Playwright on the real server** (`bun run test:e2e`, `e2e/server/`):
  `scripts/e2e-server.mjs` copies the fixture library to a temporary root and
  runs the debug server on 127.0.0.1:1431 (`STUDIO_E2E_PORT` moves it, for
  parallel runs) with a token. Install the browser
  once: `bunx playwright install chromium --with-deps`.
- **Smoke** (`bun run test:e2e:smoke`): plain Vite, no back end; every
  screen's address mounts, says no back end answers and logs no error.
- **Rust**: studio-core's command tests (`api/commands/*_tests.rs`, reply
  goldens, the repository's sample projects), studio-server's `tests/http.rs`
  (auth, Host/Origin, no CORS, limits, path escapes, ranges, SSE resume),
  src-tauri's mock-runtime test of the IPC commands and the scheme. The real
  webview and the native dialog are checked by hand
  (`bun run tauri build --debug --no-bundle`).
- **Screenshots** (`bun run test:screens`, port 1433) against a local,
  uncommitted baseline in `e2e/.screens/`; not in CI.
- **The documentation's screenshots** (`bun run build:demo`, then
  `bun run figures`, port 1437): `e2e/demo/figures.spec.ts` photographs the
  read-only demo into `book/src/img/studio-*.png`, which the READMEs and the
  book show; not in CI. Look at them before committing, and keep each under
  300 KB.

The fixture library (`e2e/fixtures/library/`): `planar-demo/` (six 320×240
rendered chessboard views, one camera, written by studio-core's ignored
`write_planar_demo`; the specs calibrate it), `rig-demo/` (a version 1
project, two cameras at 160×120, one view short, an unrecorded `run-001`),
`rig-four-cam/` (four cameras, manifest inline), `referenced-demo/` (a
manifest file of its own), `stereo-sn0042/` and `stereo-sn0042-field/` (two
projects of `Stereo-X1 / SN-0042`, imported runs), `stereo-sn0057/` (a second
unit), `laser-ring/` (six cameras with a laser each, two of them calibrated
off, an imported run and the laser images of a stepped object, written by
studio-core's ignored `write_laser_ring`), `captures-pair/` (a folder of images, not a project) and `vcal-run/`
(a bare `vcal run -o` export).

The specs (`e2e/server/`):

- `auth`: 401 without the token, the fragment login, no token left behind.
- `shell`: the rail, deep links, another client's change, the tray and
  Cancel, the keys, a dropped stream.
- `library`, `library-screen`: the path picker and nothing outside the root;
  the tree by device, New project from `captures-pair`, Import of `vcal-run`.
- `dataset`: the matrix, the draft judged as edited, Save over the revision,
  a change on disk, a referenced manifest.
- `detect`: Detect all, picking and boxing, every exclusion and its undo,
  detector settings previewed.
- `run`: Calibrate on `planar-demo` (an edit, rerun, star, label, cancel, a
  validation message) and a failing `rig-demo`.
- `inspect`: a run of `planar-demo`, then every per-camera tab; the laser
  points and crossings of `laser-ring`, of a view and of an object.
- `compare`, `compare-screen`: the imported `stereo-sn0042` runs (no test,
  and why), two `planar-demo` runs and their projection difference.
- `device`, `device-screen`: `SN-0042`'s history and trends, the type's
  units, a seed previewed, written, set and cleared.

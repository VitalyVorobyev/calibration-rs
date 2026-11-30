# The read-only demo's data

What the read-only demo of Calibration Studio replays: the replies the real
`calibration-studio-server` gave while the app read one calibrated project,
the public sample `opencv_stereo` (OpenCV's stereo calibration sample,
`samples/data/left01–14` and `right01–14`, Apache-2.0, two cameras,
640×480, 13 views of a 6×9 chessboard). The demo build
(`bun run build:demo`, output `dist-demo/`) copies this folder in beside the
page; its transport (`src/api/transport/static.ts`) reads nothing else.

- `cmd/<command>/<key>.json`: a command's reply, `{ "reply": … }` (or
  `{ "error": … }` for a refusal the server gave).
- `r/<resource>/<key>`: a resource's bytes (`.html` for the run's report).
- `<key>`: 16 hex digits, the 64-bit FNV-1a hash of the call's argument
  object as canonical JSON (`src/api/transport/demoKey.ts`).
- `index.json`: every call recorded, one a line (checked by
  `src/api/transport/static.test.ts`); `demo.json`: the sample's credit and
  the project the demo opens.

The project lives at `/demo/samples/opencv_stereo` in every path: the
recorder writes the server's temporary folder that way. The undistorted
frames are stored as 8-bit greyscale PNGs, pixel for pixel what the server
sent as RGBA; everything else is byte for byte the server's. About 6.7 MB.

## Recording it again

From `apps/studio/`, with the Rust toolchain:

```sh
bun install
bunx playwright install chromium   # once
bun run record:demo                # rewrites cmd/, r/, index.json, demo.json
bun run build:demo                 # dist-demo/, servable from any sub-path
```

`record:demo` (`playwright.demo.config.ts`) runs `scripts/demo-server.mjs`,
which builds the debug server and the frontend when missing, fetches the
sample into a fresh state folder (`<tmp>/calibration-studio-demo`) with the
server's own `fetch_sample` (from GitHub, or from the library's sample cache
when it holds the files) and calibrates it once with the server's own
`calibrate`, then starts a clean server over that folder. The recorder,
`e2e/demo/record.spec.ts`, opens the app on it and walks the screens below,
filing every reply. A new recording differs from the last in the run's
timestamps and durations, and in whatever the library computes differently.

## What works in the demo

- **Library**: the project, its card and run.
- **Dataset**: the camera × view matrix with thumbnails, every frame, the
  manifest's form (an edit is not checked or saved).
- **Detect**: the detection overview and every camera's every view (features,
  rejected candidates, scores), the Rejected and Detector tabs.
- **Calibrate**: the configuration as the editor shows it, the run panel.
- **Inspect**: Scene (every view, both cameras' frustums), Frames (every
  camera and view, residual arrows), Parameters, Distortion, Residuals (map
  over all views, records, statistics) and Projection σ for both cameras,
  Quality, and Epipolar (every view, both ways round, the epipolar line of
  every feature).
- **Report**: the run's report page, from the run's menu.

## What does not

- Everything that writes or starts a job is disabled or says the demo does
  not offer it: Run, Save as project default, New project, Import, Quick
  start downloads, Settings' folders, saving the dataset, exclusions, a
  run's label, notes and star, Detect all, detector previews, and Depth's
  Compute disparity.
- Calls nobody recorded answer "Not available in the read-only demo": an
  edited dataset or configuration (validation), a residual map over a
  chosen view or views, an epipolar pick away from a feature, and any
  folder browsing.
- Compare has one run, and Device has no device: both show their empty
  states.

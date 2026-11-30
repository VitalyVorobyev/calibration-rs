// `bun scripts/demo-server.mjs <port>`: the real calibration-studio-server
// that the read-only demo is recorded from (`playwright.demo.config.ts`).
//
// 1. A fresh state folder, `<tmp>/calibration-studio-demo`, whose
//    `samples/` holds the Quick Start sample `opencv_stereo` (OpenCV's
//    stereo sample, Apache-2.0), fetched and made a project by the server's
//    own `fetch_sample`, then calibrated once by its own `calibrate`: a
//    first server on <port + 1> does both and stops.
// 2. A second server over the same folder on <port>, which the recorder
//    reads. It starts with no job behind it, so the demo's job list is
//    empty.
//
// The images come from the sample's publisher, or from the library's sample
// cache when it already holds them (`VISION_CALIBRATION_DATA`, else the
// platform's cache folder): `fetch_sample` checks every file's checksum
// either way. Builds the debug server and the frontend when they are
// missing, as `e2e-server.mjs` does.
import { spawn, spawnSync } from "node:child_process";
import {
  cpSync,
  existsSync,
  mkdirSync,
  readdirSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { homedir, tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const SAMPLE = "opencv_stereo";

const app = join(dirname(fileURLToPath(import.meta.url)), "..");
const port = Number(process.argv[2] ?? "1435");
const token = process.env.STUDIO_DEMO_TOKEN;
if (!token) {
  console.error("demo-server: set STUDIO_DEMO_TOKEN");
  process.exit(2);
}

function run(command, args) {
  const result = spawnSync(command, args, { cwd: app, stdio: "inherit" });
  if (result.status !== 0) process.exit(result.status ?? 1);
}

const exe = process.platform === "win32" ? ".exe" : "";
const binary = join(app, "target", "debug", `calibration-studio-server${exe}`);
if (!existsSync(binary)) run("cargo", ["build", "-p", "studio-server"]);
if (!existsSync(join(app, "dist", "assets"))) run("bun", ["run", "build"]);

// The state folder holds the one root, its `samples/`; the recorder writes
// its paths as `/demo/…` (`e2e/demo/record.spec.ts`).
const state = join(tmpdir(), "calibration-studio-demo");
const cache = join(tmpdir(), "calibration-studio-demo-cache");
rmSync(state, { recursive: true, force: true });
rmSync(cache, { recursive: true, force: true });
mkdirSync(join(state, "samples"), { recursive: true });
writeFileSync(join(state, "token"), `${token}\n`, { mode: 0o600 });

/** The library's sample cache, as `default_cache_dir` finds it. */
function libraryCache() {
  if (process.env.VISION_CALIBRATION_DATA) return process.env.VISION_CALIBRATION_DATA;
  if (process.platform === "darwin")
    return join(homedir(), "Library", "Caches", "vision-calibration");
  if (process.platform === "win32")
    return join(process.env.LOCALAPPDATA ?? "", "vision-calibration");
  return join(
    process.env.XDG_CACHE_HOME ?? join(homedir(), ".cache"),
    "vision-calibration",
  );
}
const cached = join(libraryCache(), SAMPLE);
if (existsSync(cached)) {
  // Only the images: `fetch_sample` writes the manifest and the project.
  for (const name of readdirSync(cached).filter((n) => /\.(jpe?g|png)$/i.test(n))) {
    cpSync(join(cached, name), join(state, "samples", SAMPLE, name));
  }
}

function serve(at) {
  return spawn(
    binary,
    [
      // The server wants a root of its own; the samples' folder is the one
      // there is.
      "--root",
      join(state, "samples"),
      "--bind",
      `127.0.0.1:${at}`,
      "--token-file",
      join(state, "token"),
      "--state-dir",
      state,
      "--cache-dir",
      cache,
      "--dist",
      join(app, "dist"),
    ],
    { cwd: app, stdio: "inherit" },
  );
}

async function waitHealthy(at) {
  for (let i = 0; i < 600; i += 1) {
    try {
      if ((await fetch(`http://127.0.0.1:${at}/api/health`)).ok) return;
    } catch {
      // Not up yet.
    }
    await new Promise((resolve) => setTimeout(resolve, 200));
  }
  throw new Error(`demo-server: no server on ${at}`);
}

async function command(at, name, args) {
  const response = await fetch(`http://127.0.0.1:${at}/api/cmd/${name}`, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${token}`,
      Origin: `http://127.0.0.1:${at}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify(args),
  });
  const body = await response.json();
  if (!response.ok) throw new Error(`${name}: ${JSON.stringify(body)}`);
  return body;
}

/** Start job `name` and wait for its output. */
async function job(at, name, args) {
  let info = await command(at, name, args);
  for (;;) {
    if (info.state.kind === "done") return info.state.output;
    if (info.state.kind === "failed" || info.state.kind === "cancelled") {
      throw new Error(`${name}: ${JSON.stringify(info.state)}`);
    }
    await new Promise((resolve) => setTimeout(resolve, 500));
    info = await command(at, "job_status", { id: info.id });
  }
}

const setup = serve(port + 1);
try {
  await waitHealthy(port + 1);
  const { dir } = await job(port + 1, "fetch_sample", { id: SAMPLE });
  await job(port + 1, "calibrate", { dir, notes: { label: "Demo run" } });
} catch (e) {
  console.error(String(e));
  setup.kill("SIGTERM");
  process.exit(1);
}
setup.kill("SIGTERM");
await new Promise((resolve) => setup.on("exit", resolve));

const server = serve(port);
for (const signal of ["SIGINT", "SIGTERM"]) {
  process.on(signal, () => server.kill(signal));
}
server.on("exit", (code) => process.exit(code ?? 0));

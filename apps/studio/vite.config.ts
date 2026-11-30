import { cpSync, existsSync } from "node:fs";
import { join } from "node:path";
import { defineConfig, type Plugin } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// `bun run dev` in a browser talks to a running calibration-studio-server
// (default address 127.0.0.1:8757; `CALIBRATION_STUDIO_URL` overrides it):
// Vite proxies `/api` to it, so the page gets hot reload against a real
// back end. Without one, the page says no back end answers.
const server = process.env.CALIBRATION_STUDIO_URL ?? "http://127.0.0.1:8757";

// Vite serves the React UI; Tauri's Rust backend runs alongside on
// localhost:1420. The clearScreen / strictPort settings match the
// official Tauri 2 React template so `tauri dev` and `vite` agree on
// the dev URL.
// `vite build --mode demo` (`bun run build:demo`) is the read-only demo: the
// static transport over the recorded replies of `demo-data/`, copied in
// beside the page, with relative URLs so it runs from any sub-path of a
// static host. The app reads the mode as `import.meta.env.MODE`.
const DEMO_DATA = "demo-data";

/** Copy `demo-data/` into the demo build. */
function demoData(): Plugin {
  let outDir = "";
  return {
    name: "studio-demo-data",
    apply: "build",
    configResolved(config) {
      outDir = config.build.outDir;
    },
    closeBundle() {
      if (!existsSync(DEMO_DATA)) {
        throw new Error(
          `${DEMO_DATA}/ is missing: record it with \`bun run record:demo\``,
        );
      }
      cpSync(DEMO_DATA, join(outDir, DEMO_DATA), { recursive: true });
    },
  };
}

export default defineConfig(({ mode }) => ({
  plugins: [react(), tailwindcss(), ...(mode === "demo" ? [demoData()] : [])],
  ...(mode === "demo" ? { base: "./" } : {}),
  clearScreen: false,
  server: {
    port: 1420,
    strictPort: true,
    proxy: {
      "/api": {
        target: server,
        // The server answers only its own Host and Origin.
        changeOrigin: true,
        configure: (proxy) => {
          proxy.on("proxyReq", (request) => request.setHeader("Origin", server));
        },
      },
    },
  },
  envPrefix: ["VITE_", "TAURI_"],
  build: {
    target: "es2021",
    sourcemap: true,
    ...(mode === "demo" ? { outDir: "dist-demo" } : {}),
  },
}));

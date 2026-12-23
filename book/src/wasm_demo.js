// The demo of "Calibrating in the Browser" (browser.md): a synthetic planar
// problem, calibrated by the library's WebAssembly module in `wasm/`. A build
// of the book without the module says so.
(() => {
  const TRUTH = { fx: 1000, fy: 1005, cx: 645, cy: 475, k1: -0.2, k2: 0.06, p1: 0.0005, p2: -0.0003 };
  const NOISE_PX = 0.3;
  const [COLS, ROWS, PITCH_M] = [9, 6, 0.04];
  // The board's tilt about the image axes and turn in the image (radians),
  // and its centre in the camera frame (metres).
  const POSES = [
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.55],
    [0.5, 0.0, 0.1, 0.0, 0.02, 0.55],
    [-0.5, 0.0, -0.1, 0.0, -0.02, 0.55],
    [0.0, 0.5, 0.05, 0.03, 0.0, 0.55],
    [0.0, -0.5, -0.05, -0.03, 0.0, 0.55],
    [0.35, 0.35, 0.2, -0.08, -0.05, 0.6],
    [0.35, -0.35, -0.2, 0.08, -0.05, 0.6],
    [-0.35, 0.35, 0.3, -0.08, 0.05, 0.6],
    [-0.35, -0.35, -0.3, 0.08, 0.05, 0.6],
    [0.6, 0.2, 1.5, 0.0, 0.0, 0.65],
    [-0.2, 0.6, 1.6, 0.0, 0.0, 0.65],
    [0.25, -0.55, 0.8, 0.0, 0.0, 0.7],
  ];

  // Seeded normal deviates (mulberry32 and Box-Muller).
  function normals(seed) {
    let state = seed;
    const uniform = () => {
      state = (state + 0x6d2b79f5) | 0;
      let t = Math.imul(state ^ (state >>> 15), 1 | state);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 2 ** 32;
    };
    return () => Math.sqrt(-2 * Math.log(1 - uniform())) * Math.cos(2 * Math.PI * uniform());
  }

  function project([rx, ry, rz, tx, ty, tz], [bx, by]) {
    // p = Rx * Ry * Rz * (bx, by, 0) + t
    const x1 = Math.cos(rz) * bx - Math.sin(rz) * by;
    const y1 = Math.sin(rz) * bx + Math.cos(rz) * by;
    const x2 = Math.cos(ry) * x1;
    const z2 = -Math.sin(ry) * x1;
    const z = Math.sin(rx) * y1 + Math.cos(rx) * z2 + tz;
    const x = (x2 + tx) / z;
    const y = (Math.cos(rx) * y1 - Math.sin(rx) * z2 + ty) / z;
    const { fx, fy, cx, cy, k1, k2, p1, p2 } = TRUTH;
    const r2 = x * x + y * y;
    const radial = 1 + r2 * (k1 + r2 * k2);
    const xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x);
    const yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y;
    return [fx * xd + cx, fy * yd + cy];
  }

  // The library's `PlanarIntrinsicsInput`.
  function dataset(seed) {
    const normal = normals(seed);
    const board = Array.from({ length: COLS * ROWS }, (_, i) => [
      ((i % COLS) - (COLS - 1) / 2) * PITCH_M,
      (Math.floor(i / COLS) - (ROWS - 1) / 2) * PITCH_M,
      0,
    ]);
    const views = POSES.map((pose) => ({
      obs: {
        points_3d: board,
        points_2d: board.map((p) => project(pose, p).map((v) => v + NOISE_PX * normal())),
      },
      meta: null,
    }));
    return { views };
  }

  const demo = document.getElementById("wasm-demo");
  const button = demo.querySelector("button");
  const status = demo.querySelector("[role=status]");
  const table = demo.querySelector("table");

  function show(result, milliseconds) {
    const { status: covarianceStatus, labels, covariance } = result.uncertainty;
    if (covarianceStatus !== "available") throw new Error("the result has no covariance");
    const estimate = { ...result.camera.intrinsics, ...result.camera.distortion };
    const rows = labels.map((label, i) => {
      const sigma = Math.sqrt(covariance[i][i]);
      const digits = Math.max(0, 1 - Math.floor(Math.log10(sigma)));
      const error = (estimate[label] - TRUTH[label]) / sigma;
      const row = document.createElement("tr");
      for (const text of [
        label,
        String(TRUTH[label]),
        estimate[label].toFixed(digits),
        sigma.toFixed(digits),
        `${error.toFixed(1)}σ`,
      ]) {
        row.insertCell().textContent = text;
      }
      return row;
    });
    table.tBodies[0].replaceChildren(...rows);
    table.hidden = false;
    status.textContent =
      `Mean reprojection error ${result.mean_reproj_error.toFixed(3)} px, ` +
      `calibrated in ${milliseconds.toFixed(0)} ms.`;
  }

  // The module's JavaScript is small. Its WebAssembly is loaded by the first
  // press.
  import("./wasm/vision_calibration_wasm.js").then(
    (library) => {
      let seed = 0;
      button.disabled = false;
      status.textContent = "";
      button.addEventListener("click", async () => {
        button.disabled = true;
        status.textContent = seed === 0 ? "Loading the library." : "Calibrating.";
        try {
          await library.default();
          seed += 1;
          const input = JSON.stringify(dataset(seed));
          const start = performance.now();
          const result = JSON.parse(library.calibratePlanarIntrinsics(input));
          show(result, performance.now() - start);
        } catch (error) {
          table.hidden = true;
          status.textContent = `Failed: ${error.message}`;
        }
        button.disabled = false;
      });
    },
    () => {
      status.textContent = "The WebAssembly module is not in this build of the book.";
    },
  );
})();

/** The read-only demo's transport: its keys are stable, every call the
 * recorder listed has its file in `demo-data/`, and what it cannot answer
 * it refuses as the demo's own error. */
import { afterEach, describe, expect, it, vi } from "vitest";
import { StudioError } from "../transport";
import { canonicalJson, commandFile, demoKey, fnv1a64, resourceFile } from "./demoKey";
import { DEMO_WRITES, staticTransport } from "./static";

/** Every file of `demo-data/` (the glob lists them without loading). */
const files = new Set(
  Object.keys(import.meta.glob("../../../demo-data/**/*")).map((p) =>
    p.replace("../../../demo-data/", ""),
  ),
);
const [indexText] = Object.values(
  import.meta.glob<string>("../../../demo-data/index.json", {
    query: "?raw",
    import: "default",
    eager: true,
  }),
);

interface Call {
  kind: "cmd" | "r";
  name: string;
  args: unknown;
}

describe("the demo's keys", () => {
  it("are canonical JSON: keys sorted at every depth, undefined dropped", () => {
    expect(canonicalJson({ b: 1, a: { d: undefined, c: [1, { y: 2, x: 1 }] } })).toBe(
      '{"a":{"c":[1,{"x":1,"y":2}]},"b":1}',
    );
    expect(canonicalJson(undefined)).toBe("{}");
    expect(canonicalJson(null)).toBe("{}");
    expect(demoKey({ dir: "/demo", id: "run-001" })).toBe(
      demoKey({ id: "run-001", dir: "/demo" }),
    );
  });

  it("are the 64-bit FNV-1a hash of that JSON", () => {
    // The published FNV-1a 64 test vectors.
    expect(fnv1a64("")).toBe("cbf29ce484222325");
    expect(fnv1a64("a")).toBe("af63dc4c8601ec8c");
    expect(fnv1a64("foobar")).toBe("85944171f73967e8");
    // Fixed, so a recording stays readable by a later build.
    expect(demoKey({})).toBe(fnv1a64("{}"));
    expect(commandFile("server_info", {})).toBe(`cmd/server_info/${fnv1a64("{}")}.json`);
    expect(resourceFile("report", { run: { id: "run-001", dir: "/demo/p" } })).toBe(
      `r/report/${fnv1a64('{"run":{"dir":"/demo/p","id":"run-001"}}')}.html`,
    );
  });
});

describe("the recorded demo", () => {
  const calls = (JSON.parse(indexText ?? '{"calls":[]}') as { calls: Call[] }).calls;

  it("lists its calls and describes itself", () => {
    expect(calls.length).toBeGreaterThan(50);
    expect(files.has("demo.json")).toBe(true);
    for (const name of ["server_info", "open_project", "run_export", "list_jobs"]) {
      expect(calls.some((c) => c.kind === "cmd" && c.name === name)).toBe(true);
    }
  });

  it("has a file for every call it lists", () => {
    const missing = calls
      .map((c) =>
        c.kind === "cmd" ? commandFile(c.name, c.args) : resourceFile(c.name, c.args),
      )
      .filter((file) => !files.has(file));
    expect(missing).toEqual([]);
  });

  it("never recorded a write", () => {
    const writes = new Set<string>(DEMO_WRITES);
    expect(calls.filter((c) => writes.has(c.name))).toEqual([]);
  });
});

describe("the static transport", () => {
  afterEach(() => vi.unstubAllGlobals());

  const respond = (status: number, body: unknown) =>
    vi.stubGlobal(
      "fetch",
      vi.fn(() => Promise.resolve(new Response(JSON.stringify(body), { status }))),
    );

  it("answers a recorded reply from the call's file", async () => {
    respond(200, { reply: { version: "x" } });
    await expect(staticTransport.invoke("server_info", {})).resolves.toEqual({
      version: "x",
    });
    expect(fetch).toHaveBeenCalledWith(`/demo-data/${commandFile("server_info", {})}`);
  });

  it("replays a recorded refusal as the server's error", async () => {
    respond(200, { error: { kind: "invalid", message: "camera 3 out of range" } });
    const error = await staticTransport
      .invoke("residual_map", {})
      .catch((e: unknown) => e);
    expect(error).toBeInstanceOf(StudioError);
    expect((error as StudioError).kind).toBe("invalid");
  });

  it("refuses a write, a job and an unrecorded call as the demo's own", async () => {
    respond(404, "Not found");
    for (const name of ["save_project", "calibrate", "detect_preview", "list_dir"]) {
      const error = await staticTransport.invoke(name, {}).catch((e: unknown) => e);
      expect(error).toBeInstanceOf(StudioError);
      expect((error as StudioError).kind).toBe("unknown_command");
      expect((error as StudioError).message).toMatch(/read-only demo/);
    }
    // A write never asks the host.
    expect(fetch).toHaveBeenCalledTimes(1);
  });

  it("names a resource by its key and reports an open, silent stream", () => {
    expect(staticTransport.resourceUrl("image", { path: "/demo/a.jpg" })).toBe(
      `/demo-data/${resourceFile("image", { path: "/demo/a.jpg" })}`,
    );
    const onStatus = vi.fn();
    const subscription = staticTransport.subscribe(() => undefined, undefined, onStatus);
    expect(onStatus).toHaveBeenCalledWith(true);
    subscription.close();
  });
});

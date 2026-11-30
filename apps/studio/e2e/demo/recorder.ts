/** The read-only demo's recorder: every `/api/cmd/*` reply and `/api/r/*`
 * body the page receives from the real server, filed under the key the
 * static transport computes for the same call (`src/api/transport/demoKey.ts`,
 * shared), with the server's folder written as `/demo`. */
import type { BrowserContext, Request, Response } from "@playwright/test";
import { mkdirSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { commandFile, resourceFile } from "../../src/api/transport/demoKey";
import { greyPng } from "./png";

/** What the page asked, as the demo will ask it. */
export interface Call {
  kind: "cmd" | "r";
  name: string;
  args: unknown;
}

interface Entry extends Call {
  file: string;
  body: Buffer;
  /** A refusal, kept only while no reply to the same call arrives. */
  error: boolean;
}

/** The media types whose bodies may name the server's folder. */
const TEXT = /^(application\/json|text\/|image\/svg)/;

export class Recorder {
  private readonly entries = new Map<string, Entry>();
  private readonly pending: Promise<void>[] = [];

  /** `roots`: the server's folder as it may be written (the canonical path
   * first: it contains the other on macOS); each becomes `/demo`. */
  constructor(private readonly roots: string[]) {}

  /** `text` with the server's folder written as `/demo`. */
  rewrite(text: string): string {
    return this.roots.reduce((t, root) => t.split(root).join("/demo"), text);
  }

  /** Requests under way (the event stream aside). */
  private inflight = 0;
  private lastActivity = Date.now();

  /** Record what the pages of `context` receive from now on (a report
   * opened in a tab of its own included). */
  attach(context: BrowserContext): void {
    const counted = (request: Request) => !request.url().includes("/api/events");
    context.on("request", (request) => {
      if (!counted(request)) return;
      this.inflight += 1;
      this.lastActivity = Date.now();
    });
    const done = (request: Request) => {
      if (!counted(request)) return;
      this.inflight -= 1;
      this.lastActivity = Date.now();
    };
    context.on("requestfinished", done);
    context.on("requestfailed", done);
    context.on("response", (response) => {
      this.pending.push(this.take(response).catch(() => undefined));
    });
  }

  /** Wait until nothing has been asked or answered for `quietMs`, and every
   * answer heard is read. */
  async idle(quietMs = 400): Promise<void> {
    const deadline = Date.now() + 60_000;
    while (Date.now() < deadline) {
      if (this.inflight <= 0 && Date.now() - this.lastActivity >= quietMs) break;
      await new Promise((resolve) => setTimeout(resolve, 50));
    }
    while (this.pending.length > 0) await Promise.all(this.pending.splice(0));
  }

  private async take(response: Response): Promise<void> {
    const url = new URL(response.url());
    const status = response.status();
    const command = /^\/api\/cmd\/([a-z_]+)$/.exec(url.pathname);
    if (command) {
      const name = command[1]!;
      // A login wall or a gone server is not an answer worth replaying.
      if (status === 401 || status >= 500) return;
      const args = JSON.parse(
        this.rewrite(response.request().postData() ?? "{}"),
      ) as unknown;
      const text = this.rewrite((await response.body()).toString("utf8"));
      const value = JSON.parse(text) as unknown;
      const ok = response.ok();
      const body = Buffer.from(JSON.stringify(ok ? { reply: value } : { error: value }));
      this.put({
        kind: "cmd",
        name,
        args,
        file: commandFile(name, args),
        body,
        error: !ok,
      });
      return;
    }
    const resource = /^\/api\/r\/([a-z_]+)$/.exec(url.pathname);
    if (resource && status === 200) {
      const name = resource[1]!;
      const query = JSON.parse(
        this.rewrite(url.searchParams.get("q") ?? "{}"),
      ) as unknown;
      let body = await response.body();
      const type = response.headers()["content-type"] ?? "";
      if (TEXT.test(type)) body = Buffer.from(this.rewrite(body.toString("utf8")));
      else if (type.startsWith("image/png")) body = greyPng(body);
      this.put({
        kind: "r",
        name,
        args: query,
        file: resourceFile(name, query),
        body,
        error: false,
      });
    }
  }

  private put(entry: Entry): void {
    const known = this.entries.get(entry.file);
    if (known && !(known.error && !entry.error)) return;
    this.entries.set(entry.file, entry);
  }

  /** The calls recorded so far. */
  calls(): Call[] {
    return [...this.entries.values()].map(({ kind, name, args }) => ({
      kind,
      name,
      args,
    }));
  }

  /** Write every recording under `dir` (its `cmd/` and `r/` emptied first;
   * the README stays) with its index, `index.json`: each call in a stable
   * order. */
  write(dir: string, extra: Record<string, unknown>): void {
    for (const sub of ["cmd", "r"])
      rmSync(join(dir, sub), { recursive: true, force: true });
    const sorted = [...this.entries.values()].sort((a, b) =>
      a.file < b.file ? -1 : a.file > b.file ? 1 : 0,
    );
    for (const entry of sorted) {
      const path = join(dir, entry.file);
      mkdirSync(dirname(path), { recursive: true });
      writeFileSync(path, entry.body);
    }
    // One call a line: small, and a re-recording diffs line by line.
    const lines = sorted.map(({ kind, name, args }) =>
      JSON.stringify({ kind, name, args }),
    );
    writeFileSync(join(dir, "index.json"), `{"calls":[\n${lines.join(",\n")}\n]}\n`);
    for (const [file, value] of Object.entries(extra)) {
      writeFileSync(join(dir, file), `${JSON.stringify(value, null, 2)}\n`);
    }
  }
}

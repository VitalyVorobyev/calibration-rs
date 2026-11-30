/** The key a recorded reply is filed under in the read-only demo: a hash of
 * the call's argument object in canonical JSON. The recorder
 * (`e2e/demo/record.spec.ts`) and the static transport (`static.ts`) both
 * compute it here, so a call the demo replays finds the reply recorded for
 * the same arguments. Plain TypeScript with no DOM or Node API, synchronous
 * (a resource's URL is), and the same in every browser and in Node. */

/** `value` as JSON with every object's keys sorted, at every depth;
 * `undefined` members are dropped and an `undefined` or `null` value is
 * `{}`, as the HTTP transport sends an argument object. */
export function canonicalJson(value: unknown): string {
  return JSON.stringify(value ?? {}, (_key, v: unknown) => {
    if (v === null || typeof v !== "object" || Array.isArray(v)) return v;
    const sorted: Record<string, unknown> = {};
    for (const k of Object.keys(v).sort()) sorted[k] = (v as Record<string, unknown>)[k];
    return sorted;
  });
}

const FNV_OFFSET = 0xcbf29ce484222325n;
const FNV_PRIME = 0x100000001b3n;
const MASK_64 = (1n << 64n) - 1n;

/** The 64-bit FNV-1a hash of `text`'s UTF-8 bytes, as 16 hex digits. Not a
 * cryptographic hash: it names a few hundred recorded files. */
export function fnv1a64(text: string): string {
  let hash = FNV_OFFSET;
  for (const byte of new TextEncoder().encode(text)) {
    hash ^= BigInt(byte);
    hash = (hash * FNV_PRIME) & MASK_64;
  }
  return hash.toString(16).padStart(16, "0");
}

/** The key of a call with argument object (or resource query) `args`. */
export function demoKey(args: unknown): string {
  return fnv1a64(canonicalJson(args));
}

/** The file extension a resource is recorded with, where the browser needs
 * one to show it (a report opens in a tab of its own). */
const RESOURCE_EXTENSION: Record<string, string> = { report: ".html" };

/** Where the reply of command `name` to `args` is recorded, under
 * `demo-data/`. */
export function commandFile(name: string, args: unknown): string {
  return `cmd/${name}/${demoKey(args)}.json`;
}

/** Where resource `name` for `query` is recorded, under `demo-data/`. */
export function resourceFile(name: string, query: unknown): string {
  return `r/${name}/${demoKey(query)}${RESOURCE_EXTENSION[name] ?? ""}`;
}

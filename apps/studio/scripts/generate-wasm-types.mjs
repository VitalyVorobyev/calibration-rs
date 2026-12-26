// Generate the TypeScript types of the JavaScript bindings' JSON,
// `crates/vision-calibration-wasm/src/types.d.ts`, from the JSON Schemas in
// `schemas/` (`cargo xtask emit-schemas` writes those from the Rust types).
// The crate puts the file into the declarations of its npm package.
//
// Run via `bun run generate:wasm-types`, after `emit-schemas`. It lives here
// for the app's pinned json-schema-to-typescript and prettier.
import { compile } from "json-schema-to-typescript";
import { readFile, writeFile } from "node:fs/promises";
import { resolve } from "node:path";

const root = resolve(import.meta.dirname, "../../..");
const out = resolve(root, "crates/vision-calibration-wasm/src/types.d.ts");

// Each schema, and its root type's name in Rust.
const ROOTS = {
  planar_intrinsics_input: "PlanarIntrinsicsInput",
  planar_intrinsics_config: "PlanarIntrinsicsConfig",
  planar_intrinsics_export: "PlanarIntrinsicsExport",
  interchange_files: "InterchangeFiles",
};
// `$defs` renamed as in the Python package (`xtask/src/emit_schemas.rs`).
const RENAMES = { Iso3Schema: "Iso3", View: "PlanarView" };

/** A description without what only rustdoc reads: the link brackets, and the
 * example, which is Rust. */
const cleanDoc = (doc) =>
  doc
    .replace(/\n+# Example\n[^]*?```\n[^]*?```/g, "")
    .replace(/\[(`[^`\]]+`)\](\([^)\s]*\))?/g, "$1");

const typeName = (def) => RENAMES[def] ?? def;

/** `node` with every reference replaced by the TypeScript name it stands for.
 * json-schema-to-typescript would copy the type of a `$ref` that has a
 * description, and drop the properties that stand beside one. */
function convert(node) {
  if (Array.isArray(node)) return node.map(convert);
  if (typeof node !== "object" || node === null) return node;
  const { $ref, description, ...rest } = node;
  const doc =
    typeof description === "string" ? { description: cleanDoc(description) } : {};
  // A property named "description" is a schema, not a text.
  if (description !== undefined && !doc.description) rest.description = description;
  if ($ref === undefined) {
    const entries = Object.entries(rest).map(([key, value]) => [key, convert(value)]);
    return { ...Object.fromEntries(entries), ...doc };
  }
  const named = { tsType: typeName($ref.replace("#/$defs/", "")) };
  return rest.properties
    ? { ...doc, allOf: [named, convert(rest)] }
    : { ...named, ...doc };
}

const definitions = {};
function define(name, schema) {
  const known = definitions[name];
  if (known && JSON.stringify(known) !== JSON.stringify(schema)) {
    throw new Error(`two schemas are named ${name}`);
  }
  definitions[name] = schema;
}
for (const [file, name] of Object.entries(ROOTS)) {
  const path = resolve(root, "schemas", `${file}.json`);
  const {
    $defs,
    $schema: _,
    title: __,
    ...schema
  } = JSON.parse(await readFile(path, "utf8"));
  define(name, convert(schema));
  for (const [def, value] of Object.entries($defs ?? {})) {
    define(typeName(def), convert(value));
  }
}

// A wrapper whose properties reference every definition, so that each becomes
// an exported type; its own interface is dropped.
const names = Object.keys(definitions).sort();
const wrapper = "GeneratedRoot";
const types = await compile(
  {
    title: wrapper,
    type: "object",
    additionalProperties: false,
    properties: Object.fromEntries(names.map((n) => [n, { $ref: `#/definitions/${n}` }])),
    definitions,
  },
  wrapper,
  {
    bannerComment: `// The JSON of the bindings. Generated from the library's JSON Schemas by
// \`bun run generate:wasm-types\`; do not edit.`,
    additionalProperties: false,
    format: false,
  },
);
const body = types.replace(
  new RegExp(`export interface ${wrapper} \\{[^]*?\\n\\}\\n`),
  "",
);
if (body === types) throw new Error(`no ${wrapper} to drop`);
await writeFile(out, body);
console.log(`wrote ${out}`);

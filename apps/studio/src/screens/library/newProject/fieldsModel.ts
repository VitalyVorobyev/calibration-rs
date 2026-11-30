/** An open field of the draft manifest that is a structure (the pose
 * columns, a whole pose convention, the pairing), asked in the New project
 * dialog as a small form of its own: the Dataset form's layout for just
 * that field, the value it starts from, and whether it is complete enough
 * to confirm. */
import {
  defaultValueForSchema,
  fieldAt,
  fieldsAt,
  getAtPath,
  resolveSchema,
  setAtPath,
  shapeOf,
  type FieldUi,
  type JsonSchema,
  type UiSchema,
} from "@vitavision/forms";
import type { DatasetSpec } from "../../../api/generated/types";
import { datasetUi, tabOfPath } from "../../dataset/datasetUi";

/** `spec` with a value at `path` for the form to show: the draft's, else
 * the schema's seed (an empty column map, a convention at its first
 * values). The seed is only shown until it is confirmed or edited. */
export function fieldsValue(
  spec: DatasetSpec,
  path: string,
  schema: JsonSchema,
): DatasetSpec {
  const now = getAtPath(spec, path);
  if (now !== undefined && now !== null) return spec;
  const info = fieldAt(schema, path, schema, spec);
  if (!info) return spec;
  const seed = defaultValueForSchema(resolveSchema(info.schema, schema).schema, schema);
  return setAtPath(spec, path, seed) as DatasetSpec;
}

/** The form layout for the field at `path`: the Dataset form's own labels,
 * orders and seeds for it, every other field hidden, and the structures on
 * its path shown without a frame or an on/off switch (the question names
 * them). */
export function fieldsUi(spec: DatasetSpec, path: string, schema: JsonSchema): UiSchema {
  const base = datasetUi(
    spec.topology,
    spec.cameras.length,
    tabOfPath(path) ?? "cameras",
    spec.target.kind,
  );
  const parts = path.split(".");
  const top = parts[0]!;
  const fields: Record<string, FieldUi> = {};
  for (const [key, ui] of Object.entries(base.fields ?? {})) {
    if (key === top || key.startsWith(`${top}.`)) fields[key] = ui;
  }
  for (const f of fieldsAt(schema, "", schema, spec)) {
    if (f.key !== top) fields[f.key] = { hidden: true };
  }
  for (let i = 1; i <= parts.length; i++) {
    const at = parts.slice(0, i).join(".");
    fields[at] = { ...fields[at], hidden: false, presence: "implicit", frame: false };
    if (i === parts.length) break;
    for (const f of fieldsAt(schema, at, schema, spec)) {
      if (f.key !== parts[i]) fields[`${at}.${f.key}`] = { hidden: true };
    }
  }
  return { labelPlacement: "side", fields };
}

/** Whether the field at `path` of `spec` is filled in: every required part
 * present, no text empty, a list of names not empty, an enum one of its
 * values. What the library checks beyond that (a rotation-column count
 * against the format) is its preview's to say. */
export function fieldsComplete(
  spec: DatasetSpec,
  path: string,
  schema: JsonSchema,
): boolean {
  const info = fieldAt(schema, path, schema, spec);
  return info !== undefined && complete(info.schema, getAtPath(spec, path), schema);
}

type Obj = Record<string, unknown>;

const isObj = (v: unknown): v is Obj =>
  typeof v === "object" && v !== null && !Array.isArray(v);

function complete(node: JsonSchema, value: unknown, root: JsonSchema): boolean {
  if (value === undefined || value === null) return false;
  const shape = shapeOf(node, root);
  const fieldsOf = (
    fields: { key: string; schema: JsonSchema; required: boolean }[],
    v: Obj,
  ) =>
    fields.every((f) =>
      v[f.key] === undefined || (v[f.key] === null && !f.required)
        ? !f.required
        : complete(f.schema, v[f.key], root),
    );
  switch (shape.kind) {
    case "object":
      return isObj(value) && fieldsOf(shape.fields, value);
    case "string":
      return typeof value === "string" && value.trim() !== "";
    case "string-list":
      return (
        Array.isArray(value) &&
        value.length > 0 &&
        value.every((v) => typeof v === "string" && v.trim() !== "")
      );
    case "integer":
    case "number":
      return typeof value === "number" && Number.isFinite(value);
    case "boolean":
      return typeof value === "boolean";
    case "enum":
      return shape.options.some((o) => o.value === value);
    case "tagged": {
      if (!isObj(value)) return false;
      const variant = shape.variants.find((v) => v.tag === value[shape.discriminator]);
      return variant !== undefined && fieldsOf(variant.fields, value);
    }
    case "external": {
      if (typeof value === "string") {
        return shape.variants.some((v) => v.tag === value && v.payload === undefined);
      }
      if (!isObj(value) || Object.keys(value).length !== 1) return false;
      const [tag] = Object.keys(value);
      const variant = shape.variants.find((v) => v.tag === tag);
      return (
        variant !== undefined &&
        (variant.payload === undefined || complete(variant.payload, value[tag!], root))
      );
    }
    default:
      return true;
  }
}

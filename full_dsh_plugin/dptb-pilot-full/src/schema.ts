import { assertSupportedJsonSchema, type JsonSchemaNode } from '@deepseek-ai/dsh-tools'

export type Schema = Record<string, unknown>

/** DSH supports an intentionally smaller JSON Schema vocabulary. Python always
 * validates the original schema, including unions and typed dictionaries. */
export function projectSchema(input: Schema, notes: string[] = [], path = '$'): JsonSchemaNode {
  const supported = new Set(['type', 'properties', 'required', 'additionalProperties', 'items', 'enum', 'const', 'oneOf', 'anyOf', 'format', 'description', 'title', 'default', 'examples'])
  for (const key of Object.keys(input)) {
    if (!supported.has(key)) throw new Error(`${path}: unsupported schema keyword ${key}`)
  }
  const out: Schema = { ...input }
  if ('format' in out) {
    if (out.format !== 'path') throw new Error(`${path}: unsupported format ${out.format}`)
    delete out.format
    out.description = `${out.description ?? ''} File or directory path.`.trim()
  }
  if (Array.isArray(out.anyOf)) {
    const branches = out.anyOf as Schema[]
    // Nullable and disjoint primitive unions preserve their exact semantics.
    const types = branches.map(b => b.type)
    const disjoint = types.every(t => typeof t === 'string') && new Set(types).size === types.length
      && !(types.includes('integer') && types.includes('number'))
    if (disjoint && branches.length > 1) out.oneOf = branches
    else {
      notes.push(`${path}: union validated in Python`)
      for (const b of branches) projectSchema(b, notes, path)
      for (const key of Object.keys(out)) if (!['description', 'title', 'default', 'examples'].includes(key)) delete out[key]
    }
    delete out.anyOf
  }
  if (out.properties) out.properties = Object.fromEntries(Object.entries(out.properties as Record<string, Schema>)
    .map(([key, schema]) => [key, projectSchema(schema, notes, `${path}.${key}`)]))
  if (out.items) out.items = projectSchema(out.items as Schema, notes, `${path}[]`)
  if (out.oneOf) out.oneOf = (out.oneOf as Schema[]).map(s => projectSchema(s, notes, path))
  if (typeof out.additionalProperties === 'object' && out.additionalProperties !== null) {
    projectSchema(out.additionalProperties as Schema, notes, `${path}.*`)
    out.additionalProperties = true
    notes.push(`${path}: dictionary values validated in Python`)
  }
  assertSupportedJsonSchema(out)
  return out as JsonSchemaNode
}

export const object = (properties: Record<string, Schema> = {}, required: string[] = []): Schema =>
  ({ type: 'object', properties, required, additionalProperties: false })
export const string: Schema = { type: 'string' }
export const jsonObject: Schema = { type: 'object', additionalProperties: true }

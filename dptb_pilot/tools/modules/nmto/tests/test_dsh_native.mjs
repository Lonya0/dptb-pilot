import test from 'node:test'
import assert from 'node:assert/strict'
import { spawnSync } from 'node:child_process'
import { fileURLToPath } from 'node:url'
import { createRequire } from 'node:module'
import path from 'node:path'

const repo = fileURLToPath(new URL('../../../../../', import.meta.url))
const plugin = path.join(repo, 'full_dsh_plugin/dptb-pilot-full')
const require = createRequire(path.join(plugin, 'package.json'))
const { assertSupportedJsonSchema, validateJsonSchemaValue } = require('@deepseek-ai/dsh-tools')
const { projectSchema } = await import(new URL('../../../../../full_dsh_plugin/dptb-pilot-full/lib/schema.js', import.meta.url))
const { Bridge } = await import(new URL('../../../../../full_dsh_plugin/dptb-pilot-full/lib/bridge.js', import.meta.url))
const { apply } = await import(new URL('../../../../../full_dsh_plugin/dptb-pilot-full/lib/index.js', import.meta.url))
const python = process.env.NMTO_TEST_PYTHON || path.join(repo, process.platform === 'win32' ? '.venv/Scripts/python.exe' : '.venv/bin/python')
const script = `import json, sys
from dptb_pilot.tools.modules.nmto.tests.preview import preview_runtime
preview=preview_runtime()
sys.path.insert(0, preview.name)
from runtime.registry import ToolRegistry
r=ToolRegistry()
items=[]
for name in r.names():
 if name.startswith('nmto_'):
  s=r.get(name)
  items.append(dict(name=name,available=True,description=s.description,category=s.category,remote_capable=s.remote_capable,requires_confirmation=s.requires_confirmation,input_schema=s.schema()))
print(json.dumps(items))`
const processResult = spawnSync(python, ['-c', script], { cwd: repo, encoding: 'utf8',
  env: { ...process.env, PYTHONPATH: [path.join(repo, 'full_codex_plugin/dptb-pilot-full'), repo].join(path.delimiter), PYTHONUTF8: '1' } })
assert.equal(processResult.status, 0, processResult.stderr)
const catalog = JSON.parse(processResult.stdout)

test('all actual NMTO schemas survive DSH projection', () => {
  assert.equal(catalog.length, 15)
  for (const item of catalog) {
    const projected = projectSchema(item.input_schema, [])
    assertSupportedJsonSchema(projected)
  }
  const projected = projectSchema(catalog.find(x => x.name === 'nmto_run_negf').input_schema, [])
  assert.deepEqual(validateJsonSchemaValue(projected, { kmat_file: 'KMAT', energies_ry: [.3] }), [])
  assert.ok(validateJsonSchemaValue(projected, { kmat_file: 'KMAT', energies_ry: ['bad'] }).length)
})

test('DSH registers NMTO tools and uses approval plus explicit remote routing', async t => {
  const registered = new Map(), calls = [], approvals = []
  const load = Bridge.load
  Bridge.load = async () => ({ installation: { workspaces: [repo] }, remember: async b => b,
    call: async (binding, operation, params, options) => {
      if (operation === 'catalog') return { tools: catalog }
      calls.push({ operation, params, options })
      return { status: 'succeeded' }
    } })
  t.after(() => { Bridge.load = load })
  const ctx = { tools: { register: definition => registered.set(definition.name, definition) },
    approval: { request: async request => { approvals.push(request); return 'allowed-once' } },
    systemPrompt: { section: () => {} }, effect: () => {}, agents: {} }
  await apply(ctx, { installationPath: 'fixture', eventPollMs: 5000, ipcTimeoutMs: 1000, maxResponseBytes: 1024 })
  for (const item of catalog) assert.ok(registered.has(item.name), item.name)
  const exec = { agent: { id: 'nmto-chat', session: { header: { cwd: repo } } },
    signal: new AbortController().signal, callId: 'nmto-call', name: 'nmto_run_negf', concludeTurn: () => {} }
  await registered.get('nmto_run_negf').execute({ kmat_file: 'KMAT', energies_ry: [.3] }, exec)
  assert.equal(approvals.length, 1)
  assert.equal(calls.at(-1).operation, 'tool.call')
  await registered.get('dptb_task_submit').execute({ name: 'nmto_run_pipeline', arguments: { workspace: 'case' }, profile: 'cpu' }, exec)
  assert.equal(calls.at(-1).operation, 'task.submit')
})

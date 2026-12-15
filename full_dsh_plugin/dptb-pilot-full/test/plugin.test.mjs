import test from 'node:test'
import { spawnSync } from 'node:child_process'
import assert from 'node:assert/strict'
import { mkdtemp, mkdir, writeFile, readFile, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { delimiter, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { assertSupportedJsonSchema, validateJsonSchemaValue } from '@deepseek-ai/dsh-tools'
import { projectSchema } from '../lib/schema.js'
import { Bridge } from '../lib/bridge.js'
import { Delivery } from '../lib/delivery.js'
import { apply } from '../lib/index.js'

const repo = fileURLToPath(new URL('../../../', import.meta.url))

test('schema projection preserves nullable values and delegates overlapping unions without narrowing', () => {
  const notes = []
  const schema = projectSchema({ type: 'object', additionalProperties: false, properties: {
    path: { anyOf: [{ type: 'string', format: 'path' }, { type: 'null' }] },
    numeric: { anyOf: [{ type: 'integer' }, { type: 'number' }] },
    mapping: { type: 'object', additionalProperties: { type: 'number' } },
  }, required: ['path'] }, notes)
  assertSupportedJsonSchema(schema)
  assert.deepEqual(validateJsonSchemaValue(schema, { path: null, numeric: 1 }), [])
  assert.deepEqual(validateJsonSchemaValue(schema, { path: '输入.vasp', numeric: 1.5 }), [])
  assert.ok(validateJsonSchemaValue(schema, { path: 123 }).length)
  assert.ok(validateJsonSchemaValue(schema, { path: null, unexpected: 1 }).length)
  assert.equal(notes.length, 2)
  assert.throws(() => projectSchema({ type: 'string', pattern: '[a-z]' }), /unsupported/)
})

test('native tools enforce parameter schema, approval, and explicit remote routing', async t => {
  const root = await mkdtemp(join(tmpdir(), 'dptb-dsh-host-'))
  t.after(() => rm(root, { recursive: true, force: true }))
  const calls = [], tools = new Map(), approvals = [], sections = []
  const bridge = { installation: { workspaces: [root] }, remember: async b => b,
    call: async (binding, operation, params, options) => {
      calls.push({ binding, operation, params, options })
      if (operation === 'catalog') return { tools: [{ name: 'calculate', description: 'science', available: true,
        requires_confirmation: true, category: 'scientific', input_schema: {
          type: 'object', properties: { value: { type: 'number' } }, required: ['value'], additionalProperties: false } }] }
      if (operation === 'workflow.get') return { workflow: { tasks: ['full approved parameters'] }, plan_digest: 'digest' }
      return { state_id: 'task-1', status: 'queued' }
    },
  }
  const load = Bridge.load
  Bridge.load = async () => bridge
  t.after(() => { Bridge.load = load })
  const ctx = { tools: { register: d => { assertSupportedJsonSchema(d.parameters); assert.ok(!tools.has(d.name)); tools.set(d.name, d) } },
    approval: { request: async r => { approvals.push(r); return 'allowed-once' } },
    systemPrompt: { section: s => sections.push(s) }, effect: () => {}, agents: {} }
  await apply(ctx, { installationPath: 'test', eventPollMs: 5000, ipcTimeoutMs: 1000, maxResponseBytes: 1024 })
  assert.ok(tools.size >= 35)
  assert.equal(sections.length, 1)
  const exec = { agent: { id: 'chat-1', session: { header: { cwd: root } } },
    signal: new AbortController().signal, callId: 'call-1', name: 'calculate', concludeTurn: () => {} }
  await assert.rejects(tools.get('calculate').execute({ value: 'bad' }, exec), /must|number/)
  assert.equal(approvals.length, 0)
  await tools.get('calculate').execute({ value: 3 }, exec)
  assert.equal(approvals.length, 1)
  assert.equal(calls.at(-1).operation, 'tool.call')
  assert.equal(calls.at(-1).options.approved, true)
  ctx.approval.request = async () => 'rejected'
  const before = calls.length
  await assert.rejects(tools.get('dptb_task_submit').execute({ name: 'calculate', arguments: { value: 3 }, profile: 'bohrium' }, exec), /approval/)
  assert.equal(calls.length, before)
  ctx.approval.request = async r => { approvals.push(r); return 'allowed-once' }
  await tools.get('dptb_profile_upsert').execute({ id: 'cpu', profile: { type: 'slurm', resources: { custom_flags: ['source /env.sh'] } } }, exec)
  assert.equal(calls.at(-1).operation, 'profile.upsert')
  assert.equal(calls.at(-1).options.approved, true)
  await tools.get('dptb_profile_import_dispatcher').execute({ id: 'gpu', file: 'flow.json', step: 'gpu', key_file: 'key' }, exec)
  assert.equal(calls.at(-1).operation, 'profile.import_dispatcher')
  assert.equal(calls.at(-1).options.approved, true)
  await tools.get('dptb_workflow_approve').execute({ id: 'workflow', plan_digest: 'digest' }, exec)
  assert.match(approvals.at(-1).reason, /full approved parameters/)
  let concluded = false
  await tools.get('dptb_continuation_wait').execute({}, { ...exec, concludeTurn: () => { concluded = true } })
  assert.ok(concluded)
})

test('delivery resumes exact session, flushes once, and cannot duplicate a claimed event', async t => {
  const root = await mkdtemp(join(tmpdir(), 'dptb-dsh-delivery-'))
  t.after(() => rm(root, { recursive: true, force: true }))
  const event = { id: 'event-1', goal_id: 'goal-1', thread_id: 'chat-1', status: 'pending',
    client_message_id: 'message-1', summary_path: join(root, 'summary.json') }
  let live, resumes = 0, flushes = 0
  const messages = [], history = []
  const agent = { id: 'chat-1', status: 'idle', inbox: { nextTurn: [], nextStep: [] },
    session: { header: { cwd: root }, readEvents: async () => history },
    followup: message => { messages.push(message); history.push({ type: 'user/message', data: message }) } }
  const ctx = { agents: { get: () => live, resume: async args => {
    assert.equal(args.resumeSessionId, 'chat-1'); resumes++; live = agent; return { agent }
  } }, parallel: async () => { flushes++ } }
  const bridge = { call: async (_binding, operation, params) => {
    if (operation === 'outbox.claim') {
      if (event.status !== 'pending') return { claimed: false }
      event.status = 'delivering'; event.claim = params.claim; return { claimed: true }
    }
    if (operation === 'outbox.record') { assert.equal(params.claim, event.claim); event.status = params.status }
  } }
  const delivery = new Delivery(ctx, bridge, () => {})
  const binding = { workspace: root, sessionId: 'chat-1' }
  await delivery.deliver(binding, event)
  await delivery.deliver(binding, event)
  assert.equal(resumes, 1)
  assert.equal(messages.length, 1)
  assert.equal(messages[0].source.kind, 'dptb-pilot')
  assert.equal(flushes, 1)
  assert.equal(event.status, 'queued')
})

test('busy user chat defers completion and interrupted delivery is not blindly requeued', async t => {
  const root = await mkdtemp(join(tmpdir(), 'dptb-dsh-busy-'))
  t.after(() => rm(root, { recursive: true, force: true }))
  const agent = { status: 'running', inbox: { nextTurn: [], nextStep: [] },
    session: { header: { cwd: root }, readEvents: async () => [] }, followup: () => { throw new Error('must not send') } }
  const calls = []
  const delivery = new Delivery({ agents: { get: () => agent } }, { call: async (...args) => { calls.push(args) } }, () => {})
  const binding = { workspace: root, sessionId: 'chat' }
  const event = { thread_id: 'chat', id: 'event', status: 'pending', client_message_id: 'message' }
  await delivery.deliver(binding, event)
  assert.equal(calls.length, 0)
  agent.status = 'idle'
  event.status = 'delivering'; event.claim = 'old-host'
  await delivery.deliver(binding, event)
  assert.equal(calls[0][1], 'outbox.record')
  assert.equal(calls[0][2].status, 'delivery_unknown')
})

test('real Python catalog covers all current Full tools and every projected schema is valid', { timeout: 180000 }, async t => {
  const root = await mkdtemp(join(tmpdir(), 'dptb-dsh-catalog-'))
  t.after(() => rm(root, { recursive: true, force: true }))
  const python = process.env.DPTB_TEST_PYTHON ?? join(repo, '.venv', process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python')
  const bridge = new Bridge({ repositoryRoot: repo, pythonPath: python, hostId: 'test', workspaces: [root] }, root,
    { timeoutMs: 150000, maxResponseBytes: 33554432 })
  const catalog = await bridge.call({ workspace: root, sessionId: 'catalog' }, 'catalog')
  const expected = spawnSync(python, ['-c', 'import json; from runtime.registry import TOOL_IMPORTS; print(json.dumps([name for _, name, _ in TOOL_IMPORTS]))'], {
    cwd: repo, encoding: 'utf8', timeout: 60000,
    env: { ...process.env, PYTHONPATH: [join(repo, 'full_codex_plugin/dptb-pilot-full'), repo].join(delimiter) },
  })
  assert.equal(expected.status, 0, expected.stderr)
  assert.deepEqual(catalog.tools.map(tool => tool.name).sort(), JSON.parse(expected.stdout).sort())
  for (const tool of catalog.tools) assertSupportedJsonSchema(projectSchema(tool.input_schema))
  await writeFile(join(root, '中文 input.txt'), 'real output')
  const result = await bridge.call({ workspace: root, sessionId: 'actual' }, 'tool.call',
    { name: 'list_workspace_files', arguments: { work_path: root } })
  assert.match(JSON.stringify(result), /中文 input.txt/)
  const signal = AbortSignal.abort(new DOMException('stop', 'AbortError'))
  await assert.rejects(bridge.call({ workspace: root, sessionId: 'actual' }, 'status', {}, { signal }), { name: 'AbortError' })
})

import type { Context } from '@deepseek-ai/cordis'
import Schema from '@deepseek-ai/schemastery'
import type { ToolDefinition, ToolRunContext } from '@deepseek-ai/dsh-tools'
import { validateJsonSchemaValue } from '@deepseek-ai/dsh-tools'
import '@deepseek-ai/dsh-agent'
import '@deepseek-ai/dsh-user-approval'
import '@deepseek-ai/dsh-system-prompt'
import { Bridge, PilotError, defaultInstallationPath, type CatalogTool, type Binding } from './bridge.js'
import { projectSchema, type Schema as InputSchema } from './schema.js'
import { management } from './management.js'
import { Delivery } from './delivery.js'

export const name = 'dptb-pilot-full'
export const inject = ['tools', 'agents', 'approval', 'systemPrompt']
export interface Config { installationPath: string; eventPollMs: number; ipcTimeoutMs: number; maxResponseBytes: number }
export const Config: Schema<Config> = Schema.object({
  installationPath: Schema.string().default(defaultInstallationPath()),
  eventPollMs: Schema.number().min(1000).default(5000),
  ipcTimeoutMs: Schema.number().min(1000).default(3600000),
  maxResponseBytes: Schema.number().min(1024).default(33554432),
})

export async function apply(ctx: Context, config: Config) {
  const bridge = await Bridge.load(config.installationPath, { timeoutMs: config.ipcTimeoutMs, maxResponseBytes: config.maxResponseBytes })
  const workspace = bridge.installation.workspaces[0]
  if (!workspace) throw new PilotError('Run setup with at least one workspace', 'DPTB_SETUP_REQUIRED')
  const catalog = await bridge.call<{ tools: CatalogTool[] }>({ workspace, sessionId: 'catalog' }, 'catalog')
  const diagnostics: { name: string; error: string }[] = []
  const report = (error: unknown) => console.error('[DPTB Pilot]', error instanceof Error ? error.message : String(error))
  const delivery = new Delivery(ctx, bridge, report)

  const bindingFor = async (exec: ToolRunContext): Promise<Binding> => {
    if (!exec.agent) throw new PilotError('DPTB tools require an owning DSH session')
    const cwd = exec.agent.session.header.cwd
    if (!cwd) throw new PilotError('Select a DSH workspace before using DPTB tools', 'DPTB_WORKSPACE_REQUIRED')
    return bridge.remember({ workspace: cwd, sessionId: exec.agent.id })
  }
  const approve = async (exec: ToolRunContext, reason: string) => {
    if (!exec.agent) throw new PilotError('Approval requires an owning DSH session')
    const decision = await ctx.approval.request({ agent: exec.agent, callId: exec.callId,
      toolName: exec.name, reason, signal: exec.signal })
    if (decision !== 'allowed-once') throw new PilotError(`Calculation approval: ${decision}`, 'DPTB_APPROVAL_REQUIRED')
  }
  const register = (toolName: string, description: string, input: InputSchema,
    run: (args: Record<string, unknown>, exec: ToolRunContext, binding: Binding) => Promise<unknown>) => {
    const notes: string[] = []
    const parameters = projectSchema(input, notes)
    const definition: ToolDefinition = {
      name: toolName, description: description + (notes.length ? '\nAdditional parameter constraints are validated by the Python runtime.' : ''),
      parameters: parameters as Record<string, unknown>, output: { schema: {}, render: (_args, value) => [{ type: 'text', text: JSON.stringify(value) }] },
      async execute(args, exec) {
        exec.signal.throwIfAborted()
        const violations = validateJsonSchemaValue(parameters, args)
        if (violations.length) throw new PilotError(violations.join('; '), 'DPTB_INVALID_ARGUMENTS')
        const binding = await bindingFor(exec)
        return run(args as Record<string, unknown>, exec, binding)
      },
    }
    ctx.tools.register(definition)
  }

  for (const tool of catalog.tools) {
    try {
      if (!tool.available) diagnostics.push({ name: tool.name, error: tool.availability_error ?? 'Unavailable' })
      register(tool.name, tool.description || `DPTB ${tool.category} tool. Currently unavailable: ${tool.availability_error}`,
        tool.input_schema, async (args, exec, binding) => {
          if (!tool.available) throw new PilotError(`${tool.name}: ${tool.availability_error}`, 'DPTB_TOOL_UNAVAILABLE')
          if (tool.requires_confirmation) await approve(exec, 'Confirm the displayed scientific calculation parameters. Execution is local.')
          return bridge.call(binding, 'tool.call', { name: tool.name, arguments: args },
            { signal: exec.signal, approved: tool.requires_confirmation, requestId: exec.callId })
        })
    } catch (error) {
      diagnostics.push({ name: tool.name, error: String(error) })
      // Explicit unavailable stub retains the tool's identity and discovery.
      register(tool.name, `Unavailable: ${String(error)}. Inspect dptb_catalog.`,
        { type: 'object', additionalProperties: true }, async () => { throw new PilotError(String(error), 'DPTB_SCHEMA_UNSUPPORTED') })
    }
  }
  for (const tool of management) {
    register(tool.name, tool.description, tool.schema, async (args, exec, binding) => {
      if (tool.operation === 'catalog') return { ...await bridge.call<object>(binding, 'catalog', {}, { signal: exec.signal }), registration_errors: diagnostics }
      if (tool.approval) {
        let reason = tool.description
        if (tool.operation === 'workflow.approve') {
          const stored = await bridge.call<{ workflow: unknown; plan_digest: string }>(binding, 'workflow.get', { id: args.id }, { signal: exec.signal })
          if (stored.plan_digest !== args.plan_digest) throw new PilotError('Workflow changed; retrieve and review the current plan before approval')
          reason = `Approve this complete workflow and its parameters:\n${JSON.stringify(stored.workflow, null, 2)}`
        }
        await approve(exec, reason)
      }
      const result = await bridge.call(binding, tool.operation, args,
        { signal: exec.signal, approved: tool.approval, requestId: exec.callId })
      if (tool.operation === 'continuation.wait') exec.concludeTurn()
      return result
    })
  }
  ctx.systemPrompt.section({ name: 'dptb-pilot:scientific-workflows', order: 500,
    text: 'DPTB Pilot Full: use the registered DPTB tools for scientific numerical work. Search dptb_rag_search before unfamiliar procedures. ' +
      'Read dptb_config_show and follow workflow_mode. Validate/review/commit complex DAGs, show the plan and obtain approval using dptb_workflow_approve before dptb_workflow_run. ' +
      'Individual scientific tools execute locally. Remote work uses dptb_task_submit with an explicit Bohrium/Slurm profile. ' +
      'Begin a continuation with the actual user objective before remote tasks or workflows. Submit the complete independent batch, then use dptb_continuation_wait and hand off. ' +
      'Do not use model polling or scheduled model checks: the independent local runner submits, polls, collects artifacts and advances the approved DAG. ' +
      'Completion events resume this same session. Read the summary, acknowledge its exact IDs, inspect actual outputs, and finish the user objective before continuation_complete. ' +
      'Do not repeat an approved calculation, resubmit submission_unknown, or invent numerical results. Pause for blockers or new approval. Report actual artifact paths and provenance.' })
  for (const diagnostic of diagnostics) report(`${diagnostic.name}: ${diagnostic.error}`)
  ctx.effect(() => {
    const timer = setInterval(() => { void delivery.pump().catch(report) }, config.eventPollMs)
    void delivery.pump().catch(report)
    return () => { delivery.stop(); clearInterval(timer) }
  })
}

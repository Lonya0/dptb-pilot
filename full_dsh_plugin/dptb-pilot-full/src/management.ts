import { object, string, jsonObject, type Schema } from './schema.js'

export interface ManagementTool {
  name: string; operation: string; description: string; schema: Schema; approval?: boolean
}
const id = object({ id: string }, ['id'])
const entry = (operation: string, description: string, schema: Schema = object(), approval = false): ManagementTool =>
  ({ name: `dptb_${operation.replaceAll('.', '_')}`, operation, description, schema, approval })

export const management: ManagementTool[] = [
  entry('status', 'Inspect the local DPTB runtime and workspace configuration.'),
  entry('catalog', 'List every Full tool, its original input schema, availability errors and remote capability.'),
  entry('tool.schema', 'Get the original Python input schema for a Full tool.', object({ name: string }, ['name'])),
  entry('config.show', 'Read sanitized workspace configuration; no credentials.'),
  entry('profile.list', 'List configured local, Bohrium and Slurm profiles.'),
  entry('profile.upsert', 'Save a remote machine profile including Slurm SSH key path and environment setup. Never include private keys or credentials.', object({ id: string, profile: jsonObject }, ['id', 'profile']), true),
  entry('profile.import_dispatcher', 'Import a Slurm SSH step from a local negf-flow config with an existing local SSH key path.', object({ id: string, file: string, step: string, key_file: string }, ['id', 'file', 'step', 'key_file']), true),
  entry('task.submit', 'Queue an approved remote calculation. Requires continuation_begin first. The local runner submits, polls and collects artifacts without model calls. Do not resubmit an uncertain task.',
    object({ name: string, arguments: jsonObject, profile: string }, ['name', 'arguments', 'profile']), true),
  entry('task.list', 'List durable tasks in this session.'),
  entry('task.status', 'Read a persisted task snapshot without contacting the remote scheduler. Do not use model polling loops.', id),
  entry('task.wait', 'Bounded local wait for an explicitly requested status check (maximum 60 seconds). For remote batches use continuation_wait instead of repeated waits.', object({ id: string, timeout: { type: 'number' } }, ['id'])),
  entry('task.cancel', 'Explicitly cancel a queued or remote task. Stopping a conversation is not task cancellation.', id, true),
  entry('task.reconcile', 'Reconcile an uncertain submission after checking the scheduler. Provide the DPDispatcher submission hash, or mark_not_submitted only when no job was accepted.',
    object({ id: string, submission_hash: string, slurm_job_id: string, mark_not_submitted: { type: 'boolean' } }, ['id']), true),
  ...['validate', 'review', 'commit'].map(action => entry(`workflow.${action}`,
    `${action} a DPTB DAG plan with tasks, depends_on and execution. Commit stores a pending plan, not approval.`, object({ plan: jsonObject }, ['plan']))),
  entry('workflow.get', 'Read the full stored workflow and its current plan_digest.', id),
  entry('workflow.approve', 'Ask the user to approve the exact stored workflow, including parameters and execution profile. Returns approved state only after approval.',
    object({ id: string, plan_digest: string }, ['id', 'plan_digest']), true),
  entry('workflow.reject', 'Reject a pending workflow.', id),
  entry('workflow.run', 'Queue an already approved workflow in the durable local runner. Begin a continuation goal first.', id),
  entry('workflow.list', 'List workflows and approval state.'),
  entry('rag.search', 'Search the local DeePTB knowledge base before planning unfamiliar scientific work.', object({ query: string, n_results: { type: 'integer' } }, ['query'])),
  entry('rag.sources', 'List knowledge sources.'),
  entry('rag.doctor', 'Check the local RAG engine and fresh-process retrieval.'),
  entry('rag.rebuild', 'Build and validate a new knowledge index; publish only after validation.', object(), true),
  entry('artifact.list', 'List actual artifacts and provenance for this session.'),
  entry('artifact.preview', 'Get preview information for an artifact.', id),
  entry('artifact.stage', 'Stage a remote artifact locally.', id),
  entry('artifact.download', 'Save a local artifact copy; existing files are never overwritten.', object({ id: string, output_name: string }, ['id'])),
  entry('runner.status', 'Inspect the independent local runner.'),
  entry('runner.start', 'Restart tracking after a host or machine restart; never resubmits uncertain tasks.'),
  entry('runner.stop', 'Stop local tracking, without cancelling remote jobs.', object(), true),
  entry('continuation.begin', 'Persist the actual user goal and acceptance criteria before queuing a remote batch or workflow.', object({ goal: string }, ['goal'])),
  entry('continuation.status', 'Inspect goals and exact completion events, including ambiguous delivery.'),
  entry('continuation.wait', 'Hand off after submitting the whole batch. End the turn; the runner will recover results and wake this session once. No model polling.', object({ id: string })),
  entry('continuation.acknowledge', 'After reading the completion summary, acknowledge its exact goal and event IDs. Then inspect actual outputs and continue the authorized goal.', object({ id: string, event_id: string }, ['id', 'event_id'])),
  entry('continuation.complete', 'Only after inspecting outputs and delivering the requested analysis, mark the scientific goal complete.', object({ id: string, summary: string }, ['id', 'summary'])),
  entry('continuation.pause', 'Pause automatic analysis for a blocker, new approval or user stop; remote jobs keep running.', object({ id: string, reason: string }, ['id', 'reason'])),
  entry('continuation.resume', 'Resume a paused goal when the user requests it.', id),
]

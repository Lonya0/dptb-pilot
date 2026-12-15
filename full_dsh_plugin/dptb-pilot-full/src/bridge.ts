import { spawn } from 'node:child_process'
import { readFile, realpath, mkdir, writeFile, rename, readdir } from 'node:fs/promises'
import { createHash, randomUUID } from 'node:crypto'
import { delimiter, dirname, join, resolve, isAbsolute } from 'node:path'
import { homedir } from 'node:os'
import { HarnessError } from '@deepseek-ai/dsh-llm'

export class PilotError extends HarnessError {
  constructor(message: string, code = 'DPTB_RUNTIME_ERROR') { super(message, code); this.name = 'PilotError' }
}
export interface Installation {
  repositoryRoot: string
  pythonPath: string
  hostId: string
  workspaces: string[]
}
export interface Binding { workspace: string; sessionId: string }
export interface CatalogTool {
  name: string; description: string; input_schema: Record<string, unknown>
  available: boolean; availability_error?: string; requires_confirmation: boolean
  remote_capable: boolean; parallel_safe: boolean; category: string
}
export interface Wakeup {
  id: string; goal_id: string; thread_id: string; status: string; client_message_id: string
  summary_path: string; claim?: string
}
export interface BridgeOptions { timeoutMs: number; maxResponseBytes: number }

export const defaultInstallationPath = () => join(process.env.DSH_HOME ?? join(homedir(), '.dsh'), 'dptb-pilot', 'installation.json')

export class Bridge {
  constructor(readonly installation: Installation, readonly stateDirectory: string, readonly options: BridgeOptions) {}

  static async load(path: string, options: BridgeOptions): Promise<Bridge> {
    const config = JSON.parse(await readFile(path, 'utf8')) as Installation
    for (const field of ['repositoryRoot', 'pythonPath', 'hostId'] as const) {
      if (!config[field]) throw new PilotError(`Missing installation setting: ${field}. Run setup.bat.`, 'DPTB_SETUP_REQUIRED')
    }
    if (!isAbsolute(config.pythonPath) || !isAbsolute(config.repositoryRoot)) throw new PilotError('Installation paths must be absolute')
    config.repositoryRoot = await realpath(config.repositoryRoot)
    if (!Array.isArray(config.workspaces)) throw new PilotError('Installation workspaces must be an array')
    return new Bridge(config, dirname(path), options)
  }

  async remember(binding: Binding): Promise<Binding> {
    binding = { ...binding, workspace: await realpath(binding.workspace) }
    const directory = join(this.stateDirectory, 'bindings', this.installation.hostId)
    await mkdir(directory, { recursive: true })
    const key = createHash('sha256').update(JSON.stringify(binding)).digest('hex')
    const target = join(directory, `${key}.json`)
    const temporary = `${target}.${randomUUID()}.tmp`
    await writeFile(temporary, JSON.stringify(binding), 'utf8')
    await rename(temporary, target)
    return binding
  }

  async bindings(): Promise<Binding[]> {
    const directory = join(this.stateDirectory, 'bindings', this.installation.hostId)
    let names: string[]
    try { names = await readdir(directory) } catch (e) {
      if ((e as NodeJS.ErrnoException).code === 'ENOENT') return []
      throw e
    }
    return Promise.all(names.filter(n => /^[a-f0-9]{64}\.json$/.test(n))
      .map(async n => JSON.parse(await readFile(join(directory, n), 'utf8')) as Binding))
  }

  async call<T = unknown>(binding: Binding, operation: string, params: Record<string, unknown> = {},
    options: { signal?: AbortSignal; approved?: boolean; requestId?: string } = {}): Promise<T> {
    options.signal?.throwIfAborted()
    const root = this.installation.repositoryRoot
    const runtime = join(root, 'full_codex_plugin', 'dptb-pilot-full')
    let python = this.installation.pythonPath
    try {
      const config = JSON.parse(await readFile(join(binding.workspace, '.dptb-pilot', 'config.local.json'), 'utf8'))
      if (config.python_path) python = isAbsolute(config.python_path) ? config.python_path : resolve(binding.workspace, config.python_path)
    } catch (e) { if ((e as NodeJS.ErrnoException).code !== 'ENOENT') throw e }
    const env: NodeJS.ProcessEnv = { ...process.env, PYTHONUTF8: '1', PYTHONIOENCODING: 'utf-8', DPTB_PILOT_LOCAL_MODE: '1',
      DPTB_PILOT_REPO_ROOT: root, PYTHONPATH: [runtime, root, process.env.PYTHONPATH ?? ''].join(delimiter) }
    for (const key of ['CODEX_THREAD_ID', 'CODEX_SESSION_ID', 'CODEX_WORKSPACE_ROOT', 'DPTB_PILOT_CONFIG']) delete env[key as keyof typeof env]
    const prefix = /^(Scripts|bin)$/i.test(dirname(python).split(/[\\/]/).at(-1) ?? '') ? dirname(dirname(python)) : dirname(python)
    const pathKey = Object.keys(env).find(key => key.toUpperCase() === 'PATH') ?? 'PATH'
    env[pathKey] = [prefix, join(prefix, 'Library', 'bin'), join(prefix, 'Scripts'), join(prefix, 'bin'), env[pathKey] ?? ''].join(delimiter)
    const payload = { version: 1, workspace: binding.workspace, host_id: this.installation.hostId,
      session_id: binding.sessionId, operation, params, approved: options.approved === true, request_id: options.requestId ?? randomUUID() }
    return new Promise<T>((accept, reject) => {
      const child = spawn(python, ['-m', 'runtime.dsh'], { cwd: binding.workspace, env, windowsHide: true,
        detached: process.platform !== 'win32', stdio: ['pipe', 'pipe', 'pipe'] })
      let stdout = '', stderr = '', bytes = 0, failure: unknown
      const durableQueue = ['task.submit', 'workflow.run', 'runner.start'].includes(operation)
      const kill = () => {
        if (!child.pid || child.exitCode !== null) return
        if (process.platform === 'win32') spawn('taskkill', ['/PID', String(child.pid), ...(durableQueue ? [] : ['/T']), '/F'], { windowsHide: true, stdio: 'ignore' }).on('error', () => child.kill())
        else { try { process.kill(-child.pid, 'SIGTERM') } catch { child.kill() } }
      }
      const abort = () => {
        failure = options.signal?.reason ?? new DOMException('Aborted', 'AbortError')
        // Once a queue mutation begins, let it settle. Cancellation of the
        // enclosing turn cannot kill an already accepted detached runner.
        if (!durableQueue) kill()
      }
      options.signal?.addEventListener('abort', abort, { once: true })
      const timer = setTimeout(() => { failure = new PilotError(`Runtime timeout during ${operation}. Inspect task state before retrying mutations.`, 'DPTB_TIMEOUT'); kill() }, this.options.timeoutMs)
      child.stdout.setEncoding('utf8')
      child.stderr.setEncoding('utf8')
      child.stdout.on('data', (chunk: string) => {
        bytes += Buffer.byteLength(chunk, 'utf8')
        if (bytes > this.options.maxResponseBytes) { failure = new PilotError('Runtime response exceeds configured limit', 'DPTB_OUTPUT_LIMIT'); kill() }
        else stdout += chunk
      })
      child.stderr.on('data', (chunk: string) => { stderr = (stderr + chunk).slice(-8000) })
      const cleanup = () => { clearTimeout(timer); options.signal?.removeEventListener('abort', abort) }
      child.on('error', error => { cleanup(); reject(error) })
      child.on('close', code => {
        cleanup()
        if (failure) return reject(failure)
        try {
          const response = JSON.parse(stdout)
          if (response.version !== 1) throw new PilotError('Incompatible Python IPC version')
          if (!response.ok || code !== 0) throw new PilotError(response.error?.message ?? `Python exited ${code}`, response.error?.code)
          accept(response.data as T)
        } catch (e) { reject(e instanceof SyntaxError ? new PilotError(`Invalid runtime response (${code}): ${stderr}`, 'DPTB_PROTOCOL_ERROR') : e) }
      })
      child.stdin.on('error', () => { /* exit handler reports the actual process failure */ })
      child.stdin.end(JSON.stringify(payload))
      if (options.signal?.aborted) abort()
    })
  }
}
